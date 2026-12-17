import time
import argparse

from langchain_core.documents import Document

from common import (
    Config,
    SentenceTransformerEmbeddings,
    LLM,
    Reranker,
    create_vector_store,
)
from tracing import setup_tracing, traceable, drop_self, docs_to_trace

setup_tracing()

NO_ANSWER = "I don't know. I couldn't find relevant information in the provided documents."


class Retriever:

    def __init__(self, vectorstore):
        self.vectorstore = vectorstore

    @traceable(
        run_type="retriever", name="vector_search",
        process_inputs=drop_self, process_outputs=docs_to_trace,
    )
    def retrieve(
        self,
        query: str,
        retriever_k: int
    ) -> list[tuple[Document, float]]:

        # NOTE: relevance scores depend on the store's distance function.
        # For normalized embeddings, the store should use inner product / cosine.
        return self.vectorstore.similarity_search_with_relevance_scores(
            query,
            k=retriever_k,
        )


class GenerationPipeline:

    def __init__(self, config: Config | None = None):
        self.cfg = config or Config()

        self.embedding_model = SentenceTransformerEmbeddings(
            self.cfg.embedding_model_name
        )

        self.vector_store = create_vector_store(self.cfg, self.embedding_model)

        self.retriever = Retriever(self.vector_store)

        self.reranker = Reranker(self.cfg.reranker_model_name)

        self.llm = LLM(
            model_name=self.cfg.llm_model_name,
            reasoning_format=self.cfg.llm_reasoning_format,
        )

    def _retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[tuple[Document, float]]:

        final_top_k = top_k if top_k is not None else self.cfg.top_k

        retriever_k = max(self.cfg.retriever_k, final_top_k)

        candidates = self.retriever.retrieve(
            query=query,
            retriever_k=retriever_k,
        )

        reranked = self.reranker.rerank(
            query=query,
            documents=candidates,
            top_k=final_top_k,
        )

        threshold = self.cfg.min_rerank_score
        if threshold is not None:
            reranked = [(d, s) for d, s in reranked if s >= threshold]

        return reranked

    def _build_context(
        self,
        documents: list[tuple[Document, float]]
    ) -> str:

        context_parts = []

        for i, (doc, _score) in enumerate(documents, start=1):

            source = doc.metadata.get("source", "unknown")

            context_parts.append(
                f"Document {i}\n"
                f"Source: {source}\n"
                f"Content:\n{doc.page_content}"
            )

        return "\n\n".join(context_parts)

    @traceable(
        run_type="chain", name="rag_query",
        process_inputs=drop_self, tags=["rag"],
    )
    def generate(
        self,
        query: str,
        top_k: int | None = None,
    ) -> str:

        start = time.time()

        # Neo4j answers through GraphCypherQAChain: no reranking or second LLM call
        if self.cfg.store_type == "neo4j":
            answer = self.vector_store.graph_qa(query)
            print(f"\nGENERATED ANSWER\n{answer}")
            print(f"Total time: {time.time() - start:.2f}s")
            return answer

        contexts = self._retrieve(
            query=query,
            top_k=top_k,
        )

        retrieval_time = time.time() - start

        print("\n" + "=" * 80)
        print("RETRIEVED CONTEXT DETAILS")
        print("=" * 80)

        print(f"Context loaded: {len(contexts)}")
        print(f"Execution time: {retrieval_time:.2f} seconds")

        print("-" * 80)

        for i, (doc, score) in enumerate(contexts, start=1):

            print(f"\nContext #{i}")
            print(f"ID: {doc.id or doc.metadata.get('id', 'N/A')}")
            print(f"Source: {doc.metadata.get('source', 'unknown')}")
            print(f"Rerank score: {score:.4f}")
            print(f"Vector score: {doc.metadata.get('retrieval_score', float('nan')):.4f}")
            print(f"Content length: {len(doc.page_content)}")
            print(f"Content: {doc.page_content}")

        # Nothing relevant retrieved: skip the LLM call entirely.
        if not contexts:
            print("\n" + "=" * 80)
            print("GENERATED ANSWER")
            print("=" * 80)
            print(NO_ANSWER)
            return NO_ANSWER

        context_str = self._build_context(contexts)

        generation_start = time.time()

        answer = self.llm.generate(
            question=query,
            context=context_str,
        )

        generation_time = time.time() - generation_start

        print("\n" + "=" * 80)
        print("GENERATED ANSWER")
        print("=" * 80)

        print(answer)

        print("\n" + "-" * 80)
        print(f"Retrieval time: {retrieval_time:.2f}s")
        print(f"Generation time: {generation_time:.2f}s")
        print(f"Total time: {time.time() - start:.2f}s")

        return answer


def main() -> None:

    defaults = Config()

    p = argparse.ArgumentParser(
        description="Ask questions against the RAG index."
    )

    p.add_argument(
        "--query",
        help="Single question; omit for interactive mode"
    )
    p.add_argument("--index-dir", default=defaults.index_dir)
    p.add_argument(
        "--store-type",
        choices=["faiss", "chroma", "neo4j"],
        default=defaults.store_type,
    )
    p.add_argument("--collection-name", default=defaults.collection_name)
    p.add_argument("--top-k", type=int, default=defaults.top_k)
    p.add_argument(
        "--retriever-k",
        type=int,
        default=defaults.retriever_k,
        help="Candidates fetched from the vector store before reranking"
    )
    p.add_argument(
        "--min-score",
        type=float,
        default=defaults.min_rerank_score,
        help="Drop chunks with a rerank score below this value"
    )
    p.add_argument("--model", default=defaults.llm_model_name, help="Groq model ID")
    p.add_argument(
        "--reasoning-format",
        default=defaults.llm_reasoning_format,
        help="Groq reasoning_format (e.g. hidden); use 'none' to disable"
    )

    args = p.parse_args()

    reasoning_format = (
        None if str(args.reasoning_format).lower() == "none"
        else args.reasoning_format
    )

    cfg = Config(
        index_dir=args.index_dir,
        store_type=args.store_type,
        collection_name=args.collection_name,
        top_k=args.top_k,
        retriever_k=args.retriever_k,
        min_rerank_score=args.min_score,
        llm_model_name=args.model,
        llm_reasoning_format=reasoning_format,
    )

    pipeline = GenerationPipeline(cfg)

    if args.query:

        pipeline.generate(args.query)

    else:

        while True:

            query = input("\nAsk a question (or 'exit'): ").strip()

            if query.lower() in {"exit", "quit"}:
                break

            if not query:
                continue

            pipeline.generate(query)


if __name__ == "__main__":
    main()