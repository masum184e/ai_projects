import re
import numpy as np
from decouple import config
from langchain_groq import ChatGroq
from dataclasses import dataclass

from sentence_transformers import CrossEncoder
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.rate_limiters import InMemoryRateLimiter

from vectors.faiss.store import FAISSVectorStore
from vectors.chroma.store import ChromaVectorStore
from vectors.neo4j.store import Neo4jGraphStore

from tracing import traceable, embed_inputs, embed_outputs, drop_self, docs_to_trace

THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)

def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks some reasoning models leave in content."""
    return THINK_RE.sub("", text).strip()

class SentenceTransformerEmbeddings(Embeddings):

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    @traceable(
        run_type="embedding", name="embed_documents",
        process_inputs=embed_inputs,
        process_outputs=embed_outputs
    )
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return vectors.astype(np.float32).tolist()

    @traceable(
        run_type="embedding", name="embed_query",
        process_inputs=embed_inputs,
        process_outputs=embed_outputs
    )
    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return vector.astype(np.float32).tolist()

    def get_model(self):
        return self.model


@dataclass
class Config:
    data_dir: str = "docs"

    # all-MiniLM-L6-v2 truncates at 256 tokens (~1000 chars), so stay below that.
    chunk_size: int = 800
    chunk_overlap: int = 100

    embedding_model_name: str = "all-MiniLM-L6-v2"

    store_type: str = "neo4j"
    index_dir: str = "index"
    collection_name: str = "rag_documents"

    retriever_k: int = 5
    top_k: int = 2
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Drop chunks whose rerank score is below this (None = keep everything).
    min_rerank_score: float | None = None

    llm_model_name: str = "qwen/qwen3.8-27b"  # verify against Groq's model list
    llm_reasoning_format: str | None = "hidden"  # set None for non-reasoning models

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = "password123"
    neo4j_database: str = "neo4j"
    graph_batch_size: int = 5          # chunks per batch
    graph_batch_pause: float = 10.0    # seconds to wait between batches

def create_vector_store(cfg: Config, embedding_model: Embeddings):

    if cfg.store_type == "chroma":
        return ChromaVectorStore(
            persist_directory=f"{cfg.index_dir}/chroma",
            embedding_model=embedding_model,
            collection_name=cfg.collection_name,
        )

    elif cfg.store_type == "faiss":
        return FAISSVectorStore(
            persist_directory=f"{cfg.index_dir}/faiss",
            embedding_model=embedding_model,
            index_name=cfg.collection_name,
        )

    elif cfg.store_type == "neo4j":
        llm = LLM(
            model_name="qwen/qwen3.8-27b",
            max_tokens=512,
            reasoning_format=None,
            requests_per_second=0.2
        ).get_model()  

        return Neo4jGraphStore(
            llm=llm,
            uri=cfg.neo4j_uri,
            username=cfg.neo4j_username,
            password=cfg.neo4j_password,
            database=cfg.neo4j_database,
            batch_size=cfg.graph_batch_size,
            batch_pause=cfg.graph_batch_pause,
        )

    else:
        raise ValueError("store_type must be 'chroma', 'faiss', or 'neo4j'")


SYSTEM_PROMPT = (
    "You are a helpful AI assistant specialized in answering questions "
    "using retrieved context.\n\n"
    "Follow these rules:\n"
    "1. Answer using only the provided context.\n"
    "2. Do not make up information.\n"
    "3. If the answer is not available in the context, clearly say that "
    "you don't know.\n"
    "4. Keep answers clear, accurate, and relevant.\n"
    "5. Do not unnecessarily repeat information.\n\n"
    "Context:\n{context}"
)


class LLM:

    def __init__(
        self,
        model_name: str = "qwen/qwen3.8-27b",
        temperature: float = 0.0,
        max_tokens: int = 512,
        reasoning_format: str | None = "hidden",
        requests_per_second: float | None = None,
    ):

        self.model_name = model_name

        print(f"Using Groq model: {model_name}")

        extra = {}
        if reasoning_format:
            extra["reasoning_format"] = reasoning_format
        if requests_per_second:
            extra["rate_limiter"] = InMemoryRateLimiter(
                requests_per_second=requests_per_second,
                check_every_n_seconds=0.1,
                max_bucket_size=1,
            )
     
        self.model = ChatGroq(
            model=model_name,
            api_key=config("GROQ_API_KEY"),
            temperature=temperature,
            max_tokens=max_tokens,
            **extra,
        )

        self.output_parser = StrOutputParser()

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ])

        self.chain = self.prompt | self.model | self.output_parser

    def _run_config(self, run_name: str) -> dict:
        return {
            "run_name": run_name,
            "tags": ["llm", "groq"],
            "metadata": {
                "model": self.model_name,
                "temperature": self.model.temperature,
            },
        }

    def generate(
        self,
        question: str,
        context: str,
    ) -> str:

        response = self.chain.invoke(
            {"question": question, "context": context},
            config=self._run_config("groq_generate"),
        )

        # Safety net in case the model still emits <think> blocks.
        return strip_think(response)

    def stream(
        self,
        question: str,
        context: str,
    ):

        for chunk in self.chain.stream(
            {"question": question, "context": context},
            config=self._run_config("groq_stream"),
        ):
            yield chunk

    def get_model(self):
        """Return the underlying LangChain chat model."""
        return self.model

    @property
    def groq_api_key(self):
        return config("GROQ_API_KEY")

class Reranker:

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        max_length: int = 512,
        batch_size: int = 16,
        device: str | None = None,
    ):
        print(f"Using reranker model: {model_name}")

        self.model = CrossEncoder(
            model_name,
            max_length=max_length,
            device=device,
        )
        self.batch_size = batch_size

    @traceable(
        run_type="retriever", name="rerank",
        process_inputs=drop_self, process_outputs=docs_to_trace,
    )
    def rerank(
        self,
        query: str,
        documents: list[tuple[Document, float]],
        top_k: int,
    ) -> list[tuple[Document, float]]:

        if not documents:
            return []

        pairs = [(query, doc.page_content) for doc, _ in documents]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        ranked = sorted(
            zip(documents, scores),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]

        results = []

        for (doc, retrieval_score), rerank_score in ranked:
            reranked_doc = Document(
                id=doc.id,
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "retrieval_score": float(retrieval_score),
                    "rerank_score": float(rerank_score),
                },
            )
            results.append((reranked_doc, float(rerank_score)))

        return results