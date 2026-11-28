# import os
import json
import argparse

# import pandas as pd
from decouple import config
# from tqdm import tqdm
from openai import AsyncOpenAI

# from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

from ragas.llms import llm_factory
# from ragas import evaluate, EvaluationDataset, RunConfig
# from ragas.llms import LangchainLLMWrapper
# from ragas.embeddings import LangchainEmbeddingsWrapper
# from ragas.metrics import (
#     Faithfulness,
#     ResponseRelevancy,
#     LLMContextPrecisionWithReference,
#     LLMContextRecall,
# )

from common import Config
from generation import GenerationPipeline


# NO_ANSWER = "I couldn't find relevant information to answer this question."

# # Columns that come from the dataset (everything else is a metric column)
# INPUT_COLS = {"user_input", "response", "retrieved_contexts", "reference"}


# def _chunk_text(doc):
#     """Extract plain text from a retrieved chunk. Adjust to your doc type."""

#     if isinstance(doc, str):
#         return doc
#     if hasattr(doc, "page_content"):
#         return doc.page_content
#     if isinstance(doc, dict):
#         return doc.get("page_content") or doc.get("text") or doc.get("content") or ""
#     if hasattr(doc, "text"):
#         return doc.text
#     return str(doc)


class RAGASEvaluator:

    def __init__(self, judge_model="qwen/qwen3.8-27b", max_concurrency=1):

        # Embeddings (used by AnswerRelevancy)
        self.embeddings = HuggingFaceEmbeddings(
            model="sentence-transformers/all-MiniLM-L6-v2"
        )

        # The new metrics are async, so they need an *async* client.
        # max_retries lets the OpenAI SDK back off automatically on Groq 429s.
        self.client = AsyncOpenAI(
            api_key=config("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
            max_retries=5,
            timeout=180,
        )

        self.evaluator_llm = llm_factory(
            judge_model,
            provider="openai",
            client=self.client,
            temperature=0,
            max_tokens=4096,
        )

#         self.metrics = [
#             Faithfulness(),
#             # Groq rejects n>1; default strictness=3 requests 3 generations
#             ResponseRelevancy(strictness=1),
#             LLMContextPrecisionWithReference(),
#             LLMContextRecall(),
#         ]

#         # Keep workers low to stay under Groq rate limits
#         self.run_config = RunConfig(
#             max_workers=max_concurrency,
#             timeout=180,
#             max_retries=10,
#             max_wait=60,
#         )

#     # ------------------------------------------------------------------
#     # Data
#     # ------------------------------------------------------------------
    def load_dataset(self, dataset_path):

        with open(dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return data["items"]

#     def prepare_rows(self, test_data, generation):
#         rows = []

#         for item in tqdm(test_data, desc="Generating RAG Answers",
#                          unit="question", colour="green"):
#             question = item["question"]

#             docs = generation._retrieve(query=question)  # retrieve + rerank (+ threshold)
#             context_str = generation._build_context(docs)
#             chunks = [_chunk_text(d) for d in docs]  # list[str] for RAGAS

#             if docs:
#                 answer = generation.llm.generate(
#                     question=question,
#                     context=context_str,
#                 )
#             else:
#                 answer = NO_ANSWER

#             rows.append({
#                 "user_input": question,
#                 "response": answer,
#                 "retrieved_contexts": chunks,  # the exact chunks the LLM saw
#                 "reference": item["ground_truth_answer"],
#             })

#         return rows

#     # ------------------------------------------------------------------
#     # Scoring
#     # ------------------------------------------------------------------
#     def evaluate_rag(self, test_data, generation):

#         rows = self.prepare_rows(test_data, generation)
#         dataset = EvaluationDataset.from_list(rows)

#         result = evaluate(
#             dataset=dataset,
#             metrics=self.metrics,
#             llm=self.evaluator_llm,
#             embeddings=self.embeddings,
#             run_config=self.run_config,
#             raise_exceptions=False,  # failed jobs become NaN instead of crashing
#             show_progress=True,
#         )

#         df = result.to_pandas()

#         # Keep the CSV readable
#         df["retrieved_contexts"] = df["retrieved_contexts"].apply(
#             lambda c: json.dumps(list(c), ensure_ascii=False)
#         )

#         return df


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate the RAG pipeline using RAGAS."
    )

    parser.add_argument("--dataset", default="data/eval_dataset.json")
    parser.add_argument("--index-dir", default=Config().index_dir)
    parser.add_argument("--top-k", type=int, default=Config().top_k)
    parser.add_argument("--output", default="results/ragas_results.csv")
    parser.add_argument("--judge-model", default="qwen/qwen3.8-27b")
    parser.add_argument("--max-concurrency", type=int, default=1)

    args = parser.parse_args()

    # Initialize RAG pipeline
    cfg = Config(
        index_dir=args.index_dir,
        top_k=args.top_k,
    )
    generation = GenerationPipeline(cfg)

    # Load evaluation questions
    evaluator = RAGASEvaluator(
        judge_model=args.judge_model,
        max_concurrency=args.max_concurrency,
    )
    test_data = evaluator.load_dataset(args.dataset)

    print(f"Total evaluation questions: {len(test_data)}")

#     # Evaluate
#     df = evaluator.evaluate_rag(test_data, generation)

#     # Save results
#     os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
#     df.to_csv(args.output, index=False)

#     metric_cols = [c for c in df.columns if c not in INPUT_COLS]

#     print("\nEvaluation completed!")
#     print("\nAverage scores (NaN failures are ignored):")
#     print(df[metric_cols].mean(numeric_only=True).round(4).to_string())

#     failed = int(df[metric_cols].isna().sum().sum())
#     if failed:
#         print(f"\nWarning: {failed} metric score(s) failed and are NaN in the CSV.")

#     print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()