import os
import re
import json
import asyncio
import argparse

import pandas as pd
from decouple import config
from openai import AsyncOpenAI
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
)

from common import Config
from generation import GenerationPipeline


METRIC_NAMES = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]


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

        # Metric scorers
        self.faithfulness = Faithfulness(llm=self.evaluator_llm)
        self.answer_relevancy = AnswerRelevancy(
            llm=self.evaluator_llm,
            embeddings=self.embeddings,
        )
        self.context_precision = ContextPrecisionWithReference(
            llm=self.evaluator_llm
        )
        self.context_recall = ContextRecall(llm=self.evaluator_llm)

        # Limit parallel LLM calls to stay under Groq rate limits
        self.max_concurrency = max_concurrency

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    def load_dataset(self, dataset_path):

        with open(dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return data["items"]

    def prepare_rows(self, test_data, generation):
        rows = []

        for item in tqdm(test_data, desc="Generating RAG Answers",
                         unit="question", colour="green"):
            question = item["question"]

            docs = generation._retrieve(query=question)  # retrieve + rerank (+ threshold)
            context_str = generation._build_context(docs)

            if docs:
                answer = generation.llm.generate(
                    question=question,
                    context=generation._build_context(docs),
                )
            else:
                answer = NO_ANSWER

            rows.append({
                "user_input": question,
                "response": answer,
                "retrieved_contexts": context_str,  # the exact chunks the LLM saw
                "reference": item["ground_truth_answer"],
            })

        return rows
        
    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    @staticmethod
    def _retry_delay(message, attempt):
        """Read Groq's 'try again in 20.7s' / '1m5.2s' hint, else back off."""

        match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", message)
        if match:
            minutes = int(match.group(1) or 0)
            seconds = float(match.group(2))
            return minutes * 60 + seconds + 1.0

        return min(60.0, 5.0 * 2 ** (attempt - 1))

    async def _safe_score(
        self, name, semaphore, ascore_fn, max_attempts=6, **kwargs
    ):
        """Run one metric, waiting and retrying on 429 rate limits.

        Returns NaN (instead of crashing the whole run) if it still fails.
        """

        for attempt in range(1, max_attempts + 1):
            wait = None

            async with semaphore:
                try:
                    result = await ascore_fn(**kwargs)
                    return float(result.value)
                except Exception as e:
                    message = str(e)
                    rate_limited = (
                        "429" in message
                        or "rate_limit" in message.lower()
                    )

                    if rate_limited and attempt < max_attempts:
                        wait = self._retry_delay(message, attempt)
                    else:
                        print(f"\n[{name}] failed: {type(e).__name__}: {e}")
                        return float("nan")

            # Sleep *outside* the semaphore so other metrics can proceed
            print(
                f"\n[{name}] rate limited, retrying in {wait:.0f}s "
                f"(attempt {attempt}/{max_attempts})"
            )
            await asyncio.sleep(wait)

        return float("nan")

    async def _score_row(self, row, semaphore):

        faith, relevancy, precision, recall = await asyncio.gather(
            self._safe_score(
                "faithfulness", semaphore,
                self.faithfulness.ascore,
                user_input=row["user_input"],
                response=row["response"],
                retrieved_contexts=row["retrieved_contexts"],
            ),
            self._safe_score(
                "answer_relevancy", semaphore,
                self.answer_relevancy.ascore,
                user_input=row["user_input"],
                response=row["response"],
            ),
            self._safe_score(
                "context_precision", semaphore,
                self.context_precision.ascore,
                user_input=row["user_input"],
                reference=row["reference"],
                retrieved_contexts=row["retrieved_contexts"],
            ),
            self._safe_score(
                "context_recall", semaphore,
                self.context_recall.ascore,
                user_input=row["user_input"],
                retrieved_contexts=row["retrieved_contexts"],
                reference=row["reference"],
            ),
        )

        return {
            "faithfulness": faith,
            "answer_relevancy": relevancy,
            "context_precision": precision,
            "context_recall": recall,
        }

    async def _evaluate_async(self, rows):

        semaphore = asyncio.Semaphore(self.max_concurrency)

        tasks = [self._score_row(row, semaphore) for row in rows]

        return await tqdm_asyncio.gather(
            *tasks,
            desc="Scoring with RAGAS",
            unit="question",
            colour="blue",
        )

    def evaluate_rag(self, test_data, generation):

        rows = self.prepare_rows(test_data, generation)
        scores = asyncio.run(self._evaluate_async(rows))

        records = []
        for row, score in zip(rows, scores):
            records.append({
                "question": row["user_input"],
                "answer": row["response"],
                "contexts": row["retrieved_contexts"],
                "reference": row["reference"],
                **score,
            })

        return pd.DataFrame(records)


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

    # Evaluate
    df = evaluator.evaluate_rag(test_data, generation)

    # Save results
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)

    print("\nEvaluation completed!")
    print("\nAverage scores (NaN failures are ignored):")
    print(df[METRIC_NAMES].mean(numeric_only=True).round(4).to_string())

    failed = int(df[METRIC_NAMES].isna().sum().sum())
    if failed:
        print(f"\nWarning: {failed} metric score(s) failed and are NaN in the CSV.")

    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()