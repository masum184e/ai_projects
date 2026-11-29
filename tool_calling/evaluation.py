import os
# import re
import json
import uuid
# import asyncio
import argparse
import pandas as pd
from tqdm import tqdm
from decouple import config
from openai import AsyncOpenAI
# from tqdm.asyncio import tqdm_asyncio

from ragas.llms import llm_factory
from ragas.messages import ToolCall, AIMessage
from ragas import evaluate, EvaluationDataset, RunConfig
from ragas.integrations.langgraph import convert_to_ragas_messages
from ragas.metrics import (
    AgentGoalAccuracyWithReference,
    ToolCallAccuracy,
)
# from ragas.metrics.collections import (
#     AgentGoalAccuracyWithReference,
#     ToolCallAccuracy,
# )

from react_agent import ReactAgent


# Columns that are not metric scores
INPUT_COLS = {
    "user_input", "reference", "reference_tool_calls",
    "id", "question", "tools_called", "answer",
}

# Columns that ragas echoes back from the input dataset (not metric scores)
RAGAS_INPUT_COLS = {
    "user_input", "reference", "reference_tool_calls",
    "retrieved_contexts", "response", "reference_contexts",
    "multi_responses", "rubrics",
}


def _to_json(value):
    """JSON-encode values that may contain pydantic objects (ragas messages)."""
    def default(o):
        return o.model_dump() if hasattr(o, "model_dump") else str(o)

    return json.dumps(value, default=default, ensure_ascii=False)


class AgentEvaluator:

    def __init__(self, judge_model="qwen/qwen3.8-27b", max_concurrency=1):

        self.max_concurrency = max_concurrency
        self.metric_cols = []  # filled in after scoring

        # The metrics are async, so they need an *async* client.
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

        self.metrics = [
            AgentGoalAccuracyWithReference(),
            ToolCallAccuracy(),
        ]
        

        # self.goal_metric = AgentGoalAccuracyWithReference(llm=self.evaluator_llm)
        # self.tool_metric = ToolCallAccuracy()  # pure comparison, no LLM needed

        # Keep workers low to stay under Groq rate limits
        self.run_config = RunConfig(
            max_workers=self.max_concurrency,
            timeout=180,
            max_retries=10,
            max_wait=60,
        )

    def load_dataset(self, dataset_path):

        with open(dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return data["items"]

    def prepare_rows(self, test_data, agent):
        rows = []

        for item in tqdm(test_data, desc="Running Agent", unit="case", colour="green"):

            thread_id = f"eval-{item['id']}-{uuid.uuid4().hex[:6]}"
            answer = agent.chat(item["user_input"], thread_id=thread_id)

            # Full conversation (human, AI tool calls, tool outputs, final answer)
            messages = convert_to_ragas_messages(agent.threads.get(thread_id, []))
            agent.reset(thread_id)

            tools_called = [
                tc.name
                for m in messages
                if isinstance(m, AIMessage) and m.tool_calls
                for tc in m.tool_calls
            ]

            rows.append({
                "user_input": messages,  # the full conversation the agent had
                "reference": item["reference"],
                "reference_tool_calls": [
                    ToolCall(name=tc["name"], args=tc.get("args", {}))
                    for tc in item["reference_tool_calls"]
                ],
                # kept for the CSV only
                "id": item["id"],
                "question": item["user_input"],
                "tools_called": tools_called,
                "answer": answer,
            })

        return rows

    # @staticmethod
    # def _retry_delay(message, attempt):
    #     """Read Groq's 'try again in 20.7s' / '1m5.2s' hint, else back off."""

    #     match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", message)
    #     if match:
    #         minutes = int(match.group(1) or 0)
    #         seconds = float(match.group(2))
    #         return minutes * 60 + seconds + 1.0

    #     return min(60.0, 5.0 * 2 ** (attempt - 1))

    # async def _safe_score(
    #     self, name, semaphore, ascore_fn, max_attempts=6, **kwargs
    # ):
    #     """Run one metric, waiting and retrying on 429 rate limits.

    #     Returns NaN (instead of crashing the whole run) if it still fails.
    #     """

    #     for attempt in range(1, max_attempts + 1):
    #         wait = None

    #         async with semaphore:
    #             try:
    #                 result = await ascore_fn(**kwargs)
    #                 return float(result.value)
    #             except Exception as e:
    #                 message = str(e)
    #                 rate_limited = (
    #                     "429" in message
    #                     or "rate_limit" in message.lower()
    #                 )

    #                 if rate_limited and attempt < max_attempts:
    #                     wait = self._retry_delay(message, attempt)
    #                 else:
    #                     print(f"\n[{name}] failed: {type(e).__name__}: {e}")
    #                     return float("nan")

    #         # Sleep *outside* the semaphore so other metrics can proceed
    #         print(
    #             f"\n[{name}] rate limited, retrying in {wait:.0f}s "
    #             f"(attempt {attempt}/{max_attempts})"
    #         )
    #         await asyncio.sleep(wait)

    #     return float("nan")

    # async def _score_row(self, row, semaphore):

    #     goal, tool = await asyncio.gather(
    #         self._safe_score(
    #             "agent_goal_accuracy", semaphore,
    #             self.goal_metric.ascore,
    #             user_input=row["user_input"],
    #             reference=row["reference"],
    #         ),
    #         self._safe_score(
    #             "tool_call_accuracy", semaphore,
    #             self.tool_metric.ascore,
    #             user_input=row["user_input"],
    #             reference_tool_calls=row["reference_tool_calls"],
    #         ),
    #     )

    #     return {
    #         "agent_goal_accuracy": goal,
    #         "tool_call_accuracy": tool,
    #     }

    # async def _evaluate_async(self, rows):

    #     semaphore = asyncio.Semaphore(self.max_concurrency)

    #     tasks = [self._score_row(row, semaphore) for row in rows]

    #     return await tqdm_asyncio.gather(
    #         *tasks,
    #         desc="Scoring with RAGAS",
    #         unit="question",
    #         colour="blue",
    #     )

    def evaluate_agent(self, test_data, agent):

        rows = self.prepare_rows(test_data, agent)

        dataset = EvaluationDataset.from_list(
            [{k: r[k] for k in ("user_input", "reference", "reference_tool_calls")}
             for r in rows]
        )
        result = evaluate(
            dataset=dataset,
            metrics=self.metrics,
            llm=self.evaluator_llm,
            run_config=self.run_config,
            raise_exceptions=False,  # failed jobs become NaN instead of crashing
            show_progress=True,
        )
        
        scored = result.to_pandas()

        # ragas returns the input columns too. Keep ONLY the metric scores,
        # otherwise concat creates duplicate column names and breaks later.
        self.metric_cols = [c for c in scored.columns if c not in RAGAS_INPUT_COLS]
        scored = scored[self.metric_cols].reset_index(drop=True)

        # scores = asyncio.run(self._evaluate_async(rows))
        # scored = pd.DataFrame(scores)
        
        df = pd.concat([pd.DataFrame(rows), scored], axis=1)

        # Keep the CSV readable
        for col in ("user_input", "reference_tool_calls", "tools_called"):
            df[col] = df[col].apply(_to_json)

        return df


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate the agent using RAGAS."
    )

    parser.add_argument("--dataset", default="data/eval_dataset.json")
    parser.add_argument("--output", default="results/agent_results.csv")
    parser.add_argument("--judge-model", default="qwen/qwen3.8-27b")
    parser.add_argument("--max-concurrency", type=int, default=1)

    args = parser.parse_args()

    # Initialize agent
    agent = ReactAgent()

    # Load evaluation cases
    evaluator = AgentEvaluator(
        judge_model=args.judge_model,
        max_concurrency=args.max_concurrency,
    )
    test_data = evaluator.load_dataset(args.dataset)

    print(f"Total evaluation cases: {len(test_data)}")

    # Evaluate
    df = evaluator.evaluate_agent(test_data, agent)

    # Save results
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)

    # metric_cols = [c for c in df.columns if c not in INPUT_COLS]
    metric_cols = evaluator.metric_cols

    print("\nEvaluation completed!")
    print("\nAverage scores (NaN failures are ignored):")
    print(df[metric_cols].mean(numeric_only=True).round(4).to_string())

    failed = int(df[metric_cols].isna().sum().sum())
    if failed:
        print(f"\nWarning: {failed} metric score(s) failed and are NaN in the CSV.")

    print(f"\nResults saved to: {args.output}")
    

if __name__ == "__main__":
    main()