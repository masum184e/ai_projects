# import os
import json
# import uuid
import argparse
# import pandas as pd
from decouple import config
# from tqdm import tqdm
from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas import evaluate, EvaluationDataset, RunConfig
# from ragas.messages import AIMessage
# from ragas.integrations.langgraph import convert_to_ragas_messages
from ragas.metrics import (
    AgentGoalAccuracyWithReference,
    ToolCallAccuracy,
)

from react_agent import ReactAgent


# # Fields RAGAS needs for a multi-turn sample (everything else is a metric column)
# RAGAS_FIELDS = ("user_input", "reference", "reference_tool_calls")
# INPUT_COLS = set(RAGAS_FIELDS)


class AgentEvaluator:

    def __init__(self, judge_model="qwen/qwen3.8-27b", max_concurrency=1):

        self.max_concurrency = max_concurrency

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

#     def prepare_rows(self, test_data, agent):
#         rows = []

#         for item in tqdm(test_data, desc="Running Agent", unit="case", colour="green"):
#             thread_id = f"eval-{item['id']}-{uuid.uuid4().hex[:6]}"

#             try:
#                 answer = agent.chat(item["user_input"], thread_id=thread_id)
#                 messages = convert_to_ragas_messages(agent.threads.get(thread_id, []))
#                 if not messages:
#                     raise ValueError("no messages recorded for this thread")
#             except Exception as e:
#                 print(f"\n[{item['id']}] agent failed: {type(e).__name__}: {e}")
#                 continue
#             finally:
#                 agent.reset(thread_id)

#             tools_called = [
#                 tc.name
#                 for m in messages
#                 if isinstance(m, AIMessage) and m.tool_calls
#                 for tc in m.tool_calls
#             ]

#             rows.append({
#                 "user_input": messages,  # the full conversation the agent had
#                 "reference": item["reference"],
#                 "reference_tool_calls": item["reference_tool_calls"],
#                 # kept for the CSV only
#                 "id": item["id"],
#                 "question": item["user_input"],
#                 "answer": answer,
#                 "tools_called": tools_called,
#             })

#         return rows

#     def score(self, rows, metric):
#         dataset = EvaluationDataset.from_list(
#             [{k: r[k] for k in RAGAS_FIELDS} for r in rows]
#         )

#         result = evaluate(
#             dataset=dataset,
#             metrics=[metric],
#             llm=self.evaluator_llm,
#             run_config=self.run_config,
#             raise_exceptions=False,  # failed jobs become NaN instead of crashing
#             show_progress=True,
#         )

#         scores = result.to_pandas()
#         metric_col = [c for c in scores.columns if c not in INPUT_COLS][0]

#         return scores[metric_col].tolist()

#     def evaluate_agent(self, test_data, agent):

#         rows = self.prepare_rows(test_data, agent)
#         if not rows:
#             raise SystemExit("No agent runs succeeded, nothing to evaluate.")

#         # Goal accuracy: every case
#         goal = self.score(rows, self.goal_metric)

#         # Tool call accuracy: only cases that expect at least one tool call
#         tool = [float("nan")] * len(rows)
#         tool_idx = [i for i, r in enumerate(rows) if r["reference_tool_calls"]]
#         if tool_idx:
#             tool_scores = self.score([rows[i] for i in tool_idx], self.tool_metric)
#             for i, s in zip(tool_idx, tool_scores):
#                 tool[i] = s

#         return pd.DataFrame({
#             "id": [r["id"] for r in rows],
#             "question": [r["question"] for r in rows],
#             "answer": [r["answer"] for r in rows],
#             "tools_called": [json.dumps(r["tools_called"]) for r in rows],
#             "expected_tools": [
#                 json.dumps([t["name"] for t in r["reference_tool_calls"]])
#                 for r in rows
#             ],
#             "agent_goal_accuracy": goal,
#             "tool_call_accuracy": tool,
#         })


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

#     # Evaluate
#     df = evaluator.evaluate_agent(test_data, agent)

#     # Save results
#     os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
#     df.to_csv(args.output, index=False)

#     metric_cols = ["agent_goal_accuracy", "tool_call_accuracy"]

#     print("\nEvaluation completed!")
#     print("\nAverage scores (NaN failures are ignored):")
#     print(df[metric_cols].mean(numeric_only=True).round(4).to_string())

#     # Tool accuracy is expected to be NaN for cases that need no tool
#     needs_tool = df["expected_tools"] != "[]"
#     failed = int(df["agent_goal_accuracy"].isna().sum()) + int(
#         df.loc[needs_tool, "tool_call_accuracy"].isna().sum()
#     )
#     if failed:
#         print(f"\nWarning: {failed} metric score(s) failed and are NaN in the CSV.")

#     print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()