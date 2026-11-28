import time
import uuid
import json
import asyncio
import argparse
import pandas as pd
from pathlib import Path

from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.messages import AIMessage as RagasAI
from ragas.messages import HumanMessage as RagasHuman
from ragas.messages import ToolMessage as RagasTool
from ragas.messages import ToolCall
from ragas.integrations.langgraph import convert_to_ragas_messages
from ragas.metrics.collections import (
    AgentGoalAccuracyWithReference,
    ToolCallAccuracy,
)

from react_agent import ReactAgent

ITERATION_LIMIT_MSG = "Maximum tool execution iterations reached."
RUNS_CACHE = Path("runs_cache.json")
TRACE = False


# --------------------------------------------------------------------------
# Tracing helpers
# --------------------------------------------------------------------------
def trace(*args):
    if TRACE:
        print("   ", *args, flush=True)


def _short(text, n=300):
    text = str(text).replace("\n", " ")
    return text if len(text) <= n else text[:n] + "..."


def actual_tool_names(messages: list) -> list[str]:
    return [
        tc.name
        for m in messages
        if isinstance(m, RagasAI) and m.tool_calls
        for tc in m.tool_calls
    ]


def print_flow(case: dict, run: dict) -> None:
    """Print the conversation the agent actually had, step by step."""
    if not TRACE:
        return
    print(f"\n--- FLOW: {case['id']} ---")
    for i, m in enumerate(run["messages"], 1):
        if isinstance(m, RagasHuman):
            print(f" {i:>2}. [USER]     {_short(m.content)}")
        elif isinstance(m, RagasAI):
            if m.tool_calls:
                for tc in m.tool_calls:
                    print(f" {i:>2}. [AI->TOOL] {tc.name}({tc.args})")
            if m.content:
                print(f" {i:>2}. [AI]       {_short(m.content)}")
        elif isinstance(m, RagasTool):
            print(f" {i:>2}. [TOOL]     {_short(m.content)}")
    print(f" FINAL ANSWER : {_short(run['final_answer'])}")
    print(f" ERROR        : {run['error']}")
    print(f" TOOLS CALLED : {actual_tool_names(run['messages'])}")
    print(f" EXPECTED     : {[t['name'] for t in case['reference_tool_calls']]}")


# --------------------------------------------------------------------------
# Running the agent
# --------------------------------------------------------------------------
def run_case(agent: ReactAgent, case: dict) -> dict:
    thread_id = f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
    final_answer, error = "", None

    t0 = time.time()
    trace(f"thread_id={thread_id}")
    try:
        final_answer = agent.chat(case["user_input"], thread_id=thread_id)
    except Exception as e:  # noqa: BLE001 - keep evaluating other cases
        error = f"{type(e).__name__}: {e}"
        trace(f"agent raised {type(e).__name__}")
    trace(f"agent finished in {time.time() - t0:.1f}s")

    messages = convert_to_ragas_messages(agent.threads.get(thread_id, []))
    agent.reset(thread_id)

    run = {"messages": messages, "final_answer": final_answer, "error": error}
    print_flow(case, run)
    return run


# --------------------------------------------------------------------------
# Run cache (so you can re-judge without burning agent tokens)
# --------------------------------------------------------------------------
def save_runs(runs: list[dict]) -> None:
    payload = [
        {**r, "messages": [m.model_dump() for m in r["messages"]]}
        for r in runs
    ]
    RUNS_CACHE.write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )


def _rebuild_message(d: dict):
    kind = d.get("type")
    if kind == "ai":
        return RagasAI(**d)
    if kind == "tool":
        return RagasTool(**d)
    return RagasHuman(**d)


def load_runs() -> list[dict]:
    payload = json.loads(RUNS_CACHE.read_text(encoding="utf-8"))
    return [
        {**r, "messages": [_rebuild_message(m) for m in r["messages"]]}
        for r in payload
    ]


# --------------------------------------------------------------------------
# Judge + metrics
# --------------------------------------------------------------------------
def build_judge_llm(agent: ReactAgent, model: str | None = None):
    client = AsyncOpenAI(
        api_key=agent.llm.groq_api_key,
        base_url="https://api.groq.com/openai/v1",
    )
    chosen = model or agent.llm.model_name
    print(f"Judge model: {chosen}")
    return llm_factory(model=chosen, provider="groq", client=client)


def build_tool_metric() -> ToolCallAccuracy:
    # "flexible" ignores call order. Older versions may not support it.
    try:
        return ToolCallAccuracy(mode="flexible")
    except Exception:  # noqa: BLE001
        trace("flexible mode unsupported, using default ToolCallAccuracy")
        return ToolCallAccuracy()


def deterministic_checks(case: dict, run: dict) -> dict:
    called = actual_tool_names(run["messages"])
    allowed = {tc["name"] for tc in case["reference_tool_calls"]}
    answer = run["final_answer"].lower()
    failed = bool(run["error"])
    return {
        "tools_called": called,
        # A failed run can't pass: avoids all([]) == True for empty keyword lists.
        "answer_contains_all": (not failed)
        and all(k.lower() in answer for k in case["expected_keywords"]),
        "no_unexpected_tools": set(called) <= allowed,
        "hit_iteration_limit": run["final_answer"] == ITERATION_LIMIT_MSG,
    }


def _value(result):
    """Metric results expose .value; fall back to the raw object."""
    return getattr(result, "value", result)


async def _score_all(
    cases: list[dict], runs: list[dict], judge, delay: float
) -> list[dict]:
    goal_metric = AgentGoalAccuracyWithReference(llm=judge)
    tool_metric = build_tool_metric()

    scores = []
    for c, r in zip(cases, runs):
        print(f"\n[JUDGE] case={c['id']}")
        s = {
            "agent_goal_accuracy": None,
            "tool_call_accuracy": None,
            "metric_error": None,
        }

        # Don't produce misleading 0.0 scores for runs that crashed.
        if r["error"]:
            print("    skipped (agent run failed)")
            s["metric_error"] = "skipped: agent run failed"
            scores.append(s)
            continue

        errs = []

        # Goal accuracy: all cases
        t0 = time.time()
        trace("goal accuracy: calling judge...")
        try:
            res = await goal_metric.ascore(
                user_input=r["messages"],
                reference=c["reference"],
            )
            s["agent_goal_accuracy"] = _value(res)
            print(f"    goal accuracy = {s['agent_goal_accuracy']}  ({time.time() - t0:.1f}s)")
        except Exception as e:  # noqa: BLE001
            errs.append(f"goal: {type(e).__name__}: {e}")
            print(f"    goal accuracy FAILED: {type(e).__name__}")

        await asyncio.sleep(delay)

        # Tool call accuracy: only cases that expect >= 1 tool call
        if c["reference_tool_calls"]:
            t0 = time.time()
            trace("tool call accuracy: scoring...")
            try:
                res = await tool_metric.ascore(
                    user_input=r["messages"],
                    reference_tool_calls=[
                        ToolCall(name=t["name"], args=t["args"])
                        for t in c["reference_tool_calls"]
                    ],
                )
                s["tool_call_accuracy"] = _value(res)
                print(f"    tool accuracy = {s['tool_call_accuracy']}  ({time.time() - t0:.1f}s)")
            except Exception as e:  # noqa: BLE001
                errs.append(f"tool: {type(e).__name__}: {e}")
                print(f"    tool accuracy FAILED: {type(e).__name__}")
        else:
            trace("tool call accuracy: n/a (no tools expected)")

        s["metric_error"] = " | ".join(errs) or None
        scores.append(s)

    return scores


def run_ragas(
    cases: list[dict], runs: list[dict], judge, delay: float = 2.0
) -> pd.DataFrame:
    print("\n================ JUDGING ================")
    scores = asyncio.run(_score_all(cases, runs, judge, delay))

    rows = []
    for c, r, s in zip(cases, runs, scores):
        rows.append(
            {
                "id": c["id"],
                "agent_goal_accuracy": s["agent_goal_accuracy"],
                "tool_call_accuracy": s["tool_call_accuracy"],  # None = n/a
                **deterministic_checks(c, r),
                "final_answer": r["final_answer"],
                "error": r["error"],
                "metric_error": s["metric_error"],
            }
        )

    df = pd.DataFrame(rows)
    for col in ("agent_goal_accuracy", "tool_call_accuracy"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    global TRACE

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/evaluation_dataset.json")
    parser.add_argument("--out", default="eval_results.csv")
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Separate Groq model for judging (its quota is separate from the agent's).",
    )
    parser.add_argument(
        "--reuse-runs",
        action="store_true",
        help=f"Skip running the agent; load saved runs from {RUNS_CACHE}.",
    )
    parser.add_argument(
        "--case-delay", type=float, default=3.0,
        help="Seconds to sleep between agent cases.",
    )
    parser.add_argument(
        "--judge-delay", type=float, default=2.0,
        help="Seconds to sleep between judge calls.",
    )
    parser.add_argument(
        "--trace", action="store_true",
        help="Print detailed execution flow.",
    )
    args = parser.parse_args()
    TRACE = args.trace

    print(f"[main] dataset={args.dataset} trace={TRACE} reuse_runs={args.reuse_runs}")
    cases = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    print(f"[main] loaded {len(cases)} cases")

    agent = ReactAgent()
    judge = build_judge_llm(agent, args.judge_model)

    if args.reuse_runs:
        runs = load_runs()
        if len(runs) != len(cases):
            raise SystemExit(
                f"Cache has {len(runs)} runs but dataset has {len(cases)} cases. "
                "Re-run without --reuse-runs."
            )
        print(f"[main] loaded {len(runs)} cached runs from {RUNS_CACHE}")
        for c, r in zip(cases, runs):
            print_flow(c, r)
    else:
        runs = []
        for n, case in enumerate(cases, 1):
            print(f"\n=== Running case {n}/{len(cases)}: {case['id']} ===")
            runs.append(run_case(agent, case))
            time.sleep(args.case_delay)
        save_runs(runs)
        print(f"\n[main] saved agent runs to {RUNS_CACHE}")

    report = run_ragas(cases, runs, judge, delay=args.judge_delay)
    report.to_csv(args.out, index=False)

    print("\n================ RESULTS ================")
    print(
        report[
            [
                "id",
                "agent_goal_accuracy",
                "tool_call_accuracy",
                "answer_contains_all",
                "no_unexpected_tools",
                "hit_iteration_limit",
            ]
        ].to_string(index=False)
    )

    problems = report[report["error"].notna() | report["metric_error"].notna()][
        ["id", "error", "metric_error"]
    ]
    if not problems.empty:
        print("\n---------------- ERRORS ----------------")
        for _, row in problems.iterrows():
            print(f"[{row['id']}]")
            if row["error"]:
                print(f"  agent : {str(row['error'])[:200]}")
            if row["metric_error"]:
                print(f"  metric: {str(row['metric_error'])[:200]}")

    print("\n---------------- AVERAGES ----------------")
    print(f"Agent goal accuracy : {report['agent_goal_accuracy'].mean():.2f}")
    print(f"Tool call accuracy  : {report['tool_call_accuracy'].mean():.2f}  (cases with expected tools)")
    print(f"Answer contains all : {report['answer_contains_all'].mean():.2f}")
    print(f"No unexpected tools : {report['no_unexpected_tools'].mean():.2f}")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()