from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from llm import LLM
from tracing import setup_tracing, drop_self
from tools import add_numbers, get_weather, get_user_info

SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "Use available tools when necessary. "
    "Combine tool results into a clear answer."
)

def _extract_text(message) -> str:
    """Return plain text from a message whose content may be a str or a list of blocks."""
    content = message.content
    if isinstance(content, str):
        return content

    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)

def _annotate_run(**metadata) -> None:
    """Attach metadata to the current LangSmith run (no-op if tracing is off)."""
    run = get_current_run_tree()
    if run is not None:
        run.metadata.update(metadata)

class ToolAgent:

    def __init__(self):

        # Enable tracing BEFORE building/invoking anything
        self.tracing_enabled = setup_tracing()

        # Get raw model
        self.llm = LLM().get_model()

        # Register tools
        self.tools = [
            add_numbers,
            get_weather,
            get_user_info,
        ]

        self.tool_map = {t.name: t for t in self.tools}

        # Bind tools
        self.llm_with_tools = self.llm.bind_tools(self.tools)

        self.max_iterations = 10

        # Conversation memory: thread_id -> list of messages
        self.threads: dict[str, list] = {}

    def execute_tool(self, tool_call: dict) -> tuple[str, bool]:
        """Run one tool call. Returns (content, is_error)."""
        run = get_current_run_tree()

        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        print(f"Executing {tool_name} with {tool_args}")

        selected_tool = self.tool_map.get(tool_name)
        if selected_tool is None:
            if run:
                run.add_tags(["tool:error", "tool:not-found"])
            return f"Error: tool '{tool_name}' not found.", True

        try:
            result = str(
                selected_tool.invoke(
                    tool_args,
                    config={"tags": [f"tool:{tool_name}"]},
                )
            )
            if run:
                run.add_tags(["tool:success"])
            return result, False
        except Exception as e:  # noqa: BLE001
            print(f"Tool {tool_name} failed")
            if run:
                run.add_tags(["tool:error", f"tool:error:{type(e).__name__}"])
            return f"Error: {type(e).__name__}: {e}", True

    # ------------------------------------------------------------------
    # All tool calls for one step.
    # Static tag goes in the decorator; step tag comes from the caller.
    # ------------------------------------------------------------------
    @traceable(
        run_type="chain",
        name="execute_tool_calls",
        tags=["agent:tool-execution"],
        process_inputs=drop_self,
    )
    def execute_tool_calls(self, response, messages):
        """Execute all requested tool calls and append results to messages."""

        any_error = False
        
        for tool_call in response.tool_calls:
            content, is_error = self.execute_tool(tool_call)
            any_error = any_error or is_error

            messages.append(
                ToolMessage(
                    content=content,
                    tool_call_id=tool_call["id"],
                    name=tool_call["name"],
                    status="error" if is_error else "success",
                )
            )

        _annotate_run(
            num_tool_calls=len(response.tool_calls),
            had_tool_error=any_error,
        )

        return messages

    @traceable(
        run_type="chain",
        name="tool_agent_chat",
        tags=["agent:tool-initialization"],
        process_inputs=drop_self,
    )
    def chat(self, user_input: str, thread_id: str = "default") -> str:

        _annotate_run(
            thread_id=thread_id,
            model=self.model_name,
            max_iterations=self.max_iterations,
        )
        
        # Load this thread's history, or start it with the system prompt
        messages = self.threads.setdefault(
            thread_id, [SystemMessage(content=SYSTEM_PROMPT)]
        )
        messages.append(HumanMessage(content=user_input))

        print(f"User input: {user_input}")
        print(f"Thread {thread_id}: {len(messages)} messages")

        for step in range(1, self.max_iterations + 1):

            # Tags go on the LLM span itself via config.
            response = self.llm_with_tools.invoke(
                messages,
                config={
                    "tags": [
                        "agent:tool-call-llm-invocation",
                        f"agent:tool-call-llm-invocation:step-{step}",
                    ],
                    "metadata": {"step": step, "thread_id": thread_id},
                },
            )

            print(f"Step {step} tool calls: {response.tool_calls}")

            # Append the AIMessage as-is so tool_calls stay in the right format.
            messages.append(response)

            # No more tool calls -> final answer
            if not response.tool_calls:
                _annotate_run(steps_used=step, hit_iteration_limit=False)
                return _extract_text(response)

            messages = self.execute_tool_calls(
                response,
                messages,
                langsmith_extra={
                    "tags": [f"agent:tool-execution:step-{step}"],
                    "metadata": {"step": step},
                },
            )

        _annotate_run(steps_used=self.max_iterations, hit_iteration_limit=True)
        print(f"Hit max iterations ({self.max_iterations})")
        return "Maximum tool execution iterations reached."

    def reset(self, thread_id: str = "default") -> None:
        """Forget a thread's history."""
        self.threads.pop(thread_id, None)

    @property
    def model_name(self) -> str:
        return getattr(self.llm, "model_name", "unknown")

def main():

    agent = ToolAgent()
    thread_id = "tool_agent"

    response = agent.chat(
        "Calculate 10 + 20. "
        "Get the weather in Dhaka. "
        "Get information about user 101."
        "add 10 more with previous sum"
        ,
        thread_id=thread_id,
    )
    print("\nFinal Answer:")
    print(response)

    # # Same thread_id -> the agent remembers the previous turn
    # follow_up = agent.chat(
    #     "What was the weather city I asked about, and how old is that user?",
    #     thread_id=thread_id,
    # )
    # print("\nFollow-up Answer:")
    # print(follow_up)


if __name__ == "__main__":
    main()