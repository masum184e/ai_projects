from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import wrap_tool_call

from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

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


@wrap_tool_call
def tool_error_handling(request, handler):
    """Equivalent of ToolAgent.execute_tool: log, tag, and turn exceptions into error ToolMessages."""
    tool_call = request.tool_call
    tool_name = tool_call["name"]
    print(f"Executing {tool_name} with {tool_call['args']}")

    run = get_current_run_tree()
    try:
        result = handler(request)
        if run:
            run.add_tags([f"tool:{tool_name}", "tool:success"])
        return result
    except Exception as e:  # noqa: BLE001
        print(f"Tool {tool_name} failed")
        if run:
            run.add_tags(["tool:error", f"tool:error:{type(e).__name__}"])
        return ToolMessage(
            content=f"Error: {type(e).__name__}: {e}",
            tool_call_id=tool_call["id"],
            name=tool_name,
            status="error",
        )

class ReactAgent:

    def __init__(self):

        # Enable tracing BEFORE building/invoking anything
        self.tracing_enabled = setup_tracing()
        self.threads = {}

        # Get raw model
        self.llm = LLM()
        self.model = self.llm.get_model()

        # Register tools
        self.tools = [
            add_numbers,
            get_weather,
            get_user_info,
        ]

        self.max_iterations = 10

        # In-memory conversation state (swap for a persistent checkpointer in prod)
        self.checkpointer = InMemorySaver()

        # Create agent
        self.agent = create_agent(
            model=self.model,
            tools=self.tools,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=self.checkpointer,
            middleware=[tool_error_handling],
        )

    def chat(self, user_input: str, thread_id: str = "default") -> str:

        _annotate_run(
            thread_id=thread_id,
            model=self.model_name,
            max_iterations=self.max_iterations,
        )

        print(f"User input: {user_input}")

        result = self.agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={
                # Each loop = model node + tools node, so ~2 graph steps per iteration
                "recursion_limit": self.max_iterations * 2 + 1,
                "configurable": {"thread_id": thread_id},
                 "run_name": "react_agent",
                "tags": ["agent:tool-initialization-with-llm-invocation"],
                "metadata": {"thread_id": thread_id},
            },
        )

        self.threads[thread_id] = result["messages"]
        return _extract_text(result["messages"][-1])

    def reset(self, thread_id: str = "default") -> None:
        """Forget a thread's history."""
        self.checkpointer.delete_thread(thread_id)
        self.threads.pop(thread_id, None)

    @property
    def model_name(self) -> str:
        return getattr(self.model, "model_name", "unknown")

    @property
    def groq_api_key(self):
        return self.llm.groq_api_key
    
def main():

    agent = ReactAgent()
    thread_id = "create_agent"

    response = agent.chat(
        "who is elon musk? "
        "Calculate 10 + 20. "
        "Get the weather in Dhaka. "
        "Get information about user 101. "
        "Add 10 more with the previous sum.",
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