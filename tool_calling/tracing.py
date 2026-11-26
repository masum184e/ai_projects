import os
from decouple import config

_configured: bool | None = None


def setup_tracing(project: str | None = None) -> bool:
    """
    python-decouple reads .env but does NOT put values into os.environ,
    while LangSmith only reads os.environ. So copy them across here.

    Safe to call from multiple entry points (ingestion, generation);
    only the first call does the work.
    """
    global _configured
    if _configured is not None:
        return _configured

    enabled = str(config("LANGSMITH_TRACING", default="true")).lower() == "true"
    api_key = config("LANGSMITH_API_KEY", default="")

    if not enabled or not api_key:
        os.environ["LANGSMITH_TRACING"] = "false"
        print("LangSmith tracing: DISABLED")
        _configured = False
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGSMITH_PROJECT"] = project or config(
        "LANGSMITH_PROJECT", default="tool-project"
    )
    endpoint = config("LANGSMITH_ENDPOINT", default="")
    if endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = endpoint

    print(f"LangSmith tracing: ENABLED (project={os.environ['LANGSMITH_PROJECT']})")
    _configured = True
    return 
    
def drop_self(inputs: dict) -> dict:
    """Keep `self` (model object, API key holder) out of the trace inputs."""
    return {k: v for k, v in inputs.items() if k != "self"}