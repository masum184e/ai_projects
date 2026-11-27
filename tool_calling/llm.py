from decouple import config
from langchain_groq import ChatGroq

# Verify against https://console.groq.com/docs/models — Groq rotates models.
DEFAULT_MODEL = "qwen/qwen3.8-27b"


class LLM:

    def __init__(
        self,
        model_name: str | None = None,
        temperature: float = 0.6,   # Qwen3 thinking mode: avoid 0.0 (repetition loops)
        max_tokens: int = 512,     # reasoning tokens count toward this budget
    ):
        # Model can be overridden from .env without touching code.
        self.model_name = model_name or config("GROQ_MODEL", default=DEFAULT_MODEL)

        print(f"Using Groq model: {self.model_name}")

        self.model = ChatGroq(
            model=self.model_name,
            api_key=config("GROQ_API_KEY"),
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_format="parsed",  # keep <think> text out of .content
            timeout=60,
            max_retries=2,
        )

    def get_model(self) -> ChatGroq:
        """Return the underlying LangChain chat model."""
        return self.model
    
    @property
    def groq_api_key(self):
        return config("GROQ_API_KEY")