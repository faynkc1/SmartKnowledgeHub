"""LLM abstract interface and factory for pluggable LLM backends."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from src.core.settings import Settings


# ---------------------------------------------------------------------------
# Shared types
# ---------------------------------------------------------------------------

@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class ChatResponse:
    content: str
    usage: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class BaseLLM(ABC):
    """Abstract interface for LLM chat completion."""

    @abstractmethod
    def chat(self, messages: list[ChatMessage], **kwargs: Any) -> ChatResponse:
        """Send a list of messages and return the assistant's response."""
        ...


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class LLMFactory:
    """Factory for creating LLM instances based on settings."""

    _registry: dict[str, type[BaseLLM]] = {}

    @classmethod
    def register(cls, provider: str, impl_class: type[BaseLLM]) -> None:
        cls._registry[provider] = impl_class

    @classmethod
    def create(cls, settings: Settings) -> BaseLLM:
        provider = settings.llm.provider
        if provider not in cls._registry:
            # Lazy import to allow registration
            _import_default_providers()
        if provider not in cls._registry:
            raise ValueError(
                f"Unknown LLM provider: '{provider}'. "
                f"Available: {list(cls._registry.keys())}"
            )
        return cls._registry[provider](settings)


def _import_default_providers() -> None:
    """Lazy-import built-in LLM providers to register them."""
    try:
        from src.libs.llm.openai_llm import OpenAILLM  # noqa: F401
    except ImportError:
        pass
    try:
        from src.libs.llm.azure_llm import AzureLLM  # noqa: F401
    except ImportError:
        pass
    try:
        from src.libs.llm.deepseek_llm import DeepSeekLLM  # noqa: F401
    except ImportError:
        pass
    try:
        from src.libs.llm.ollama_llm import OllamaLLM  # noqa: F401
    except ImportError:
        pass
