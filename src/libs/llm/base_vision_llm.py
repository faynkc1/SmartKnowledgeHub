"""Vision LLM abstract interface and factory integration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.core.settings import Settings
from src.observability.logger import get_logger

_log = get_logger(__name__)


@dataclass
class VisionChatResponse:
    content: str
    usage: dict = field(default_factory=dict)


class BaseVisionLLM(ABC):
    """Abstract interface for multimodal Vision LLM capable of image understanding."""

    @abstractmethod
    def chat_with_image(self, text: str, image_path: str) -> VisionChatResponse:
        """Send text prompt + image and return the response.

        Args:
            text: The textual prompt describing what to extract/describe.
            image_path: Path to the image file.

        Returns:
            VisionChatResponse with the generated description.
        """
        ...


# Integration point for LLMFactory to also create vision LLMs.
# This is separate from the text-only LLMFactory, but shares the registry pattern.


class VisionLLMFactory:
    """Factory for creating Vision LLM instances."""

    _registry: dict[str, type[BaseVisionLLM]] = {}

    @classmethod
    def register(cls, provider: str, impl_class: type[BaseVisionLLM]) -> None:
        cls._registry[provider] = impl_class

    @classmethod
    def create(cls, settings: Settings) -> BaseVisionLLM:
        provider = settings.llm.provider  # reuse llm provider setting
        if provider not in cls._registry:
            _import_providers()
        if provider not in cls._registry:
            raise ValueError(
                f"No Vision LLM registered for provider '{provider}'. "
                f"Available: {list(cls._registry.keys())}"
            )
        return cls._registry[provider](settings)


def _import_providers() -> None:
    try:
        from src.libs.llm.azure_vision_llm import AzureVisionLLM  # noqa: F401
    except ImportError:
        pass
