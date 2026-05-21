"""Splitter abstract interface and factory for pluggable chunking strategies."""

from abc import ABC, abstractmethod

from src.core.settings import Settings


class BaseSplitter(ABC):
    """Abstract interface for text chunking / splitting."""

    @abstractmethod
    def split_text(self, text: str) -> list[str]:
        """Split a text string into a list of chunk strings.

        Args:
            text: The full text to split.

        Returns:
            List of text chunks.
        """
        ...


class SplitterFactory:
    """Factory for creating Splitter instances based on settings."""

    _registry: dict[str, type[BaseSplitter]] = {}

    @classmethod
    def register(cls, provider: str, impl_class: type[BaseSplitter]) -> None:
        cls._registry[provider] = impl_class

    @classmethod
    def create(cls, settings: Settings) -> BaseSplitter:
        provider = settings.splitter.provider
        if provider not in cls._registry:
            _import_default_providers()
        if provider not in cls._registry:
            raise ValueError(
                f"Unknown Splitter provider: '{provider}'. "
                f"Available: {list(cls._registry.keys())}"
            )
        return cls._registry[provider](settings)


def _import_default_providers() -> None:
    try:
        from src.libs.splitter.recursive_splitter import RecursiveSplitter  # noqa: F401
    except ImportError:
        pass
