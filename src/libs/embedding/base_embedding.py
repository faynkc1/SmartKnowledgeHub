"""Embedding abstract interface and factory for pluggable embedding backends."""

from abc import ABC, abstractmethod

from src.core.settings import Settings


class BaseEmbedding(ABC):
    """Abstract interface for text embedding."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Convert a list of texts to dense vectors.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors, one per input text.
            Each vector is a list of floats.
        """
        ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text.

        Args:
            text: Query string.

        Returns:
            Embedding vector as list of floats.
        """
        ...


class EmbeddingFactory:
    """Factory for creating Embedding instances based on settings."""

    _registry: dict[str, type[BaseEmbedding]] = {}

    @classmethod
    def register(cls, provider: str, impl_class: type[BaseEmbedding]) -> None:
        cls._registry[provider] = impl_class

    @classmethod
    def create(cls, settings: Settings) -> BaseEmbedding:
        provider = settings.embedding.provider
        if provider not in cls._registry:
            _import_default_providers()
        if provider not in cls._registry:
            raise ValueError(
                f"Unknown Embedding provider: '{provider}'. "
                f"Available: {list(cls._registry.keys())}"
            )
        return cls._registry[provider](settings)


def _import_default_providers() -> None:
    try:
        from src.libs.embedding.openai_embedding import OpenAIEmbedding  # noqa: F401
    except ImportError:
        pass
    try:
        from src.libs.embedding.azure_embedding import AzureEmbedding  # noqa: F401
    except ImportError:
        pass
    try:
        from src.libs.embedding.ollama_embedding import OllamaEmbedding  # noqa: F401
    except ImportError:
        pass
    try:
        from src.libs.embedding.sentence_transformer_embedding import SentenceTransformerEmbedding  # noqa: F401
    except ImportError:
        pass
