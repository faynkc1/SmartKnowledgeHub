"""Abstract base loader interface."""

from abc import ABC, abstractmethod

from src.core.types import Document


class BaseLoader(ABC):
    """Abstract interface for document loaders."""

    @abstractmethod
    def load(self, path: str) -> Document:
        """Load a document from path and return a Document object.

        Args:
            path: File path to the document.

        Returns:
            A Document with text content and metadata.
        """
        ...
