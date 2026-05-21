"""Recursive character text splitter wrapping LangChain's implementation."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.core.settings import Settings
from src.libs.splitter.base_splitter import BaseSplitter, SplitterFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class RecursiveSplitter(BaseSplitter):
    """Splitter that recursively splits text using a hierarchy of separators.

    Wraps LangChain's RecursiveCharacterTextSplitter with settings-driven config.
    """

    def __init__(self, settings: Settings):
        s = settings.splitter
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=s.chunk_size,
            chunk_overlap=s.chunk_overlap,
            separators=s.separators,
            keep_separator=True,
            is_separator_regex=False,
        )

    def split_text(self, text: str) -> list[str]:
        _log.info("RecursiveSplitter.split_text: len=%d", len(text))
        chunks = self._splitter.split_text(text)
        _log.info("RecursiveSplitter: produced %d chunks", len(chunks))
        return chunks


SplitterFactory.register("recursive", RecursiveSplitter)
