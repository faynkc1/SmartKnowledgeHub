"""SchemaRetriever: semantic search over the Schema Knowledge Base.

Queries the schema_knowledge ChromaDB collection to find the most relevant
tables and columns for a given structured query intent.
"""

from __future__ import annotations

from src.core.query_engine.dense_retriever import DenseRetriever
from src.core.settings import Settings
from src.core.types import RetrievalResult
from src.ingestion.embedding.dense_encoder import DenseEncoder
from src.libs.vector_store.chroma_store import ChromaStore
from src.observability.logger import get_logger

_log = get_logger(__name__)


class SchemaRetriever:
    """Retrieves relevant table/column schema definitions from the Schema KB.

    Uses semantic search to find the most relevant DDL fragments for a
    user's structured query, providing the context needed for Text-to-SQL.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._encoder = DenseEncoder(settings)
        self._store = ChromaStore(settings, collection_name=settings.schema_kb.collection_name)
        self._top_k = settings.schema_kb.top_k

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievalResult]:
        """Retrieve the most relevant schema chunks for a structured query.

        Returns a mix of table-level and column-level chunks.
        """
        if top_k is None:
            top_k = self._top_k

        vector = self._encoder.encode_query(query)
        results = self._store.query(vector, top_k=top_k)

        _log.info(
            "SchemaRetriever: query='%s', top_k=%d, results=%d",
            query[:80], top_k, len(results),
        )
        return [
            RetrievalResult(
                chunk_id=r.id,
                score=r.score,
                text=r.text,
                metadata=r.metadata,
            )
            for r in results
        ]

    def get_table_context(self, query: str, top_k: int | None = None) -> str:
        """Retrieve schema context and format it as a DDL prompt for Text-to-SQL.

        Returns a formatted string containing the relevant table and column definitions.
        """
        results = self.retrieve(query, top_k=top_k)

        # Collect unique tables and their columns
        tables: dict[str, dict] = {}
        for r in results:
            tname = r.metadata.get("table_name", "")
            if not tname:
                continue
            if tname not in tables:
                tables[tname] = {"meta": r.metadata, "columns": [], "table_text": ""}

            schema_type = r.metadata.get("schema_type", "")
            if schema_type == "table":
                tables[tname]["table_text"] = r.text
            elif schema_type == "column":
                col_name = r.metadata.get("column_name", "")
                if col_name and col_name not in tables[tname]["columns"]:
                    tables[tname]["columns"].append(col_name)

        # Build DDL prompt
        parts = []
        for tname, tinfo in tables.items():
            if tinfo["table_text"]:
                parts.append(tinfo["table_text"])
                parts.append("")
            else:
                parts.append(f"【表名】{tname}")
                if tinfo["columns"]:
                    parts.append(f"【相关字段】{', '.join(tinfo['columns'])}")
                parts.append("")

        if not parts:
            _log.warning("SchemaRetriever: no relevant schema found for query '%s'", query[:80])
            return ""

        context = "\n".join(parts)
        _log.info(
            "SchemaRetriever.get_table_context: %d tables for query '%s'",
            len(tables), query[:80],
        )
        return context
