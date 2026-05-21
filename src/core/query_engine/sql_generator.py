"""SQLGenerator: LLM-based Text-to-SQL generation using Schema RAG context."""

from __future__ import annotations

from pathlib import Path

from src.core.settings import Settings
from src.libs.llm.base_llm import ChatMessage, LLMFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class SQLGenerator:
    """Generates SQL statements from natural language queries using Schema RAG context.

    Reads prompt templates from config/prompts/ for generation and repair.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._llm = LLMFactory.create(settings)
        prompt_root = Path(__file__).resolve().parent.parent.parent.parent / "config" / "prompts"

        gen_path = prompt_root / "sql_generation.txt"
        self._gen_template = gen_path.read_text(encoding="utf-8") if gen_path.exists() else ""

        repair_path = prompt_root / "sql_repair.txt"
        self._repair_template = repair_path.read_text(encoding="utf-8") if repair_path.exists() else ""

    def generate(self, query: str, schema_context: str) -> str:
        """Generate an SQL statement from a natural language query.

        Args:
            query: The structured sub-intent query text.
            schema_context: DDL and table/column descriptions from SchemaRetriever.

        Returns:
            A SELECT SQL statement, or "NO_SQL" if not translatable.
        """
        if not self._gen_template:
            _log.warning("SQLGenerator: generation prompt not found")
            return "NO_SQL"

        if not schema_context:
            _log.warning("SQLGenerator: empty schema context, cannot generate SQL")
            return "NO_SQL"

        prompt = self._gen_template.format(schema_context=schema_context, query=query)

        try:
            resp = self._llm.chat([ChatMessage(role="user", content=prompt)], temperature=0.0)
            sql = self._sanitize(resp.content)
            _log.info("SQLGenerator: query='%s' -> SQL='%s'", query[:60], sql[:120])
            return sql
        except Exception as e:
            _log.error("SQLGenerator failed: %s", e)
            return "NO_SQL"

    def repair(self, query: str, schema_context: str, failed_sql: str, error: str) -> str:
        """Attempt to repair a failed SQL statement.

        Args:
            query: Original user query text.
            schema_context: DDL context.
            failed_sql: The SQL that caused the error.
            error: The error message from MySQL.

        Returns:
            A repaired SQL statement, or "NO_SQL" if repair is impossible.
        """
        if not self._repair_template:
            _log.warning("SQLGenerator: repair prompt not found")
            return "NO_SQL"

        prompt = self._repair_template.format(
            schema_context=schema_context,
            query=query,
            sql=failed_sql,
            error=error,
        )

        try:
            resp = self._llm.chat([ChatMessage(role="user", content=prompt)], temperature=0.0)
            sql = self._sanitize(resp.content)
            _log.info("SQLGenerator repair: error='%s' -> repaired SQL='%s'", error[:80], sql[:120])
            return sql
        except Exception as e:
            _log.error("SQLGenerator repair failed: %s", e)
            return "NO_SQL"

    @staticmethod
    def _sanitize(raw: str) -> str:
        """Clean up LLM output to extract the SQL statement."""
        sql = raw.strip()
        # Strip markdown code fences
        if sql.startswith("```"):
            lines = sql.split("\n")
            # Remove first fence line
            if lines[0].startswith("```"):
                lines = lines[1:]
            # Remove last fence line
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            sql = "\n".join(lines).strip()
        # Remove leading/trailing quotes
        if sql.startswith('"') and sql.endswith('"'):
            sql = sql[1:-1]
        if sql.startswith("'") and sql.endswith("'"):
            sql = sql[1:-1]
        return sql
