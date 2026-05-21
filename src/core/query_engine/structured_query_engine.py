"""StructuredQueryEngine: orchestrates Text-to-SQL pipeline for structured queries.

Pipeline: SchemaRetriever → SQLGenerator → SQLExecutor (with repair retry).
Converts structured sub-intents into SQL query results, formatting them as
text context for downstream LLM generation.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.core.query_engine.schema_retriever import SchemaRetriever
from src.core.query_engine.sql_executor import SQLExecutor, SQLResult
from src.core.query_engine.sql_generator import SQLGenerator
from src.core.settings import Settings
from src.observability.logger import get_logger

_log = get_logger(__name__)


@dataclass
class StructuredResult:
    """Result from the structured query pipeline."""
    success: bool
    query_text: str = ""
    sql: str = ""
    columns: list[str] | None = None
    rows: list[list] | None = None
    error: str = ""
    schema_context_used: str = ""
    formatted_text: str = ""


class StructuredQueryEngine:
    """Orchestrates the full Text-to-SQL pipeline for structured queries.

    Usage:
        engine = StructuredQueryEngine(settings)
        result = engine.execute(SubIntent(type="structured", text="2号楼设备列表"))
        # result.formatted_text contains a table-like string for LLM context
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._schema_retriever = SchemaRetriever(settings)
        self._sql_generator = SQLGenerator(settings)
        self._sql_executor = SQLExecutor(settings)

    def execute(self, query_text: str, top_k: int | None = None) -> StructuredResult:
        """Execute a structured query through the Text-to-SQL pipeline.

        Args:
            query_text: The structured sub-intent query text.
            top_k: Number of schema chunks to retrieve (default from settings).

        Returns:
            StructuredResult with SQL, data, and formatted text.
        """
        result = StructuredResult(success=False, query_text=query_text)

        # Step 1: Retrieve relevant schema
        schema_context = self._schema_retriever.get_table_context(query_text, top_k=top_k)
        result.schema_context_used = schema_context

        if not schema_context:
            result.error = "No relevant schema found for structured query"
            result.formatted_text = f"[结构化查询] 未找到与 '{query_text}' 相关的数据库表结构"
            _log.warning("StructuredQueryEngine: %s", result.error)
            return result

        # Step 2: Generate SQL
        sql = self._sql_generator.generate(query_text, schema_context)
        result.sql = sql

        if sql.upper() == "NO_SQL":
            result.error = "Query not translatable to SQL"
            result.formatted_text = f"[结构化查询] '{query_text}' 无法转换为 SQL 查询"
            return result

        # Step 3: Execute SQL with retry
        sql_result = self._sql_executor.execute_with_retry(
            sql,
            repair_fn=self._sql_generator.repair,
            query=query_text,
            schema_context=schema_context,
        )

        if sql_result.success:
            result.success = True
            result.columns = sql_result.columns
            result.rows = sql_result.rows
            result.formatted_text = self._format_result(sql_result, query_text)
        else:
            result.error = sql_result.error
            result.formatted_text = self._format_error(query_text, sql, sql_result.error)
            _log.warning("StructuredQueryEngine: SQL execution failed after retries: %s", sql_result.error)

        return result

    @staticmethod
    def _format_result(result: SQLResult, query_text: str) -> str:
        """Format SQL results as readable text for LLM context."""
        if result.row_count == 0:
            return f"[结构化查询结果] '{query_text}' 的查询没有返回任何数据"

        lines = [
            f"[结构化查询结果] 查询: {query_text}",
            f"返回 {result.row_count} 条记录:",
            "",
        ]

        if result.columns:
            # Markdown table format
            lines.append("| " + " | ".join(result.columns) + " |")
            lines.append("| " + " | ".join(["---"] * len(result.columns)) + " |")
            for row in result.rows:
                cells = [str(c) if c is not None else "" for c in row]
                lines.append("| " + " | ".join(cells) + " |")

        return "\n".join(lines)

    @staticmethod
    def _format_error(query_text: str, sql: str, error: str) -> str:
        """Format error information for LLM context."""
        return (
            f"[结构化查询] 执行失败\n"
            f"查询意图: {query_text}\n"
            f"尝试的 SQL: {sql}\n"
            f"错误: {error}\n"
            f"请基于已有知识库内容回答，并说明结构化数据暂不可用"
        )
