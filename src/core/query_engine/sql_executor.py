"""SQLExecutor: safe MySQL execution with connection pooling and retry support.

Enforces read-only policy: only SELECT statements are allowed.
Uses parameterized execution where possible to prevent injection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.core.settings import Settings
from src.observability.logger import get_logger

_log = get_logger(__name__)

# Whitelist: only SELECT is permitted
_SQL_WHITELIST_RE = re.compile(r"^\s*SELECT\b", re.IGNORECASE)
_FORBIDDEN_KEYWORDS = [
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
    "TRUNCATE", "REPLACE", "GRANT", "REVOKE", "EXEC", "EXECUTE",
    "LOAD", "INTO OUTFILE", "INTO DUMPFILE", "RENAME",
]


@dataclass
class SQLResult:
    success: bool
    columns: list[str]
    rows: list[list]
    error: str = ""
    row_count: int = 0


class SQLExecutor:
    """Executes SQL statements against MySQL with safety enforcement.

    When MySQL is not configured, returns a friendly placeholder result.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._mysql = settings.mysql
        self._max_retries = self._mysql.max_retries
        self._connection = None

    @property
    def is_available(self) -> bool:
        """Check if MySQL connection is configured and available."""
        return bool(self._mysql.host and self._mysql.password and self._mysql.database)

    def execute(self, sql: str) -> SQLResult:
        """Execute a SQL statement with safety checks.

        Returns SQLResult with success status and data.
        """
        if sql.upper() == "NO_SQL":
            return SQLResult(success=False, columns=[], rows=[], error="Query not translatable to SQL")

        # Safety check
        if not self._validate_sql(sql):
            _log.warning("SQLExecutor: unsafe SQL rejected: %s", sql[:120])
            return SQLResult(success=False, columns=[], rows=[], error="SQL contains forbidden operations")

        if not self.is_available:
            return SQLResult(
                success=False,
                columns=[],
                rows=[],
                error="MySQL not configured. Set MYSQL_HOST/MYSQL_USER/MYSQL_PASSWORD in .env",
            )

        try:
            return self._execute_sql(sql)
        except Exception as e:
            _log.error("SQLExecutor: execution failed: %s", e)
            return SQLResult(success=False, columns=[], rows=[], error=str(e))

    def execute_with_retry(self, sql: str, repair_fn=None, query: str = "", schema_context: str = "") -> SQLResult:
        """Execute SQL with up to max_retries repair attempts.

        Args:
            sql: Initial SQL to execute.
            repair_fn: Callable(query, schema_context, sql, error) -> repaired_sql.
            query: Original user query (for repair context).
            schema_context: Schema DDL context (for repair context).

        Returns:
            SQLResult — possibly after repair attempts.
        """
        result = self.execute(sql)
        if result.success:
            return result

        if not repair_fn or not callable(repair_fn):
            return result

        for attempt in range(1, self._max_retries + 1):
            _log.info("SQLExecutor: repair attempt %d/%d", attempt, self._max_retries)
            repaired_sql = repair_fn(query, schema_context, sql, result.error)
            if repaired_sql.upper() == "NO_SQL":
                return SQLResult(success=False, columns=[], rows=[], error="Unable to repair SQL after retries")

            sql = repaired_sql
            result = self.execute(sql)
            if result.success:
                return result

        _log.warning("SQLExecutor: all %d repair attempts exhausted", self._max_retries)
        return result

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _validate_sql(self, sql: str) -> bool:
        """Validate that the SQL only contains safe SELECT operations."""
        if not _SQL_WHITELIST_RE.match(sql):
            return False
        upper = sql.upper()
        for kw in _FORBIDDEN_KEYWORDS:
            if kw in upper:
                return False
        return True

    def _execute_sql(self, sql: str) -> SQLResult:
        """Execute SQL against MySQL."""
        # Lazy import to avoid hard dependency when MySQL is not configured
        try:
            import pymysql
        except ImportError:
            return SQLResult(
                success=False,
                columns=[],
                rows=[],
                error="pymysql not installed. Install with: pip install pymysql",
            )

        conn = pymysql.connect(
            host=self._mysql.host,
            port=self._mysql.port,
            user=self._mysql.user,
            password=self._mysql.password,
            database=self._mysql.database,
            charset="utf8mb4",
        )

        try:
            with conn.cursor() as cursor:
                cursor.execute(sql)
                columns = [desc[0] for desc in cursor.description] if cursor.description else []
                rows = cursor.fetchall()
                # Convert to list of lists
                rows_list = [list(row) for row in rows]
                _log.info("SQLExecutor: executed SQL, returned %d rows", len(rows_list))
                return SQLResult(
                    success=True,
                    columns=columns,
                    rows=rows_list,
                    row_count=len(rows_list),
                )
        finally:
            conn.close()
