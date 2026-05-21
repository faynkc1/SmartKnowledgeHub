"""Dashboard trace service — reads and parses traces.jsonl."""

from src.observability.logger import read_traces


class TraceService:
    """Service for accessing trace data from dashboard pages."""

    @staticmethod
    def get_ingestion_traces(limit: int = 50) -> list[dict]:
        return read_traces(trace_type="ingestion", limit=limit)

    @staticmethod
    def get_query_traces(limit: int = 100) -> list[dict]:
        return read_traces(trace_type="query", limit=limit)

    @staticmethod
    def get_all_traces(limit: int = 100) -> list[dict]:
        return read_traces(limit=limit)
