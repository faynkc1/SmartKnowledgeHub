"""Smart Knowledge Hub - Main entry point."""
import sys
from src.core.settings import load_settings


def main() -> int:
    """Application entry point. Loads settings and performs startup validation."""
    try:
        settings = load_settings()
        print(f"[OK] Settings loaded. LLM provider: {settings.llm_provider}")
        print(f"[OK] Embedding provider: {settings.embedding_provider}")
        print(f"[OK] Vector store backend: {settings.vector_store_provider}")
        return 0
    except Exception as e:
        print(f"[FATAL] Failed to load settings: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
