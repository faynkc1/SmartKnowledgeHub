"""Dashboard config service — wraps Settings loading for dashboard pages."""

from src.core.settings import load_settings, Settings


class ConfigService:
    """Service for accessing settings from dashboard pages."""

    def __init__(self):
        self._settings: Settings | None = None

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = load_settings()
        return self._settings

    def get_llm_info(self) -> dict:
        s = self.settings.llm
        return {"provider": s.provider, "model": s.model, "temperature": s.temperature}

    def get_embedding_info(self) -> dict:
        s = self.settings.embedding
        return {"provider": s.provider, "model": s.model}
