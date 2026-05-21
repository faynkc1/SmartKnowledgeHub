"""Dashboard data service — wraps VectorStore and ImageStorage reads."""

from src.core.settings import Settings


class DataService:
    """Service for reading data from stores (used by dashboard pages)."""

    def __init__(self, settings: Settings):
        self._settings = settings

    def get_collection_stats(self) -> dict:
        from src.libs.vector_store.base_vector_store import VectorStoreFactory
        store = VectorStoreFactory.create(self._settings)
        return store.get_collection_stats()

    def list_images(self, collection: str | None = None) -> list[dict]:
        from src.ingestion.storage.image_storage import list_images
        return list_images(collection)
