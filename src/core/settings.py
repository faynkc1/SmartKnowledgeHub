"""Configuration loading and validation for Smart Knowledge Hub.

Supports ${ENV_VAR} substitution in YAML values.
"""

import dataclasses
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


_ENV_FILE_LOADED = False


def _load_dotenv() -> None:
    """Load .env file into os.environ if present."""
    global _ENV_FILE_LOADED
    if _ENV_FILE_LOADED:
        return
    _ENV_FILE_LOADED = True

    # Search for .env in project root
    project_root = Path(__file__).resolve().parent.parent.parent
    env_path = project_root / ".env"
    if not env_path.exists():
        return
    with open(env_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val

# ---------------------------------------------------------------------------
# Dataclass structures
# ---------------------------------------------------------------------------


@dataclass
class LLMSettings:
    provider: str = "openai"
    model: str = "gpt-4o"
    api_key: str = ""
    base_url: str = ""
    temperature: float = 0.1
    max_tokens: int = 2048
    azure_endpoint: str = ""
    azure_api_version: str = "2024-08-01-preview"


@dataclass
class EmbeddingSettings:
    provider: str = "sentence-transformers"
    model: str = "all-MiniLM-L6-v2"
    api_key: str = ""
    base_url: str = ""
    azure_endpoint: str = ""
    azure_api_version: str = "2024-08-01-preview"
    ollama_base_url: str = "http://localhost:11434"


@dataclass
class VectorStoreSettings:
    provider: str = "chroma"
    persist_directory: str = "data/chroma"
    collection_name: str = "hospital_knowledge"


@dataclass
class SplitterSettings:
    provider: str = "recursive"
    chunk_size: int = 800
    chunk_overlap: int = 150
    separators: list = field(default_factory=lambda: ["\n\n", "\n", "。", ".", " ", ""])


@dataclass
class RetrievalSettings:
    dense_top_k: int = 20
    sparse_top_k: int = 20
    final_top_k: int = 10
    rrf_k: int = 60
    enable_rerank: bool = False


@dataclass
class RerankerSettings:
    provider: str = "none"
    model: str = ""
    top_m: int = 20
    final_k: int = 10


@dataclass
class EvaluationSettings:
    backends: list = field(default_factory=lambda: ["custom"])


@dataclass
class ChunkRefinerSettings:
    use_llm: bool = False


@dataclass
class ImageCaptionerSettings:
    enabled: bool = False


@dataclass
class IngestionSettings:
    batch_size: int = 32
    chunk_refiner: ChunkRefinerSettings = field(default_factory=ChunkRefinerSettings)
    image_captioner: ImageCaptionerSettings = field(default_factory=ImageCaptionerSettings)


@dataclass
@dataclass
class ConversationSettings:
    session_timeout_minutes: int = 2
    max_history_turns: int = 10
    enable_query_rewriting: bool = True


@dataclass
class ObservabilitySettings:
    log_dir: str = "logs"
    enable_tracing: bool = True
    dashboard_port: int = 8501


@dataclass
class SchemaKBSettings:
    collection_name: str = "schema_knowledge"
    top_k: int = 5


@dataclass
class MySQLSettings:
    host: str = "localhost"
    port: int = 3306
    user: str = "root"
    password: str = ""
    database: str = "hospital_radiology"
    max_retries: int = 3


@dataclass
class PlannerSettings:
    pass  # QueryPlanner always uses LLM; future config options go here


@dataclass
class Settings:
    llm: LLMSettings = field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    vector_store: VectorStoreSettings = field(default_factory=VectorStoreSettings)
    splitter: SplitterSettings = field(default_factory=SplitterSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    reranker: RerankerSettings = field(default_factory=RerankerSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)
    ingestion: IngestionSettings = field(default_factory=IngestionSettings)
    conversation: ConversationSettings = field(default_factory=ConversationSettings)
    observability: ObservabilitySettings = field(default_factory=ObservabilitySettings)
    schema_kb: SchemaKBSettings = field(default_factory=SchemaKBSettings)
    mysql: MySQLSettings = field(default_factory=MySQLSettings)
    planner: PlannerSettings = field(default_factory=PlannerSettings)

    # Convenience aliases for factory routing
    @property
    def llm_provider(self) -> str:
        return self.llm.provider

    @property
    def embedding_provider(self) -> str:
        return self.embedding.provider

    @property
    def vector_store_provider(self) -> str:
        return self.vector_store.provider

    @property
    def splitter_provider(self) -> str:
        return self.splitter.provider

    @property
    def reranker_provider(self) -> str:
        return self.reranker.provider


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ENV_VAR_RE = re.compile(r"\$\{(\w+)\}")


def _resolve_env_vars(value: str) -> str:
    """Replace ${VAR} patterns with environment variable values.

    If the environment variable is not set, the placeholder is left as-is
    (e.g. for optional fields like api_key when using Ollama).
    """

    def _replacer(match: re.Match) -> str:
        var_name = match.group(1)
        resolved = os.environ.get(var_name, "")
        if not resolved:
            return match.group(0)  # keep the ${VAR} placeholder
        return resolved

    return _ENV_VAR_RE.sub(_replacer, value)


def _build_section(raw: dict, section_key: str, dataclass_cls, required_fields: list[str] | None = None):
    """Build a dataclass instance from a raw YAML section, with required-field validation."""
    section_data = raw.get(section_key, {})
    if section_data is None:
        section_data = {}

    # Resolve env vars in all string values, handling nested dataclasses
    resolved = {}
    type_hints = {f.name: f.type for f in dataclasses.fields(dataclass_cls)}
    for k, v in section_data.items():
        if k not in type_hints:
            resolved[k] = v
            continue
        target_type = type_hints[k]
        if isinstance(v, str):
            resolved[k] = _resolve_env_vars(v)
        elif isinstance(v, dict) and dataclasses.is_dataclass(target_type):
            # Recursively build nested dataclass
            resolved[k] = _build_section({k: v}, k, target_type)
        elif isinstance(v, dict):
            resolved[k] = {sk: _resolve_env_vars(sv) if isinstance(sv, str) else sv for sk, sv in v.items()}
        else:
            resolved[k] = v

    # Check required fields
    if required_fields:
        for rf in required_fields:
            if rf not in resolved or not resolved[rf]:
                raise ValueError(
                    f"Missing required configuration field: '{section_key}.{rf}'. "
                    f"Please set it in config/settings.yaml or via environment variable."
                )

    return dataclass_cls(**resolved)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_settings(config_path: str | None = None) -> Settings:
    """Load and validate settings from config/settings.yaml.

    Args:
        config_path: Optional explicit path to the YAML file.
                     Defaults to <project_root>/config/settings.yaml.

    Returns:
        A validated Settings instance.

    Raises:
        FileNotFoundError: If the config file doesn't exist.
        ValueError: If required fields are missing.
    """
    _load_dotenv()

    if config_path is None:
        project_root = Path(__file__).resolve().parent.parent.parent
        config_path = str(project_root / "config" / "settings.yaml")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    return Settings(
        llm=_build_section(raw, "llm", LLMSettings, required_fields=["provider", "model"]),
        embedding=_build_section(raw, "embedding", EmbeddingSettings, required_fields=["provider", "model"]),
        vector_store=_build_section(raw, "vector_store", VectorStoreSettings, required_fields=["provider"]),
        splitter=_build_section(raw, "splitter", SplitterSettings),
        retrieval=_build_section(raw, "retrieval", RetrievalSettings),
        reranker=_build_section(raw, "reranker", RerankerSettings),
        evaluation=_build_section(raw, "evaluation", EvaluationSettings),
        ingestion=_build_section(
            raw,
            "ingestion",
            IngestionSettings,
        ),
        conversation=_build_section(raw, "conversation", ConversationSettings),
        observability=_build_section(raw, "observability", ObservabilitySettings),
        schema_kb=_build_section(raw, "schema_kb", SchemaKBSettings),
        mysql=_build_section(raw, "mysql", MySQLSettings),
        planner=_build_section(raw, "planner", PlannerSettings),
    )
