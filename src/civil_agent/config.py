from pathlib import Path
from typing import Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
    )

    # --- API Keys ---
    openai_api_key: str = Field(..., alias="OPENAI_API_KEY")
    tavily_api_key: str = Field(..., alias="TAVILY_API_KEY")

    # --- Model config ---
    llm_model: str = Field("gpt-4o-mini", alias="CIVIL_AGENT_LLM_MODEL")
    embedding_model: str = Field("text-embedding-3-small", alias="CIVIL_AGENT_EMBEDDING_MODEL")

    # --- Chunking ---
    chunk_size: int = Field(1000, alias="CIVIL_AGENT_CHUNK_SIZE")
    chunk_overlap: int = Field(200, alias="CIVIL_AGENT_CHUNK_OVERLAP")

    # --- Retrieval ---
    retriever_top_k: int = Field(5, alias="CIVIL_AGENT_RETRIEVER_TOP_K")

    # --- Compaction ---
    compaction_threshold_tokens: int = Field(6000, alias="CIVIL_AGENT_COMPACTION_THRESHOLD")

    # --- Tavily ---
    tavily_max_results: int = Field(5, alias="CIVIL_AGENT_TAVILY_MAX_RESULTS")
    web_cache_similarity_threshold: float = Field(0.92, alias="CIVIL_AGENT_WEB_CACHE_SIMILARITY")

    # --- Paths (optional; defaults resolved in model_post_init) ---
    data_dir: Optional[Path] = Field(None, alias="CIVIL_AGENT_DATA_DIR")
    vectorstore_dir: Optional[Path] = Field(None, alias="CIVIL_AGENT_VECTORSTORE_DIR")
    state_dir: Optional[Path] = Field(None, alias="CIVIL_AGENT_STATE_DIR")

    @field_validator("openai_api_key")
    @classmethod
    def openai_key_not_empty(cls, v: str) -> str:
        if not v or v.strip() == "sk-...":
            raise ValueError("OPENAI_API_KEY is not set or is still the placeholder value.")
        return v

    @field_validator("tavily_api_key")
    @classmethod
    def tavily_key_not_empty(cls, v: str) -> str:
        if not v or v.strip() == "tvly-...":
            raise ValueError("TAVILY_API_KEY is not set or is still the placeholder value.")
        return v

    def model_post_init(self, __context) -> None:
        base = Path(__file__).resolve().parents[2]
        if self.data_dir is None:
            object.__setattr__(self, "data_dir", base / "data")
        if self.vectorstore_dir is None:
            object.__setattr__(self, "vectorstore_dir", base / "vectorstore")
        if self.state_dir is None:
            object.__setattr__(self, "state_dir", base / ".civil-agent")

        # Ensure runtime state dir exists
        self.state_dir.mkdir(parents=True, exist_ok=True)

    # --- Derived paths (properties) ---
    @property
    def general_data_dir(self) -> Path:
        return self.data_dir / "general"

    @property
    def projects_data_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def general_vectorstore_dir(self) -> Path:
        return self.vectorstore_dir / "general"

    @property
    def projects_vectorstore_dir(self) -> Path:
        return self.vectorstore_dir / "projects"

    @property
    def web_cache_vectorstore_dir(self) -> Path:
        return self.vectorstore_dir / "web_cache"


# --- Singleton ---
# Raises a clear ValidationError at import time if required keys are missing.
settings = Settings()

# Convenience aliases used throughout the codebase
OPENAI_API_KEY = settings.openai_api_key
TAVILY_API_KEY = settings.tavily_api_key
LLM_MODEL = settings.llm_model
EMBEDDING_MODEL = settings.embedding_model
CHUNK_SIZE = settings.chunk_size
CHUNK_OVERLAP = settings.chunk_overlap
RETRIEVER_TOP_K = settings.retriever_top_k
COMPACTION_THRESHOLD_TOKENS = settings.compaction_threshold_tokens
TAVILY_MAX_RESULTS = settings.tavily_max_results
WEB_CACHE_SIMILARITY_THRESHOLD = settings.web_cache_similarity_threshold

DATA_DIR = settings.data_dir
VECTORSTORE_DIR = settings.vectorstore_dir
STATE_DIR = settings.state_dir
GENERAL_DATA_DIR = settings.general_data_dir
PROJECTS_DATA_DIR = settings.projects_data_dir
GENERAL_VECTORSTORE_DIR = settings.general_vectorstore_dir
PROJECTS_VECTORSTORE_DIR = settings.projects_vectorstore_dir
WEB_CACHE_VECTORSTORE_DIR = settings.web_cache_vectorstore_dir
