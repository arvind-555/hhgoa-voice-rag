"""Central configuration, loaded from environment variables (.env)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Sarvam STT
    sarvam_api_key: str = ""
    sarvam_stt_url: str = "https://api.sarvam.ai/speech-to-text"
    sarvam_model: str = "saaras:v3"
    sarvam_language_code: str = "unknown"  # auto-detect
    sarvam_timeout_seconds: float = 25.0
    sarvam_max_retries: int = 3

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_timeout_seconds: float = 60.0
    ollama_max_retries: int = 3
    ollama_num_predict: int = 400

    # Embeddings / retrieval
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    index_dir: str = str(DATA_DIR / "index")
    retrieval_top_k: int = 5
    default_chunking_strategy: str = "semantic"

    # Guardrails
    off_topic_similarity_threshold: float = 0.30
    groundedness_overlap_threshold: float = 0.20

    # CORS
    allowed_origins: str = "http://localhost:3000"

    @property
    def allowed_origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
