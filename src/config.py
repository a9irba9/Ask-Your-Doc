"""Configuration management for Ask Your Doc."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Groq
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    # Storage paths
    documents_dir: Path = Path("documents")
    chroma_dir: Path = Path("data/chroma_db")
    manifest_path: Path = Path("data/manifest.json")

    # Chunking & Retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    max_distance: float = 1.5
    max_context_chars: int = 12000
    max_history_turns: int = 4
    max_tokens: int = 1024

    # API Server
    host: str = "127.0.0.1"
    port: int = 8000

    def ensure_directories(self) -> None:
        """Create required directories if they do not exist."""
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
