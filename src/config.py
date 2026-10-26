"""Configuration module for Semantic Search & RAG System."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# Automatically load .env if present
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Application runtime configuration settings."""

    # Provider & LLM settings
    llm_provider: str = os.getenv("LLM_PROVIDER", "offline").lower()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")

    # Embeddings
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "384"))
    embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

    # Chunking
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))

    # Retrieval
    top_k: int = int(os.getenv("TOP_K", "5"))
    score_threshold: float = float(os.getenv("SCORE_THRESHOLD", "0.25"))

    # File and directory paths
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data")
    raw_docs_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "raw")
    eval_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "eval")
    index_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "index")
    db_path: Path = field(default_factory=lambda: BASE_DIR / "data" / "app.db")
    faiss_index_path: Path = field(
        default_factory=lambda: BASE_DIR / "data" / "index" / "faiss.index"
    )
    faiss_meta_path: Path = field(
        default_factory=lambda: BASE_DIR / "data" / "index" / "metadata.json"
    )

    def ensure_directories(self) -> None:
        """Create necessary directories if they do not exist."""
        for path in [self.data_dir, self.raw_docs_dir, self.eval_dir, self.index_dir]:
            path.mkdir(parents=True, exist_ok=True)


config = Settings()
config.ensure_directories()
