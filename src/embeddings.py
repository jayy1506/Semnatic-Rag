"""Embeddings module using sentence-transformers."""

from __future__ import annotations

from typing import List, Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from src.config import config


class EmbeddingEngine:
    """Manages sentence embedding generation and L2 normalization."""

    _instance: Optional[EmbeddingEngine] = None
    _model: Optional[SentenceTransformer] = None

    def __new__(cls, model_name: Optional[str] = None) -> EmbeddingEngine:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or config.embedding_model
        if self._model is None:
            self._load_model()

    def _load_model(self) -> None:
        """Load sentence-transformer model."""
        self._model = SentenceTransformer(self.model_name)

    def embed_texts(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        normalize: bool = True,
    ) -> np.ndarray:
        """Generate dense embeddings for a list of strings."""
        if not texts:
            return np.empty((0, config.embedding_dim), dtype=np.float32)

        assert self._model is not None, "Model failed to load"
        bs = batch_size or config.embedding_batch_size
        raw_embeddings = self._model.encode(
            texts,
            batch_size=bs,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )

        embeddings = np.ascontiguousarray(raw_embeddings, dtype=np.float32)
        if normalize:
            faiss.normalize_L2(embeddings)
        return embeddings

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """Generate embedding for a single search query."""
        emb = self.embed_texts([query], batch_size=1, normalize=normalize)
        return emb


embedding_engine = EmbeddingEngine()
