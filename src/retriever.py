"""Cosine similarity semantic search engine using FAISS and SQLite."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

from src.config import config
from src.indexer import VectorIndexer, indexer as default_indexer
from src.db import Database, db as default_db
from src.embeddings import EmbeddingEngine, embedding_engine as default_embedder


@dataclass
class SearchResult:
    """Represents a ranked document chunk match with relevance score."""

    chunk_id: int
    doc_id: int
    text: str
    score: float
    doc_title: str
    doc_source: str
    position: int
    faiss_id: int

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "score": round(self.score, 4),
            "doc_title": self.doc_title,
            "doc_source": self.doc_source,
            "position": self.position,
            "faiss_id": self.faiss_id,
        }


class SemanticRetriever:
    """Executes dense cosine similarity search over FAISS index."""

    def __init__(
        self,
        indexer_instance: Optional[VectorIndexer] = None,
        database: Optional[Database] = None,
        embedder: Optional[EmbeddingEngine] = None,
    ) -> None:
        self.indexer = indexer_instance or default_indexer
        self.db = database or default_db
        self.embedder = embedder or default_embedder

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[SearchResult]:
        """Perform exact cosine similarity search for the query string."""
        clean_query = query.strip()
        if not clean_query:
            return []

        k = top_k or config.top_k
        if self.indexer.total_vectors == 0:
            return []

        # Bound k by total available vectors
        actual_k = min(k, self.indexer.total_vectors)

        # 1. Embed query with L2 normalization (Inner Product == Cosine Similarity)
        query_vec = self.embedder.embed_query(clean_query, normalize=True)

        # 2. FAISS search
        start_t = time.perf_counter()
        scores, indices = self.indexer.index.search(query_vec, actual_k)
        _search_duration = (time.perf_counter() - start_t) * 1000.0

        raw_indices = indices[0].tolist()
        raw_scores = scores[0].tolist()

        # Filter out invalid indices (-1)
        valid_pairs = [
            (idx, float(score))
            for idx, score in zip(raw_indices, raw_scores)
            if idx != -1
        ]
        if not valid_pairs:
            return []

        faiss_ids = [idx for idx, _ in valid_pairs]
        score_map = {idx: score for idx, score in valid_pairs}

        # 3. Hydrate chunk metadata from SQLite preserving score rank
        chunk_rows = self.db.get_chunks_by_faiss_ids(faiss_ids)

        threshold = score_threshold if score_threshold is not None else -1.0
        results: List[SearchResult] = []

        for row in chunk_rows:
            fid = row["faiss_id"]
            sim_score = score_map.get(fid, 0.0)

            if sim_score < threshold:
                continue

            results.append(
                SearchResult(
                    chunk_id=row["id"],
                    doc_id=row["doc_id"],
                    text=row["text"],
                    score=float(sim_score),
                    doc_title=row["doc_title"],
                    doc_source=row["doc_source"],
                    position=row["position"],
                    faiss_id=fid,
                )
            )

        # Guarantee descending score order
        results.sort(key=lambda x: x.score, reverse=True)
        return results


retriever = SemanticRetriever()
