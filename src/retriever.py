"""Cosine similarity semantic search engine using FAISS and SQLite."""

from __future__ import annotations

import re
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


def is_bibliography_chunk(text: str) -> bool:
    """Detect if chunk consists predominantly of reference/citation entries."""
    clean = text.strip()
    bib_indicators = [
        r"in\s+Proc\.",
        r"IEEE\s+Trans",
        r"ACM\s+Trans",
        r"arXiv:\d+",
        r"doi:\s*10\.",
        r"\[\d+\]\s+[A-Z]\.",
        r"Vol\.\s*\d+",
        r"pp\.\s*\d+--\d+",
    ]
    matches = sum(1 for p in bib_indicators if re.search(p, clean, re.IGNORECASE))
    return matches >= 2


def clean_query_text(query: str) -> str:
    """Clean typos and rogue punctuation characters from queries."""
    # Replace internal punctuation typos like 'artic;le' -> 'article'
    cleaned = re.sub(r"([a-zA-Z]);([a-zA-Z])", r"\1\2", query)
    cleaned = re.sub(r"[,;:\"]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class SemanticRetriever:
    """Executes dense cosine similarity search over FAISS index with deduplication and content filtering."""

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
        filter_doc_id: Optional[int] = None,
    ) -> List[SearchResult]:
        """Perform exact cosine similarity search with quality filtering and deduplication."""
        raw_query = query.strip()
        if not raw_query:
            return []

        clean_q = clean_query_text(raw_query)
        if not clean_q:
            clean_q = raw_query

        k = top_k or config.top_k
        if self.indexer.total_vectors == 0:
            return []

        # Detect summarization or overview intent
        is_summary_query = bool(
            re.search(
                r"\b(summarize|summary|overview|what is|explain|paper|article|document)\b",
                clean_q,
                re.IGNORECASE,
            )
        )

        search_query = clean_q
        if is_summary_query and len(clean_q.split()) <= 4:
            # Query expansion for broad summary requests to match introductory & abstract sections
            search_query = f"{clean_q} abstract overview introduction core methodology and key findings"

        # Search a wider pool of candidates to allow intelligent filtering and deduplication
        candidate_k = min(max(k * 3, 10), self.indexer.total_vectors)

        # 1. Embed query with L2 normalization (Inner Product == Cosine Similarity)
        query_vec = self.embedder.embed_query(search_query, normalize=True)

        # 2. FAISS search
        scores, indices = self.indexer.index.search(query_vec, candidate_k)

        raw_indices = indices[0].tolist()
        raw_scores = scores[0].tolist()

        valid_pairs = [
            (idx, float(score))
            for idx, score in zip(raw_indices, raw_scores)
            if idx != -1
        ]
        if not valid_pairs:
            return []

        faiss_ids = [idx for idx, _ in valid_pairs]
        score_map = {idx: score for idx, score in valid_pairs}

        # 3. Hydrate chunk metadata from SQLite
        chunk_rows = self.db.get_chunks_by_faiss_ids(faiss_ids)

        threshold = score_threshold if score_threshold is not None else -1.0
        results: List[SearchResult] = []
        seen_texts = set()

        for row in chunk_rows:
            fid = row["faiss_id"]
            sim_score = score_map.get(fid, 0.0)

            if sim_score < threshold:
                continue

            if filter_doc_id is not None and row["doc_id"] != filter_doc_id:
                continue

            # Deduplicate near-identical text
            norm_text = re.sub(r"\s+", " ", row["text"]).strip().lower()[:150]
            if norm_text in seen_texts:
                continue
            seen_texts.add(norm_text)

            # Deprioritize pure bibliography snippets for summary queries
            if is_summary_query and is_bibliography_chunk(row["text"]):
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

            if len(results) >= k:
                break

        # Fallback: if bibliography filtering was overly strict, restore candidates
        if len(results) < max(1, k // 2):
            for row in chunk_rows:
                fid = row["faiss_id"]
                sim_score = score_map.get(fid, 0.0)
                if not any(r.faiss_id == fid for r in results) and sim_score >= threshold:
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
                if len(results) >= k:
                    break

        results.sort(key=lambda x: x.score, reverse=True)
        return results[:k]


retriever = SemanticRetriever()
