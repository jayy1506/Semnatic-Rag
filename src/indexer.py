"""FAISS vector store and SQLite metadata synchronization."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import faiss

from src.config import config
from src.db import Database, db as default_db
from src.embeddings import EmbeddingEngine, embedding_engine as default_embedder
from src.parser import DocumentParser, ParsedDocument
from src.chunker import TextChunker


class VectorIndexer:
    """Synchronizes FAISS vector index with SQLite relational metadata."""

    def __init__(
        self,
        index_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
        database: Optional[Database] = None,
        embedder: Optional[EmbeddingEngine] = None,
        dimension: Optional[int] = None,
    ) -> None:
        self.index_path = index_path or config.faiss_index_path
        self.meta_path = meta_path or config.faiss_meta_path
        self.db = database or default_db
        self.embedder = embedder or default_embedder
        self.dimension = dimension or config.embedding_dim

        self.index: faiss.IndexFlatIP
        self.metadata: Dict[str, Any] = {
            "total_vectors": 0,
            "dimension": self.dimension,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        self.load_or_create()

    def load_or_create(self) -> None:
        """Load existing index from disk or create a new IndexFlatIP."""
        if self.index_path.exists() and self.meta_path.exists():
            try:
                self.index = faiss.read_index(str(self.index_path))
                with open(self.meta_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
                return
            except Exception as e:
                print(f"[!] Warning: Failed to load index from {self.index_path}: {e}. Creating new.")

        # Create fresh index
        self.index = faiss.IndexFlatIP(self.dimension)
        self.metadata = {
            "total_vectors": 0,
            "dimension": self.dimension,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def save(self) -> None:
        """Persist FAISS index and metadata to disk."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))

        self.metadata["total_vectors"] = self.index.ntotal
        self.metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

    def add_document(
        self,
        file_path: Path,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> int:
        """Parse, chunk, embed, and index a single document file."""
        parsed = DocumentParser.parse_file(file_path)
        return self.add_parsed_document(parsed, chunk_size, chunk_overlap)

    def add_parsed_document(
        self,
        doc: ParsedDocument,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> int:
        """Add a parsed document to SQLite and FAISS."""
        # 1. Insert or retrieve document in SQLite
        doc_id = self.db.insert_document(title=doc.title, source=doc.source)

        # 2. Chunk document text
        c_size = chunk_size or config.chunk_size
        c_overlap = chunk_overlap or config.chunk_overlap
        chunker = TextChunker(chunk_size=c_size, chunk_overlap=c_overlap)
        chunks = chunker.chunk_text(doc.text, doc_id=doc_id)

        if not chunks:
            return 0

        # 3. Assign faiss_ids incrementally
        start_faiss_id = self.index.ntotal
        chunk_dicts: List[Dict[str, Any]] = []
        chunk_texts: List[str] = []

        for i, chunk in enumerate(chunks):
            faiss_id = start_faiss_id + i
            chunk.faiss_id = faiss_id
            chunk_texts.append(chunk.text)
            chunk_dicts.append(
                {
                    "doc_id": doc_id,
                    "text": chunk.text,
                    "position": chunk.position,
                    "faiss_id": faiss_id,
                }
            )

        # 4. Generate normalized embeddings
        embeddings = self.embedder.embed_texts(chunk_texts, normalize=True)

        # 5. Add to FAISS index
        self.index.add(embeddings)

        # 6. Store metadata in SQLite
        self.db.insert_chunks(chunk_dicts)

        # 7. Persist to disk
        self.save()

        return len(chunks)

    def reset(self) -> None:
        """Wipe database and vector index."""
        self.db.reset_db()
        self.index = faiss.IndexFlatIP(self.dimension)
        self.metadata = {
            "total_vectors": 0,
            "dimension": self.dimension,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.save()

    @property
    def total_vectors(self) -> int:
        return self.index.ntotal


indexer = VectorIndexer()
