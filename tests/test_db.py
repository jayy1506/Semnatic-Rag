"""Unit tests for SQLite database layer."""

import tempfile
from pathlib import Path
import pytest
from src.db import Database


@pytest.fixture
def temp_db():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test.db"
        database = Database(db_file)
        yield database


def test_insert_and_get_document(temp_db):
    doc_id = temp_db.insert_document("Test Doc", "raw/test.txt")
    assert doc_id == 1

    # Re-inserting identical source returns existing doc_id
    doc_id_again = temp_db.insert_document("Test Doc Duplicate", "raw/test.txt")
    assert doc_id_again == doc_id

    doc = temp_db.get_document(doc_id)
    assert doc is not None
    assert doc["title"] == "Test Doc"
    assert doc["source"] == "raw/test.txt"


def test_insert_and_retrieve_chunks(temp_db):
    doc_id = temp_db.insert_document("Architecture", "raw/arch.txt")
    chunks = [
        {"doc_id": doc_id, "text": "Chunk 0 text content", "position": 0, "faiss_id": 100},
        {"doc_id": doc_id, "text": "Chunk 1 text content", "position": 1, "faiss_id": 101},
    ]
    temp_db.insert_chunks(chunks)

    chunk0 = temp_db.get_chunk_by_faiss_id(100)
    assert chunk0 is not None
    assert chunk0["text"] == "Chunk 0 text content"
    assert chunk0["doc_title"] == "Architecture"

    ordered = temp_db.get_chunks_by_faiss_ids([101, 100])
    assert len(ordered) == 2
    assert ordered[0]["faiss_id"] == 101
    assert ordered[1]["faiss_id"] == 100


def test_query_logging_and_stats(temp_db):
    temp_db.insert_document("Doc 1", "s1")
    temp_db.insert_chunks([{"doc_id": 1, "text": "abc", "position": 0, "faiss_id": 0}])

    temp_db.log_query("What is Raft?", "Raft is consensus.", 45.2)
    temp_db.log_query("What is Transformer?", "Attention mechanism.", 30.8)

    history = temp_db.get_query_history(10)
    assert len(history) == 2
    assert history[0]["query"] == "What is Transformer?"

    stats = temp_db.get_stats()
    assert stats["document_count"] == 1
    assert stats["chunk_count"] == 1
    assert stats["query_count"] == 2
    assert stats["avg_latency_ms"] == 38.0
