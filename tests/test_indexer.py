"""Unit tests for FAISS VectorIndexer."""

import tempfile
from pathlib import Path
import pytest
from src.indexer import VectorIndexer
from src.db import Database
from src.parser import ParsedDocument


@pytest.fixture
def temp_indexer():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db = Database(tmp_path / "test.db")
        idx = VectorIndexer(
            index_path=tmp_path / "faiss.index",
            meta_path=tmp_path / "metadata.json",
            database=db,
        )
        yield idx


def test_indexer_add_and_persistence(temp_indexer):
    doc = ParsedDocument(
        title="Attention Mechanism",
        text="The attention mechanism allows models to focus on different positions dynamically.",
        source="attention.txt",
    )
    chunks_count = temp_indexer.add_parsed_document(doc, chunk_size=300, chunk_overlap=50)
    assert chunks_count > 0
    assert temp_indexer.total_vectors == chunks_count

    # Check persistence: reload
    reloaded = VectorIndexer(
        index_path=temp_indexer.index_path,
        meta_path=temp_indexer.meta_path,
        database=temp_indexer.db,
    )
    assert reloaded.total_vectors == chunks_count
