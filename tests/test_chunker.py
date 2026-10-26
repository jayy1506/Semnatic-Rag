"""Unit tests for boundary-aware text chunker."""

import pytest
from src.chunker import TextChunker


def test_chunk_small_text():
    chunker = TextChunker(chunk_size=500, chunk_overlap=100)
    text = "Short text."
    chunks = chunker.chunk_text(text, doc_id=1)
    assert len(chunks) == 1
    assert chunks[0].text == "Short text."
    assert chunks[0].doc_id == 1
    assert chunks[0].position == 0


def test_chunk_splitting_with_overlap():
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    sentence = "The quick brown fox jumps over the lazy dog. " * 8
    chunks = chunker.chunk_text(sentence, doc_id=42)

    assert len(chunks) > 1
    for i, c in enumerate(chunks):
        assert c.position == i
        assert len(c.text) <= 120  # Allows slight boundary expansion or strictly bounded
        assert c.doc_id == 42


def test_chunker_validation():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=-10, chunk_overlap=0)
