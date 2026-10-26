"""Document chunking with boundary-aware sliding windows."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass
class DocumentChunk:
    """A text chunk extracted from a document."""

    text: str
    position: int
    char_start: int
    char_end: int
    doc_id: int = 0
    faiss_id: int = 0


class TextChunker:
    """Splits text into chunks of given character length with overlap."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str, doc_id: int = 0) -> List[DocumentChunk]:
        """Split text into overlapping chunks, preferring sentence/word boundaries."""
        cleaned = text.strip()
        if not cleaned:
            return []

        if len(cleaned) <= self.chunk_size:
            return [
                DocumentChunk(
                    text=cleaned,
                    position=0,
                    char_start=0,
                    char_end=len(cleaned),
                    doc_id=doc_id,
                )
            ]

        chunks: List[DocumentChunk] = []
        step = self.chunk_size - self.chunk_overlap
        text_len = len(cleaned)
        start = 0
        position = 0

        while start < text_len:
            end = min(start + self.chunk_size, text_len)

            # If not at the end of text, attempt to find a clean sentence or word boundary
            if end < text_len:
                # Look for sentence boundary (. ! ? \n) in the last 25% of the window
                boundary_search_zone = cleaned[start + int(self.chunk_size * 0.75) : end]
                sentence_match = list(
                    re.finditer(r"([.!?\n])\s+", boundary_search_zone)
                )
                if sentence_match:
                    offset = sentence_match[-1].end()
                    end = start + int(self.chunk_size * 0.75) + offset
                else:
                    # Fallback to word boundary (space)
                    space_idx = cleaned.rfind(" ", start + int(self.chunk_size * 0.75), end)
                    if space_idx != -1:
                        end = space_idx

            chunk_content = cleaned[start:end].strip()
            if chunk_content:
                chunks.append(
                    DocumentChunk(
                        text=chunk_content,
                        position=position,
                        char_start=start,
                        char_end=end,
                        doc_id=doc_id,
                    )
                )
                position += 1

            # Advance window
            if end >= text_len:
                break
            # Advance by step, but ensure progress
            next_start = max(end - self.chunk_overlap, start + 1)
            start = next_start

        return chunks
