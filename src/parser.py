"""Document parser for TXT, MD, and PDF files."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, Optional
import pypdf


@dataclass
class ParsedDocument:
    """Representation of an extracted and cleaned document."""

    title: str
    text: str
    source: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def clean_text(raw_text: str) -> str:
    """Normalize whitespace and strip unprintable characters."""
    if not raw_text:
        return ""
    # Replace non-breaking spaces and carriage returns
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    # Remove control characters except standard whitespace
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse redundant horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def extract_title_from_text(text: str, default_title: str) -> str:
    """Attempt to detect title from structured header or first heading."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not lines:
        return default_title

    # Check for explicit TITLE: prefix
    for line in lines[:5]:
        if line.lower().startswith("title:"):
            title_candidate = line.split(":", 1)[1].strip()
            if title_candidate:
                return title_candidate

    # Check for markdown # Header
    for line in lines[:5]:
        if line.startswith("# "):
            title_candidate = line.lstrip("#").strip()
            if title_candidate:
                return title_candidate

    # Otherwise if first line is reasonably short, use as title
    first_line = lines[0]
    if len(first_line) <= 80 and not first_line.endswith((".", ":", ";")):
        return first_line

    return default_title


class DocumentParser:
    """Extracts text from PDF, TXT, and Markdown files."""

    @staticmethod
    def parse_txt(file_path: Path) -> ParsedDocument:
        """Parse plain text document."""
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        cleaned = clean_text(raw)
        title = extract_title_from_text(cleaned, file_path.stem.replace("_", " ").title())
        return ParsedDocument(
            title=title,
            text=cleaned,
            source=file_path.name,
            metadata={"format": "txt", "bytes": file_path.stat().st_size},
        )

    @staticmethod
    def parse_md(file_path: Path) -> ParsedDocument:
        """Parse Markdown document."""
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        cleaned = clean_text(raw)
        title = extract_title_from_text(cleaned, file_path.stem.replace("_", " ").title())
        return ParsedDocument(
            title=title,
            text=cleaned,
            source=file_path.name,
            metadata={"format": "md", "bytes": file_path.stat().st_size},
        )

    @staticmethod
    def parse_pdf(file_path: Path) -> ParsedDocument:
        """Parse PDF document using pypdf."""
        reader = pypdf.PdfReader(str(file_path))
        pages_text: list[str] = []
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                pages_text.append(extracted)

        full_raw = "\n\n".join(pages_text)
        cleaned = clean_text(full_raw)

        # Attempt to get title from PDF metadata
        pdf_title: Optional[str] = None
        if reader.metadata and reader.metadata.title:
            pdf_title = reader.metadata.title.strip()

        title = pdf_title or extract_title_from_text(
            cleaned, file_path.stem.replace("_", " ").title()
        )
        return ParsedDocument(
            title=title,
            text=cleaned,
            source=file_path.name,
            metadata={
                "format": "pdf",
                "page_count": len(reader.pages),
                "bytes": file_path.stat().st_size,
            },
        )

    @classmethod
    def parse_file(cls, file_path: Path) -> ParsedDocument:
        """Dispatcher based on file extension."""
        suffix = file_path.suffix.lower()
        if suffix in [".txt", ".text"]:
            return cls.parse_txt(file_path)
        elif suffix in [".md", ".markdown"]:
            return cls.parse_md(file_path)
        elif suffix == ".pdf":
            return cls.parse_pdf(file_path)
        else:
            raise ValueError(f"Unsupported file format '{suffix}' for file: {file_path}")
