"""Unit tests for document parser."""

import tempfile
from pathlib import Path
from src.parser import DocumentParser, clean_text, extract_title_from_text


def test_clean_text():
    dirty = "Line 1\r\nLine 2\xa0with non-breaking   space\n\n\n\nLine 3\x00"
    cleaned = clean_text(dirty)
    assert "\r" not in cleaned
    assert "\x00" not in cleaned
    assert "\xa0" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "Line 1\nLine 2 with non-breaking space\n\nLine 3" == cleaned


def test_extract_title():
    txt_with_header = "TITLE: Deep Learning Overview\nContent here..."
    assert extract_title_from_text(txt_with_header, "Default") == "Deep Learning Overview"

    md_with_h1 = "# Transformer Architecture\nAttention is all you need."
    assert extract_title_from_text(md_with_h1, "Default") == "Transformer Architecture"


def test_parse_txt_file():
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("TITLE: Quantum Computing\n\nSuperposition and entanglement.")
        tmp_path = Path(f.name)

    try:
        parsed = DocumentParser.parse_file(tmp_path)
        assert parsed.title == "Quantum Computing"
        assert "Superposition" in parsed.text
        assert parsed.metadata["format"] == "txt"
    finally:
        tmp_path.unlink()
