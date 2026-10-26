"""Unit tests for SemanticRetriever ranking and metadata hydration."""

import tempfile
from pathlib import Path
from src.indexer import VectorIndexer
from src.db import Database
from src.retriever import SemanticRetriever
from src.parser import ParsedDocument


def test_retriever_ranking_and_metadata():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db = Database(tmp_path / "test.db")
        indexer = VectorIndexer(
            index_path=tmp_path / "faiss.index",
            meta_path=tmp_path / "metadata.json",
            database=db,
        )

        doc1 = ParsedDocument(
            title="CRISPR Cas9 Biology",
            text="CRISPR-Cas9 acts as an RNA-guided endonuclease derived from bacterial immune systems.",
            source="crispr.txt",
        )
        doc2 = ParsedDocument(
            title="Quantum Superconducting Qubits",
            text="Superconducting qubits utilize Josephson junctions operating at millikelvin temperatures.",
            source="qubits.txt",
        )

        indexer.add_parsed_document(doc1, chunk_size=300, chunk_overlap=50)
        indexer.add_parsed_document(doc2, chunk_size=300, chunk_overlap=50)

        retriever = SemanticRetriever(indexer_instance=indexer, database=db)

        # Query relevant to CRISPR
        results = retriever.retrieve("RNA-guided bacterial gene editing", top_k=2)
        assert len(results) >= 1
        top_match = results[0]
        assert "CRISPR" in top_match.doc_title
        assert top_match.score > 0.4
        assert top_match.doc_source == "crispr.txt"

        # Query relevant to Qubits
        q_results = retriever.retrieve("Josephson junctions in superconductors", top_k=2)
        assert len(q_results) >= 1
        assert "Quantum" in q_results[0].doc_title


def test_retriever_empty_or_zero_results():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db = Database(tmp_path / "test.db")
        indexer = VectorIndexer(
            index_path=tmp_path / "faiss.index",
            meta_path=tmp_path / "metadata.json",
            database=db,
        )
        retriever = SemanticRetriever(indexer_instance=indexer, database=db)

        assert retriever.retrieve("") == []
        assert retriever.retrieve("Any query with empty index") == []
