"""Unit tests for RAG pipeline and PromptBuilder."""

from src.rag import PromptBuilder, OfflineProvider, INSUFFICIENT_CONTEXT_MESSAGE
from src.retriever import SearchResult


def test_prompt_builder():
    mock_sources = [
        SearchResult(
            chunk_id=1,
            doc_id=10,
            text="Raft achieves consensus via leader election and log replication.",
            score=0.88,
            doc_title="Raft Consensus",
            doc_source="raft.txt",
            position=0,
            faiss_id=0,
        ),
        SearchResult(
            chunk_id=2,
            doc_id=11,
            text="Paxos is another consensus protocol.",
            score=0.72,
            doc_title="Paxos Consensus",
            doc_source="paxos.txt",
            position=0,
            faiss_id=1,
        ),
    ]

    system_prompt, user_prompt = PromptBuilder.build_prompt("How does Raft work?", mock_sources)

    assert "strictly" in system_prompt.lower()
    assert "[1] Document: Raft Consensus (File: raft.txt)" in user_prompt
    assert "[2] Document: Paxos Consensus (File: paxos.txt)" in user_prompt
    assert "How does Raft work?" in user_prompt


def test_offline_provider_insufficient_context():
    provider = OfflineProvider(relevance_threshold=0.5)
    # Low score source below threshold
    low_sources = [
        SearchResult(
            chunk_id=1,
            doc_id=1,
            text="Irrelevant text about gardening.",
            score=0.2,
            doc_title="Gardening",
            doc_source="garden.txt",
            position=0,
            faiss_id=0,
        )
    ]
    answer = provider.generate_from_sources("What is Shor's algorithm?", low_sources)
    assert answer == INSUFFICIENT_CONTEXT_MESSAGE


def test_offline_provider_synthesizes_citations():
    provider = OfflineProvider(relevance_threshold=0.3)
    sources = [
        SearchResult(
            chunk_id=1,
            doc_id=1,
            text="Shor's algorithm factors integers in polynomial time using Quantum Fourier Transform.",
            score=0.85,
            doc_title="Shor Algorithm",
            doc_source="shor.txt",
            position=0,
            faiss_id=0,
        )
    ]
    answer = provider.generate_from_sources("How does Shor's algorithm factor numbers?", sources)
    assert "[1]" in answer
    assert "Shor's algorithm" in answer
