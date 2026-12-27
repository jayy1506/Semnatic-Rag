# CognitiveRAG — Semantic Search & AI Question Answering

![Python](https://img.shields.io/badge/Python-3776AB) ![FAISS](https://img.shields.io/badge/FAISS-009688) ![SQLite](https://img.shields.io/badge/SQLite-646CFF) ![Streamlit](https://img.shields.io/badge/Streamlit-3ECF8E)

**Local-first document retrieval and pluggable AI generation**

[Evaluation](EVAL_RESULTS.md) · [Source](src/) · [Tests](tests/)

---

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS%20IndexFlatIP-green.svg)](https://github.com/facebookresearch/faiss)
[![Embeddings](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-orange.svg)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Database](https://img.shields.io/badge/Relational%20Store-SQLite-lightgrey.svg)](https://www.sqlite.org/)
[![UI](https://img.shields.io/badge/Frontend-Streamlit-red.svg)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-15%2F15%20Passing-brightgreen.svg)](tests/)

An enterprise-ready, local-first Semantic Search and Retrieval-Augmented Generation (RAG) platform. Features dense cosine vector search with FAISS, relational metadata mapping in SQLite, boundary-aware document chunking, pluggable LLM integrations (Google Gemini, OpenAI, Anthropic, plus an offline extractive fallback), and a modern dark-mode Streamlit dashboard with real-time telemetry.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph INGESTION ["📥 Ingestion Pipeline"]
        RawDocs["Raw Documents (PDF, TXT, MD)"] --> Parser["Document Parser (pypdf & clean_text)"]
        Parser --> Chunker["TextChunker (Sliding Window + Overlap)"]
        Chunker --> Embedder["SentenceTransformer (all-MiniLM-L6-v2)"]
        Embedder --> Norm["L2 Normalization"]
        Norm --> FAISS_Idx[("FAISS IndexFlatIP (Cosine Similarity)")]
        Norm --> SQLite_DB[("SQLite Database (app.db)")]
    end

    subgraph RETRIEVAL ["🔍 Retrieval & Hydration Engine"]
        UserQuery["User Query"] --> QueryVec["L2-Normalized Query Embedding"]
        QueryVec --> FAISS_Search["FAISS Inner Product Search"]
        FAISS_Search --> TopK_IDs["Top-K faiss_id Ranks"]
        TopK_IDs --> Hydrate["SQLite Parameterized Hydration"]
        SQLite_DB -.-> Hydrate
        Hydrate --> RankedMatches["Ranked SearchResult (Score + Metadata)"]
    end

    subgraph GENERATION ["🤖 Pluggable RAG Generation"]
        RankedMatches --> PromptBuilder["PromptBuilder (Strict Grounding Rules)"]
        PromptBuilder --> Router{"LLM Provider Choice"}
        Router -->|gemini| GeminiAPI["Google Gemini 2.5"]
        Router -->|openai| OpenAIAPI["OpenAI GPT-4o-mini"]
        Router -->|anthropic| ClaudeAPI["Anthropic Claude 3.5"]
        Router -->|offline| OfflineSynthesizer["Offline Extractive Synthesizer"]
        GeminiAPI --> Answer["Grounded Answer + [1], [2] Citations"]
        OpenAIAPI --> Answer
        ClaudeAPI --> Answer
        OfflineSynthesizer --> Answer
        Answer --> Telemetry["Telemetry Logger (SQLite queries table)"]
    end

    subgraph UI ["💻 Streamlit User Interface"]
        UI_Upload["Sidebar Upload"] --> Parser
        UI_Search["Semantic Search Tab"] --> RETRIEVAL
        UI_Ask["Ask AI Tab"] --> GENERATION
        UI_Stats["Analytics Tab"] --> SQLite_DB
    end
```

---

## 📊 Benchmark Evaluation Results

Evaluated on a multi-domain corpus of **120 documents** across 5 distinct technical fields (AI & ML, Distributed Systems, Quantum Computing, Biotechnology, Renewable Energy) with **55 curated question-answer pairs** with verified ground truth documents.

| Chunk Size (chars) | Overlap (chars) | Total Chunks | Recall@1 | Recall@3 | Recall@5 | MRR | Avg Latency | p95 Latency |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **300** | 60 | 345 | 94.5% | 98.2% | **100.0%** | 0.9673 | 13.62 ms | 15.08 ms |
| **500** | 100 | 236 | **96.4%** | 98.2% | **100.0%** | **0.9773** | 15.96 ms | 21.32 ms |
| **800** | 150 | 120 | 96.4% | 98.2% | 98.2% | 0.9727 | **13.26 ms** | **14.68 ms** |

> **Key Takeaway**: Chunk size **500 chars** achieved the optimal balance of precision and contextual completeness: **96.4% Recall@1**, **100.0% Recall@5**, and **0.9773 MRR** with sub-20ms retrieval latencies.

Detailed report: [EVAL_RESULTS.md](EVAL_RESULTS.md).

---

## 🚀 Quickstart

### 1. Prerequisites & Environment Setup
Clone repository and install dependencies:
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment (Optional)
Copy `.env.example` to `.env` to configure API keys or leave as default for 100% free local execution:
```bash
copy .env.example .env
```
*(Default settings run completely offline with local embeddings and local synthesizer with zero API keys required).*

### 3. Generate Corpus & Ingest
```bash
# Generate 120 technical documents (PDFs & TXTs)
python scripts/build_dataset.py

# Ingest and index into FAISS and SQLite
python scripts/ingest.py --reset
```

### 4. Launch Streamlit Web Dashboard
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🖥️ User Interface Overview

```
+------------------------------------------------------------------------------------+
|  CognitiveRAG Search & Q&A                                                         |
|  Dense Cosine Semantic Retrieval + Grounded RAG with Automated Citations           |
+---------------------+--------------------------------------------------------------+
| [⚡ System Controls] | [ 🔍 Semantic Search ]  [ 💬 Ask AI ]  [ 📊 History ]       |
|                     |                                                              |
| Docs: 120           | Question: "How does Raft leader election work?"              |
| Vectors: 236        |                                                              |
| Latency: ~15ms      | [Grounded in 3 retrieved citations]  Provider: offline       |
|                     |                                                              |
| 📂 Upload PDF/TXT    | Answer: Raft achieves consensus via randomized heartbeat     |
| [Choose file...]    | elections and leader log replication to followers [1].       |
|                     | A quorum majority is required before committing entries [2]. |
| ⚙️ Hyperparameters  |                                                              |
| Top-K: [ 5 ]        | 📚 Cited Sources:                                            |
| Threshold: [ 0.25 ] |  ▼ [1] Raft Consensus Algorithm — distributed_systems_01.txt  |
|                     |  ▼ [2] CAP Theorem & Consistency — distributed_systems_02.pdf|
+---------------------+--------------------------------------------------------------+
```

---

## 🧪 Running the Test Suite

Execute the 15-test unit and integration suite:
```bash
pytest tests/ -v
```

All tests pass:
- `tests/test_chunker.py`: Boundary-aware chunking and overlap verification.
- `tests/test_parser.py`: PDF, TXT, and Markdown parsing, header and metadata extraction.
- `tests/test_db.py`: SQLite schema, transactional integrity, parameterized query security.
- `tests/test_indexer.py`: FAISS IndexFlatIP persistence and metadata synchronization.
- `tests/test_retriever.py`: Cosine similarity ranking and threshold filtering.
- `tests/test_rag.py`: Strict prompt grounding, numbered citations, and ungrounded question refusal.

---

## 📈 Running the Evaluation Suite

Re-run the automated benchmark across chunking configurations (300, 500, 800):
```bash
python scripts/evaluate.py
```
This updates [data/eval/questions.json](data/eval/questions.json) and regenerates [EVAL_RESULTS.md](EVAL_RESULTS.md).

---

## 🔒 Security & Privacy

- **Zero API keys committed**: `.env` and `.streamlit/secrets.toml` are excluded in `.gitignore`.
- **SQL Injection Immune**: All database interactions in `src/db.py` strictly use parameterized queries (`?`).
- **Local-first execution**: Embeddings (`all-MiniLM-L6-v2`) and vector search (`FAISS`) run 100% locally on your CPU with zero telemetry leaks.

---

Maintained by [Jay Thakre](https://github.com/jayy1506).
