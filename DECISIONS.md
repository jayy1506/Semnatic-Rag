# Architectural & Technical Decisions (DECISIONS.md)

### D01: Local Embedding Model
- **Decision**: Use `sentence-transformers/all-MiniLM-L6-v2`.
- **Rationale**: 384-dimensional embeddings, fast CPU inference, free and offline-capable, strong benchmark performance for document retrieval.

### D02: FAISS Index Strategy
- **Decision**: Use `faiss.IndexFlatIP` combined with L2-normalized vectors.
- **Rationale**: Inner product of L2-normalized vectors strictly equals cosine similarity. `IndexFlatIP` guarantees exact nearest neighbor recall without lossy clustering or quantizing artifacts on small-to-medium corpora.

### D03: Database & Vector Index Synchronization
- **Decision**: SQLite `chunks` table stores explicit `faiss_id` mapped 1:1 with FAISS vector row IDs.
- **Rationale**: Allows rapid batch hydration of retrieved vectors to chunk text, document title, source, and positional metadata.

### D04: Pluggable Multi-Provider LLM & Offline Fallback
- **Decision**: Provide clean unified provider interface supporting `google.genai` / Gemini, OpenAI, Anthropic, alongside an offline extractive synthesizer.
- **Rationale**: Enables zero-configuration local runs out-of-the-box without requiring users to supply paid API keys, while allowing seamless plug-in of production cloud LLMs via standard `.env`.

### D05: PDF and Text Parsing
- **Decision**: Use `pypdf` for extracting text from PDF documents, with standard UTF-8 text/markdown cleaners. Generate test PDFs with `reportlab` in the build dataset script.
- **Rationale**: Pure-python, portable across Windows and Linux, zero binary dependencies.

### D06: Live Google Gemini Integration
- **Decision**: Configured Google Gemini (`gemini-2.5-flash`) via `google.genai` SDK using a verified API key stored in `.env`.
- **Rationale**: Enables live frontier LLM question answering with strict numbered source citations while maintaining offline capability and zero secret leakage in source control.
