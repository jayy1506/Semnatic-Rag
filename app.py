"""Streamlit Web Application for Semantic Document Search & AI Question Answering."""

from __future__ import annotations

import os
import re
import tempfile
import time
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st

# Ensure .env is loaded dynamically
load_dotenv(override=True)

from src.config import config
from src.db import db
from src.indexer import indexer
from src.retriever import retriever
from src.rag import rag_pipeline, INSUFFICIENT_CONTEXT_MESSAGE


st.set_page_config(
    page_title="CognitiveRAG — Semantic Search & AI Q&A",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern dark-mode aesthetics
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: radial-gradient(circle at 10% 20%, rgba(15, 23, 42, 0.98), rgba(2, 6, 23, 1));
}

.header-container {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 24px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    backdrop-filter: blur(8px);
}

.title-text {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #38bdf8 0%, #818cf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}

.subtitle-text {
    color: #94a3b8;
    font-size: 1.05rem;
    margin-top: 6px;
}

.search-card {
    background: rgba(30, 41, 59, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
    padding: 18px;
    margin-bottom: 14px;
    transition: transform 0.15s ease, border-color 0.15s ease;
}

.search-card:hover {
    border-color: rgba(56, 189, 248, 0.4);
    transform: translateY(-2px);
}

.card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
}

.score-badge {
    background: linear-gradient(135deg, #0284c7 0%, #2563eb 100%);
    color: #ffffff;
    font-size: 0.8rem;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 20px;
}

.source-badge {
    background: rgba(148, 163, 184, 0.15);
    color: #cbd5e1;
    font-size: 0.75rem;
    padding: 4px 8px;
    border-radius: 6px;
    border: 1px solid rgba(255, 255, 255, 0.05);
}

.passage-text {
    color: #e2e8f0;
    font-size: 0.95rem;
    line-height: 1.6;
}

.highlight {
    background-color: rgba(253, 224, 71, 0.25);
    color: #fef08a;
    font-weight: 600;
    padding: 0 4px;
    border-radius: 3px;
}

.answer-box {
    background: rgba(15, 23, 42, 0.85);
    border-left: 4px solid #38bdf8;
    border-radius: 8px;
    padding: 24px;
    margin: 16px 0;
    color: #f8fafc;
    font-size: 1.05rem;
    line-height: 1.7;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def highlight_terms(text: str, query: str) -> str:
    """Highlight matched terms in text with HTML tags."""
    terms = [re.escape(t) for t in re.findall(r"\w{3,}", query)]
    if not terms:
        return text
    pattern = re.compile(rf"\b({'|'.join(terms)})\b", re.IGNORECASE)
    return pattern.sub(r'<span class="highlight">\1</span>', text)


# ==============================================================================
# SIDEBAR: Ingestion & Index Controls
# ==============================================================================
with st.sidebar:
    st.markdown("### ⚡ System Controls")

    # Real-time Stats
    stats = db.get_stats()
    c1, c2 = st.columns(2)
    c1.metric("Indexed Docs", stats["document_count"])
    c2.metric("Vectors", indexer.total_vectors)

    c3, c4 = st.columns(2)
    c3.metric("Queries", stats["query_count"])
    c4.metric("Avg Latency", f"{stats['avg_latency_ms']}ms")

    st.markdown("---")
    st.markdown("#### 📂 Upload Document")
    uploaded_file = st.file_uploader(
        "Upload PDF, TXT, or MD to Index",
        type=["pdf", "txt", "md"],
        help="Upload files to parse, chunk, embed, and index into FAISS and SQLite.",
    )

    if uploaded_file is not None:
        if st.button("Index Document", type="primary", use_container_width=True):
            suffix = Path(uploaded_file.name).suffix.lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_f:
                tmp_f.write(uploaded_file.getbuffer())
                tmp_path = Path(tmp_f.name)

            try:
                with st.spinner(f"Ingesting '{uploaded_file.name}'..."):
                    dest_path = config.raw_docs_dir / uploaded_file.name
                    dest_path.write_bytes(uploaded_file.getbuffer())

                    added = indexer.add_document(dest_path)
                    st.session_state["last_uploaded_doc"] = uploaded_file.name
                    st.success(f"Indexed '{uploaded_file.name}' ({added} chunks)!")
                    time.sleep(1)
                    st.rerun()
            except Exception as e:
                st.error(f"Ingestion failed: {e}")
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

    st.markdown("---")
    st.markdown("#### ⚙️ Retrieval Hyperparameters")
    top_k_val = st.slider("Top-K Passages", min_value=1, max_value=10, value=5)
    score_thresh_val = st.slider(
        "Min Similarity Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.20,
        step=0.05,
    )

    st.markdown("---")
    st.markdown("#### 🤖 LLM Generation Provider")

    active_gemini_key = os.getenv("GEMINI_API_KEY") or config.gemini_api_key
    default_engine_idx = 1 if active_gemini_key else 0

    provider_choice = st.selectbox(
        "Generation Engine",
        options=["Offline Extractive Fallback", "Google Gemini", "OpenAI", "Anthropic"],
        index=default_engine_idx,
    )

    provider_code = "offline"
    if provider_choice == "Google Gemini":
        provider_code = "gemini"
        override_key = st.text_input("Gemini API Key", type="password", value=active_gemini_key)
        if override_key:
            os.environ["GEMINI_API_KEY"] = override_key
    elif provider_choice == "OpenAI":
        provider_code = "openai"
        override_key = st.text_input("OpenAI API Key", type="password", value=config.openai_api_key)
        if override_key:
            os.environ["OPENAI_API_KEY"] = override_key
    elif provider_choice == "Anthropic":
        provider_code = "anthropic"
        override_key = st.text_input("Anthropic API Key", type="password", value=config.anthropic_api_key)
        if override_key:
            os.environ["ANTHROPIC_API_KEY"] = override_key
    else:
        provider_code = "offline"


# ==============================================================================
# MAIN PAGE HEADER
# ==============================================================================
st.markdown(
    """
    <div class="header-container">
        <h1 class="title-text">CognitiveRAG Search & Q&A</h1>
        <div class="subtitle-text">
            Dense Cosine Semantic Retrieval + Grounded RAG with Automated Citations
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_search, tab_ask, tab_history = st.tabs(
    ["🔍 Semantic Search", "💬 Ask AI (Grounded RAG)", "📊 History & Telemetry"]
)

# Fetch all available documents for target scoping
all_docs = db.get_all_documents()
doc_options = {"🌐 All Documents (Global Knowledge Base)": None}
for d in all_docs:
    doc_options[f"📄 {d['title']} ({d['source']})"] = d["id"]

# Default to last uploaded doc if present
default_doc_idx = 0
last_uploaded = st.session_state.get("last_uploaded_doc")
if last_uploaded:
    for idx, (label, did) in enumerate(doc_options.items()):
        if last_uploaded in label:
            default_doc_idx = idx
            break


# ==============================================================================
# TAB 1: SEMANTIC SEARCH
# ==============================================================================
with tab_search:
    st.markdown("#### Find relevant document passages with cosine similarity")

    s_col1, s_col2 = st.columns([3, 1])
    search_query = s_col1.text_input(
        "Enter search query:",
        placeholder="e.g. How does Adaptive Retrieval Routing optimize cost and accuracy?",
        key="search_input",
    )
    selected_search_scope = s_col2.selectbox(
        "Search Scope:",
        options=list(doc_options.keys()),
        index=default_doc_idx,
        key="search_scope_sel",
    )
    filter_search_id = doc_options[selected_search_scope]

    col_btn, col_info = st.columns([1, 4])
    do_search = col_btn.button("Search", type="primary", key="btn_search")

    if (do_search or search_query) and search_query.strip():
        t0 = time.perf_counter()
        results = retriever.retrieve(
            query=search_query,
            top_k=top_k_val,
            score_threshold=score_thresh_val,
            filter_doc_id=filter_search_id,
        )
        latency = (time.perf_counter() - t0) * 1000.0

        st.caption(f"Retrieved {len(results)} matches in {latency:.2f} ms")

        if not results:
            st.info("No matching passages exceeded the similarity score threshold.")
        else:
            for rank, item in enumerate(results, start=1):
                highlighted_text = highlight_terms(item.text, search_query)
                st.markdown(
                    f"""
                    <div class="search-card">
                        <div class="card-header">
                            <div>
                                <strong style="color: #38bdf8; font-size: 1.05rem;">#{rank} {item.doc_title}</strong>
                                <span class="source-badge" style="margin-left: 8px;">{item.doc_source} (Chunk {item.position})</span>
                            </div>
                            <span class="score-badge">Similarity: {item.score:.4f}</span>
                        </div>
                        <div class="passage-text">
                            {highlighted_text}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ==============================================================================
# TAB 2: ASK AI (GROUNDED RAG)
# ==============================================================================
with tab_ask:
    st.markdown("#### Ask questions grounded exclusively in the indexed knowledge base")

    a_col1, a_col2 = st.columns([3, 1])
    ask_scope_label = a_col2.selectbox(
        "Target Document Scope:",
        options=list(doc_options.keys()),
        index=default_doc_idx,
        key="ask_scope_sel",
    )
    filter_ask_id = doc_options[ask_scope_label]

    # Quick prompt pills
    st.caption("Quick sample prompts:")
    qp_cols = st.columns(4)
    p_sum = qp_cols[0].button("📄 Summarize Document", use_container_width=True)
    p1 = qp_cols[1].button("What is Raft leader election?", use_container_width=True)
    p2 = qp_cols[2].button("How does Shor's algorithm factor?", use_container_width=True)
    p3 = qp_cols[3].button("Perovskite solar cell efficiency?", use_container_width=True)

    default_prompt = ""
    if p_sum:
        default_prompt = "Summarize the document and provide an in-depth analysis of its objectives, methodology, and key findings."
    elif p1:
        default_prompt = "What is Raft leader election and how is consensus achieved?"
    elif p2:
        default_prompt = "How does Shor's algorithm factor numbers using quantum computing?"
    elif p3:
        default_prompt = "What are Perovskite tandem solar cells and what is their efficiency?"

    ask_query = a_col1.text_input(
        "Ask a factual question or request an analysis:",
        value=default_prompt,
        placeholder="e.g. Summarize the article and explain its core problem and proposed solution.",
        key="ask_input",
    )

    if st.button("Generate Answer", type="primary", key="btn_ask") or default_prompt:
        if not ask_query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving evidence and synthesizing grounded response with Gemini..."):
                response = rag_pipeline.ask(
                    query=ask_query,
                    top_k=top_k_val,
                    provider_override=provider_code,
                    filter_doc_id=filter_ask_id,
                )

            # Grounding status badge
            if response.grounded:
                status_color = "#10b981"
                status_label = f"Grounded in {len(response.sources)} retrieved citations"
            else:
                status_color = "#f59e0b"
                status_label = "Insufficient Context / Refusal"

            st.markdown(
                f"""
                <div style="display: flex; gap: 12px; align-items: center; margin-top: 8px;">
                    <span style="background: {status_color}; color: #022c22; font-size: 0.8rem; font-weight: 700; padding: 4px 10px; border-radius: 12px;">
                        {status_label}
                    </span>
                    <span style="color: #94a3b8; font-size: 0.85rem;">
                        Provider: <b>{response.provider}</b> | Latency: <b>{response.latency_ms} ms</b>
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Answer Card (Markdown rendered)
            st.markdown(
                f"""
                <div class="answer-box">
                """,
                unsafe_allow_html=True,
            )
            st.markdown(response.answer)
            st.markdown("</div>", unsafe_allow_html=True)

            # Expandable sources
            if response.sources:
                st.markdown("##### 📚 Cited Evidence Sources")
                for i, src in enumerate(response.sources, start=1):
                    with st.expander(f"[{i}] {src.doc_title} — {src.doc_source} (Similarity: {src.score:.4f})"):
                        st.write(src.text)
                        st.caption(f"Doc ID: {src.doc_id} | Chunk: {src.position} | FAISS ID: {src.faiss_id}")


# ==============================================================================
# TAB 3: HISTORY & TELEMETRY
# ==============================================================================
with tab_history:
    st.markdown("#### Query Execution History (SQLite `queries` table)")
    history_items = db.get_query_history(limit=50)

    if not history_items:
        st.info("No queries logged yet. Run a search or question to populate history.")
    else:
        table_data = [
            {
                "ID": h["id"],
                "Question / Query": h["query"],
                "Answer Snippet": (h["answer"][:90] + "...") if len(h["answer"]) > 90 else h["answer"],
                "Latency (ms)": f"{h['latency_ms']:.1f}",
                "Timestamp (UTC)": h["created_at"],
            }
            for h in history_items
        ]
        st.dataframe(table_data, use_container_width=True)

        if st.button("Refresh Telemetry"):
            st.rerun()
