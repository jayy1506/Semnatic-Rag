"""Enterprise Document Intelligence & Semantic Search Platform."""

from __future__ import annotations

import os
import re
import tempfile
import time
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st

# Reload environment
load_dotenv(override=True)

from src.config import config
from src.db import db
from src.indexer import indexer
from src.retriever import retriever
from src.rag import rag_pipeline, INSUFFICIENT_CONTEXT_MESSAGE


st.set_page_config(
    page_title="Document Intelligence Engine — Vector Search & RAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Bespoke, high-legibility enterprise terminal design system
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #e2e8f0;
}

/* Background canvas */
.stApp {
    background-color: #080c14;
    background-image: 
        radial-gradient(at 0% 0%, rgba(30, 41, 59, 0.4) 0px, transparent 50%),
        radial-gradient(at 100% 100%, rgba(15, 23, 42, 0.6) 0px, transparent 50%);
}

/* Top Command Bar */
.top-command-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 14px 20px;
    margin-bottom: 20px;
}

.brand-title {
    font-family: 'Inter', sans-serif;
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
    display: flex;
    align-items: center;
    gap: 10px;
}

.brand-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    background: #1e293b;
    color: #38bdf8;
    padding: 2px 7px;
    border-radius: 4px;
    border: 1px solid #334155;
}

.sys-metrics-row {
    display: flex;
    gap: 16px;
    align-items: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: #94a3b8;
}

.metric-pill {
    background: #1e293b;
    border: 1px solid #334155;
    padding: 3px 8px;
    border-radius: 4px;
    color: #cbd5e1;
}

.metric-pill strong {
    color: #38bdf8;
}

.status-indicator {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 8px #10b981;
    margin-right: 6px;
}

/* Analysis Card */
.analysis-container {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 24px;
    margin-top: 14px;
    margin-bottom: 20px;
}

.analysis-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #1e293b;
    padding-bottom: 12px;
    margin-bottom: 18px;
}

.grounded-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    background: rgba(16, 185, 129, 0.1);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.3);
    padding: 3px 10px;
    border-radius: 4px;
}

.refusal-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    background: rgba(245, 158, 11, 0.1);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.3);
    padding: 3px 10px;
    border-radius: 4px;
}

/* Search results item */
.result-card {
    background: #0e1626;
    border: 1px solid #1e293b;
    border-radius: 6px;
    padding: 16px;
    margin-bottom: 12px;
}

.result-card:hover {
    border-color: #38bdf8;
}

.result-topline {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
}

.doc-name {
    font-weight: 600;
    font-size: 0.95rem;
    color: #f1f5f9;
}

.sim-score {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    background: #1e293b;
    color: #38bdf8;
    border: 1px solid #334155;
    padding: 3px 8px;
    border-radius: 4px;
}

.passage-body {
    font-size: 0.92rem;
    color: #cbd5e1;
    line-height: 1.6;
}

.meta-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #64748b;
    margin-right: 12px;
}

.highlight {
    background: rgba(56, 189, 248, 0.15);
    color: #7dd3fc;
    font-weight: 600;
    padding: 1px 4px;
    border-radius: 2px;
    border-bottom: 1px solid #38bdf8;
}

/* Tab labels */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #1e293b;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 4px 4px 0 0;
    color: #94a3b8;
    font-weight: 500;
    font-size: 0.88rem;
    padding: 8px 16px;
}

.stTabs [aria-selected="true"] {
    background: #0f172a !important;
    color: #38bdf8 !important;
    border-bottom: 2px solid #38bdf8 !important;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background-color: #0b0f19;
    border-right: 1px solid #1e293b;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def highlight_terms(text: str, query: str) -> str:
    """Highlight matched search tokens with clean monospace span."""
    terms = [re.escape(t) for t in re.findall(r"\w{3,}", query)]
    if not terms:
        return text
    pattern = re.compile(rf"\b({'|'.join(terms)})\b", re.IGNORECASE)
    return pattern.sub(r'<span class="highlight">\1</span>', text)


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
with st.sidebar:
    st.markdown("#### System Configuration")

    # Ingestion stats
    stats = db.get_stats()
    c1, c2 = st.columns(2)
    c1.metric("Indexed Docs", stats["document_count"])
    c2.metric("Total Vectors", indexer.total_vectors)

    st.markdown("---")
    st.markdown("##### Ingest New Document")
    uploaded_file = st.file_uploader(
        "Upload Technical PDF / TXT / MD",
        type=["pdf", "txt", "md"],
        help="Extracts text, builds boundary-aware chunks, generates 384-d normalized embeddings, and persists to FAISS + SQLite.",
    )

    if uploaded_file is not None:
        if st.button("Index Document", type="primary", use_container_width=True):
            suffix = Path(uploaded_file.name).suffix.lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_f:
                tmp_f.write(uploaded_file.getbuffer())
                tmp_path = Path(tmp_f.name)

            try:
                with st.spinner("Processing document..."):
                    dest_path = config.raw_docs_dir / uploaded_file.name
                    dest_path.write_bytes(uploaded_file.getbuffer())

                    added = indexer.add_document(dest_path)
                    st.session_state["last_uploaded_doc"] = uploaded_file.name
                    st.success(f"Indexed {added} chunks from '{uploaded_file.name}'")
                    time.sleep(1)
                    st.rerun()
            except Exception as e:
                st.error(f"Ingestion failed: {e}")
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

    st.markdown("---")
    st.markdown("##### Retrieval Parameters")
    top_k_val = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=10, value=5)
    score_thresh_val = st.slider(
        "Cosine Similarity Cutoff",
        min_value=0.0,
        max_value=1.0,
        value=0.20,
        step=0.02,
    )

    st.markdown("---")
    st.markdown("##### LLM Provider Selection")

    active_gemini_key = os.getenv("GEMINI_API_KEY") or config.gemini_api_key
    default_engine_idx = 1 if active_gemini_key else 0

    provider_choice = st.selectbox(
        "Execution Engine",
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
# TOP STATUS / COMMAND BAR
# ==============================================================================
active_model_label = "Gemini 2.5 Flash" if provider_code == "gemini" else provider_code.title()
st.markdown(
    f"""
    <div class="top-command-bar">
        <div class="brand-title">
            <span><span class="status-indicator"></span>DOCUMENT INTELLIGENCE PLATFORM</span>
            <span class="brand-tag">v1.2.0 • PRODUCTION</span>
        </div>
        <div class="sys-metrics-row">
            <span class="metric-pill">CORPUS: <strong>{stats['document_count']} DOCS</strong></span>
            <span class="metric-pill">FAISS INDEX: <strong>{indexer.total_vectors} VECTORS (384-D)</strong></span>
            <span class="metric-pill">ENGINE: <strong>{active_model_label}</strong></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_intel, tab_search, tab_corpus, tab_audit = st.tabs(
    ["[01] Document Intelligence & Synthesis", "[02] Dense Semantic Search", "[03] Corpus Registry", "[04] Audit & Telemetry"]
)

# Build document options
all_docs = db.get_all_documents()
doc_options = {"[Global Corpus] All Documents": None}
for d in all_docs:
    doc_options[f"{d['title']} ({d['source']})"] = d["id"]

default_doc_idx = 0
last_uploaded = st.session_state.get("last_uploaded_doc")
if last_uploaded:
    for idx, (label, did) in enumerate(doc_options.items()):
        if last_uploaded in label:
            default_doc_idx = idx
            break


# ==============================================================================
# TAB 1: DOCUMENT INTELLIGENCE & SYNTHESIS
# ==============================================================================
with tab_intel:
    st.markdown("##### Analytical Query & Document Briefing")

    row1_c1, row1_c2 = st.columns([3, 1])
    ask_scope_label = row1_c2.selectbox(
        "Target Document Focus:",
        options=list(doc_options.keys()),
        index=default_doc_idx,
        key="intel_scope_sel",
    )
    filter_ask_id = doc_options[ask_scope_label]

    # Quick briefing buttons
    st.caption("Standard Investigation Modes:")
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    btn_exec = m_col1.button("Executive Summary", use_container_width=True)
    btn_arch = m_col2.button("Methodology & Architecture", use_container_width=True)
    btn_eval = m_col3.button("Empirical Benchmarks", use_container_width=True)
    btn_trade = m_col4.button("Tradeoffs & Limitations", use_container_width=True)

    action_prompt = ""
    if btn_exec:
        action_prompt = "Provide a comprehensive executive summary and structured analysis of this document, detailing its core problem, proposed methodology, and key findings."
    elif btn_arch:
        action_prompt = "Explain the technical architecture, algorithms, and core design mechanisms proposed in this document."
    elif btn_eval:
        action_prompt = "Detail the empirical evaluation, experimental setup, datasets used, and key benchmark results reported in this document."
    elif btn_trade:
        action_prompt = "What are the primary tradeoffs, limitations, and future directions identified in this document?"

    user_query = row1_c1.text_input(
        "Enter question or analysis instruction:",
        value=action_prompt,
        placeholder="e.g. Summarize the paper and explain its core problem and proposed solution.",
        key="intel_query_input",
    )

    if st.button("Execute Analysis", type="primary", key="btn_exec_intel") or action_prompt:
        if not user_query.strip():
            st.warning("Please enter an analytical instruction.")
        else:
            with st.spinner("Retrieving verified passages and synthesizing grounded analysis..."):
                response = rag_pipeline.ask(
                    query=user_query,
                    top_k=top_k_val,
                    provider_override=provider_code,
                    filter_doc_id=filter_ask_id,
                )

            status_badge = (
                f'<span class="grounded-badge">VERIFIED GROUNDED // {len(response.sources)} SOURCES</span>'
                if response.grounded
                else '<span class="refusal-badge">INSUFFICIENT CONTEXT</span>'
            )

            # Metadata header bar
            st.markdown(
                f"""
                <div class="analysis-container">
                    <div class="analysis-header">
                        <div>
                            {status_badge}
                            <span class="meta-chip" style="margin-left: 12px;">ENGINE: {response.provider.upper()}</span>
                            <span class="meta-chip">EXECUTION: {response.latency_ms:.1f} ms</span>
                        </div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #64748b;">
                            TOP-K: {top_k_val} | CUTOFF: {score_thresh_val}
                        </div>
                    </div>
                """,
                unsafe_allow_html=True,
            )

            # Rendered Markdown Response
            st.markdown(response.answer)
            st.markdown("</div>", unsafe_allow_html=True)

            # Evidence Inspector
            if response.sources:
                st.markdown("###### Verified Evidence Sources")
                for i, src in enumerate(response.sources, start=1):
                    with st.expander(f"[{i}] {src.doc_title} — {src.doc_source} (Cosine Score: {src.score:.4f})"):
                        st.markdown(f"**Document**: `{src.doc_source}` | **Chunk Position**: `{src.position}` | **Vector ID**: `{src.faiss_id}`")
                        st.write(src.text)

            # Export analysis
            st.download_button(
                label="Export Briefing (Markdown)",
                data=response.answer,
                file_name="document_intelligence_briefing.md",
                mime="text/markdown",
            )


# ==============================================================================
# TAB 2: DENSE SEMANTIC SEARCH
# ==============================================================================
with tab_search:
    st.markdown("##### Nearest Neighbor Vector Discovery (FAISS FlatIP)")

    sc1, sc2 = st.columns([3, 1])
    search_query = sc1.text_input(
        "Enter semantic query or keyword:",
        placeholder="e.g. Adaptive Retrieval Routing Pareto frontier accuracy cost",
        key="search_term_input",
    )
    search_scope_label = sc2.selectbox(
        "Corpus Filter:",
        options=list(doc_options.keys()),
        index=default_doc_idx,
        key="search_tab_scope",
    )
    filter_search_id = doc_options[search_scope_label]

    if st.button("Execute Vector Search", type="primary", key="btn_run_search") or search_query:
        if search_query.strip():
            t0 = time.perf_counter()
            results = retriever.retrieve(
                query=search_query,
                top_k=top_k_val,
                score_threshold=score_thresh_val,
                filter_doc_id=filter_search_id,
            )
            lat = (time.perf_counter() - t0) * 1000.0

            st.caption(f"Retrieved {len(results)} matches in {lat:.2f} ms")

            if not results:
                st.info("No matching chunks exceeded the similarity score threshold.")
            else:
                for rank, item in enumerate(results, start=1):
                    highlighted_text = highlight_terms(item.text, search_query)
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-topline">
                                <div>
                                    <span class="meta-chip">MATCH #{rank}</span>
                                    <span class="doc-name">{item.doc_title}</span>
                                    <span class="meta-chip" style="margin-left: 8px;">FILE: {item.doc_source} (CHUNK {item.position})</span>
                                </div>
                                <span class="sim-score">COSINE: {item.score:.4f}</span>
                            </div>
                            <div class="passage-body">
                                {highlighted_text}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


# ==============================================================================
# TAB 3: CORPUS REGISTRY
# ==============================================================================
with tab_corpus:
    st.markdown("##### Ingested Document Inventory")
    docs = db.get_all_documents()
    chunks = db.get_all_chunks()

    chunk_counts = {}
    for c in chunks:
        chunk_counts[c["doc_id"]] = chunk_counts.get(c["doc_id"], 0) + 1

    registry_table = [
        {
            "Doc ID": d["id"],
            "Document Title": d["title"],
            "Source Filename": d["source"],
            "Format": Path(d["source"]).suffix.upper().replace(".", ""),
            "Indexed Chunks": chunk_counts.get(d["id"], 0),
            "Ingestion Date (UTC)": d["created_at"][:19].replace("T", " "),
        }
        for d in docs
    ]
    st.dataframe(registry_table, use_container_width=True)


# ==============================================================================
# TAB 4: AUDIT & TELEMETRY LOGS
# ==============================================================================
with tab_audit:
    st.markdown("##### Real-Time Query Audit Log (SQLite `queries` Table)")
    history_items = db.get_query_history(limit=100)

    if not history_items:
        st.info("No queries recorded yet.")
    else:
        audit_table = [
            {
                "Query ID": h["id"],
                "Instruction / Question": h["query"],
                "Synthesized Snippet": (h["answer"][:120] + "...") if len(h["answer"]) > 120 else h["answer"],
                "Latency (ms)": f"{h['latency_ms']:.1f}",
                "Timestamp (UTC)": h["created_at"][:19].replace("T", " "),
            }
            for h in history_items
        ]
        st.dataframe(audit_table, use_container_width=True)

        if st.button("Refresh Telemetry Stream"):
            st.rerun()
