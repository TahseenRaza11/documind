"""
DocuMind — Multi-LLM RAG Chatbot
Built with: Streamlit · ChromaDB · SentenceTransformers · Gemini · Groq
"""

import streamlit as st
from dotenv import load_dotenv

from utils.rag_engine import ingest_document, retrieve_chunks, build_prompt, TOP_K
from utils.llm_router import query_llm, benchmark_all_models, MODELS, DEFAULT_SYSTEM_PROMPT
from utils.analytics import log_query, render_analytics_dashboard, init_analytics

load_dotenv()

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocuMind",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes blink {
    0%, 80%, 100% { opacity: 0.15; transform: scale(0.85); }
    40%           { opacity: 1;    transform: scale(1.15); }
}

.user-msg {
    background: linear-gradient(135deg, #1a73e8, #1557b0);
    color: white;
    padding: 13px 18px;
    border-radius: 20px 20px 5px 20px;
    margin: 10px 0 10px auto;
    max-width: 78%;
    font-size: 0.95rem;
    line-height: 1.5;
    box-shadow: 0 2px 8px rgba(26,115,232,0.25);
    animation: fadeSlideIn 0.25s ease;
}

.bot-msg {
    background: #f1f3f4;
    color: #202124;
    padding: 13px 18px;
    border-radius: 20px 20px 20px 5px;
    margin: 10px auto 10px 0;
    max-width: 82%;
    font-size: 0.95rem;
    line-height: 1.6;
    box-shadow: 0 2px 8px rgba(0,0,0,0.07);
    animation: fadeSlideIn 0.3s ease;
}

/* Typing indicator */
.typing-indicator {
    display: flex;
    align-items: center;
    gap: 5px;
    padding: 14px 18px;
    background: #f1f3f4;
    border-radius: 20px 20px 20px 5px;
    width: fit-content;
    margin: 6px 0;
    animation: fadeSlideIn 0.2s ease;
}
.typing-dot {
    width: 8px; height: 8px;
    background: #888;
    border-radius: 50%;
    display: inline-block;
    animation: blink 1.2s infinite ease-in-out;
}
.typing-dot:nth-child(2) { animation-delay: 0.2s; }
.typing-dot:nth-child(3) { animation-delay: 0.4s; }

/* Source pills */
.source-pill {
    display: inline-block;
    background: #e8f0fe;
    color: #1a73e8;
    padding: 3px 11px;
    border-radius: 12px;
    font-size: 0.76rem;
    margin: 2px 3px;
    font-weight: 600;
    letter-spacing: 0.01em;
}

/* Meta caption row */
.meta-row {
    font-size: 0.75rem;
    color: #888;
    margin-top: 6px;
    display: flex;
    align-items: center;
    gap: 10px;
}

.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { font-weight: 500; }
</style>
""", unsafe_allow_html=True)


# ── Session State Init ─────────────────────────────────────────────────────────
def init_session():
    defaults = {
        "chat_history": [],
        "doc_meta": None,
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "selected_model": list(MODELS.keys())[0],
        "top_k": TOP_K,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session()
init_analytics()


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/brain.png", width=60)
    st.title("DocuMind")
    st.caption("Multi-LLM RAG Chatbot")
    st.divider()

    st.subheader("📄 Upload document")
    uploaded_file = st.file_uploader(
        "PDF, DOCX, or TXT",
        type=["pdf", "docx", "txt"],
        help="Your document stays local — only chunks are embedded"
    )

    if uploaded_file:
        if (
            st.session_state.doc_meta is None
            or st.session_state.doc_meta["filename"] != uploaded_file.name
        ):
            with st.spinner("Ingesting document..."):
                try:
                    meta = ingest_document(uploaded_file)
                    st.session_state.doc_meta = meta
                    st.session_state.chat_history = []
                    st.success(f"✅ Ready! {meta['num_chunks']} chunks indexed in {meta['ingest_time_s']}s")
                except Exception as e:
                    st.error(f"Error: {e}")

    if st.session_state.doc_meta:
        meta = st.session_state.doc_meta
        st.info(
            f"**{meta['filename']}**\n\n"
            f"📊 {meta['num_chunks']} chunks · {meta['total_chars']:,} chars\n\n"
            f"⚡ Indexed in {meta['ingest_time_s']}s"
        )

    st.divider()

    st.subheader("🤖 Model")
    st.session_state.selected_model = st.selectbox(
        "Select LLM",
        options=list(MODELS.keys()),
        label_visibility="collapsed",
    )
    st.caption(MODELS[st.session_state.selected_model]["description"])

    st.divider()

    st.subheader("⚙️ RAG settings")
    st.session_state.top_k = st.slider(
        "Chunks to retrieve (top-k)",
        min_value=1, max_value=8, value=TOP_K,
        help="More chunks = more context, but slower and more tokens"
    )

    with st.expander("🛠 Edit system prompt"):
        st.session_state.system_prompt = st.text_area(
            "System prompt",
            value=st.session_state.system_prompt,
            height=180,
            label_visibility="collapsed",
        )
        if st.button("Reset to default"):
            st.session_state.system_prompt = DEFAULT_SYSTEM_PROMPT
            st.rerun()

    st.divider()
    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# ── Main Area ──────────────────────────────────────────────────────────────────
st.title("🧠 DocuMind")
st.caption("Ask questions about your document — powered by RAG + multi-LLM")

tab_chat, tab_benchmark, tab_sources, tab_analytics = st.tabs([
    "💬 Chat", "⚔️ Benchmark models", "🔍 Source chunks", "📊 Analytics"
])


# ── Helper: run a query and append to history ──────────────────────────────────
def run_query(query: str):
    """Core RAG + LLM call. Appends result to chat_history."""

    # 1. Retrieve
    with st.spinner(""):
        st.markdown("""
        <div class="typing-indicator">
            <span class="typing-dot"></span>
            <span class="typing-dot"></span>
            <span class="typing-dot"></span>
        </div>
        """, unsafe_allow_html=True)

        chunks = retrieve_chunks(
            query,
            st.session_state.doc_meta["collection_id"],
            top_k=st.session_state.top_k
        )
        system_prompt, user_message = build_prompt(
            query, chunks, st.session_state.system_prompt
        )

        # 2. Call LLM
        result = query_llm(system_prompt, user_message, st.session_state.selected_model)
        result["model_name"] = st.session_state.selected_model

        # 3. Log analytics
        top_score = chunks[0]["score"] if chunks else 0
        log_query(query, result, len(chunks), top_score)

    # 4. Save to history
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": result["text"],
        "sources": chunks,
        "meta": result,
    })
    st.rerun()


# ═══════════════════════════════════════════════════════
# TAB 1: CHAT
# ═══════════════════════════════════════════════════════
with tab_chat:
    if not st.session_state.doc_meta:
        st.warning("👈 Upload a document in the sidebar to get started.")
        st.stop()

    # ── Render full chat history ──
    for i, msg in enumerate(st.session_state.chat_history):
        if msg["role"] == "user":
            st.markdown(
                f'<div class="user-msg">{msg["content"]}</div>',
                unsafe_allow_html=True
            )
        else:
            with st.chat_message("assistant"):
                st.markdown(msg["content"])

                # Source pills
                if msg.get("sources"):
                    pills = "".join(
                        f'<span class="source-pill">📄 Chunk {j+1} · {s["score"]:.3f}</span>'
                        for j, s in enumerate(msg["sources"])
                    )
                    st.markdown(f'<div style="margin-top:8px">{pills}</div>', unsafe_allow_html=True)

                # Meta row
                if msg.get("meta"):
                    m = msg["meta"]
                    st.markdown(
                        f'<div class="meta-row">'
                        f'⏱ {m.get("latency_s","?")}s &nbsp;·&nbsp; '
                        f'🪙 {m.get("total_tokens","?")} tokens &nbsp;·&nbsp; '
                        f'🤖 {m.get("model_name", m.get("model","?"))}'
                        f'</div>',
                        unsafe_allow_html=True
                    )

    # ── Chat input box ──
    query = st.chat_input("Ask a question about your document...")
    if query:
        st.session_state.chat_history.append({"role": "user", "content": query})
        try:
            run_query(query)
        except Exception as e:
            st.error(f"Error: {e}")


# ═══════════════════════════════════════════════════════
# TAB 2: BENCHMARK
# ═══════════════════════════════════════════════════════
with tab_benchmark:
    st.subheader("⚔️ Side-by-side model benchmark")
    st.caption("Run the same query across all models simultaneously and compare results.")

    if not st.session_state.doc_meta:
        st.warning("Upload a document first.")
    else:
        bench_query = st.text_input(
            "Benchmark query",
            placeholder="e.g. Summarize the main points of this document",
        )

        if st.button("🚀 Run benchmark across all models", type="primary", disabled=not bench_query):
            with st.spinner("Querying all models..."):
                chunks = retrieve_chunks(
                    bench_query,
                    st.session_state.doc_meta["collection_id"],
                    top_k=st.session_state.top_k
                )
                system_prompt, user_message = build_prompt(
                    bench_query, chunks, st.session_state.system_prompt
                )
                results = benchmark_all_models(system_prompt, user_message)

            cols = st.columns(len(results))
            for col, res in zip(cols, results):
                with col:
                    icon = "✅" if res["status"] == "success" else "❌"
                    st.markdown(f"### {icon} {res['model_name']}")
                    if res["status"] == "success":
                        st.metric("Latency", f"{res['latency_s']}s")
                        st.metric("Tokens", res["total_tokens"])
                        st.markdown("**Answer:**")
                        st.markdown(res["text"])
                    else:
                        st.error(res.get("error", "Unknown error"))


# ═══════════════════════════════════════════════════════
# TAB 3: SOURCE CHUNKS VIEWER
# ═══════════════════════════════════════════════════════
with tab_sources:
    st.subheader("🔍 Inspect retrieved source chunks")
    st.caption("See exactly which parts of your document the model used to answer.")

    if not st.session_state.doc_meta:
        st.warning("Upload a document first.")
    else:
        inspect_query = st.text_input("Query to inspect", placeholder="Type any question...")
        k_inspect = st.slider("Number of chunks", 1, 10, 4)

        if st.button("Retrieve chunks", disabled=not inspect_query):
            chunks = retrieve_chunks(
                inspect_query,
                st.session_state.doc_meta["collection_id"],
                top_k=k_inspect
            )
            for i, chunk in enumerate(chunks):
                with st.expander(f"Chunk {i+1} — Similarity: {chunk['score']:.4f}", expanded=(i == 0)):
                    st.markdown(chunk["text"])
                    st.caption(f"ID: {chunk['chunk_index']}")


# ═══════════════════════════════════════════════════════
# TAB 4: ANALYTICS
# ═══════════════════════════════════════════════════════
with tab_analytics:
    st.subheader("📊 Session analytics dashboard")
    render_analytics_dashboard()