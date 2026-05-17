"""
Analytics — DocuMind
Tracks query history, latency, token usage, and model performance
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime


# ── Session State Logger ────────────────────────────────────────────────────────

def init_analytics():
    """Initialize analytics storage in Streamlit session state."""
    if "query_log" not in st.session_state:
        st.session_state.query_log = []


def log_query(query: str, llm_result: dict, num_chunks: int, top_chunk_score: float):
    """
    Log a completed query to session state for the analytics dashboard.
    Called after every successful LLM response.
    """
    init_analytics()
    entry = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "query": query[:60] + "..." if len(query) > 60 else query,
        "model": llm_result.get("model_name", llm_result.get("model", "unknown")),
        "provider": llm_result.get("provider", "unknown"),
        "latency_s": llm_result.get("latency_s", 0),
        "prompt_tokens": llm_result.get("prompt_tokens", 0),
        "completion_tokens": llm_result.get("completion_tokens", 0),
        "total_tokens": llm_result.get("total_tokens", 0),
        "chunks_retrieved": num_chunks,
        "top_similarity": top_chunk_score,
    }
    st.session_state.query_log.append(entry)


def get_log_df() -> pd.DataFrame:
    """Return query log as a pandas DataFrame."""
    init_analytics()
    if not st.session_state.query_log:
        return pd.DataFrame()
    return pd.DataFrame(st.session_state.query_log)


# ── Charts ─────────────────────────────────────────────────────────────────────

def render_analytics_dashboard():
    """Render the full analytics dashboard in Streamlit."""
    df = get_log_df()

    if df.empty:
        st.info("💡 Ask some questions first — analytics will appear here.")
        return

    # ── KPI Row ──
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Queries", len(df))
    col2.metric("Avg Latency", f"{df['latency_s'].mean():.2f}s")
    col3.metric("Total Tokens Used", f"{df['total_tokens'].sum():,}")
    col4.metric("Avg Similarity Score", f"{df['top_similarity'].mean():.3f}")

    st.divider()

    # ── Latency over time ──
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Response latency per query")
        fig_lat = px.bar(
            df,
            x=df.index,
            y="latency_s",
            color="provider",
            color_discrete_map={"Gemini": "#4285F4", "Groq": "#FF6B35"},
            labels={"x": "Query #", "latency_s": "Latency (s)"},
            height=280,
        )
        fig_lat.update_layout(
            margin=dict(l=0, r=0, t=0, b=0),
            legend=dict(orientation="h", y=-0.2),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_lat, use_container_width=True)

    with col_b:
        st.subheader("Token usage breakdown")
        if len(df) > 0:
            # Stacked bar: prompt vs completion tokens
            fig_tok = go.Figure()
            fig_tok.add_trace(go.Bar(
                name="Prompt tokens",
                x=list(df.index),
                y=df["prompt_tokens"].tolist(),
                marker_color="#A8C4F0"
            ))
            fig_tok.add_trace(go.Bar(
                name="Completion tokens",
                x=list(df.index),
                y=df["completion_tokens"].tolist(),
                marker_color="#4285F4"
            ))
            fig_tok.update_layout(
                barmode="stack",
                height=280,
                margin=dict(l=0, r=0, t=0, b=0),
                legend=dict(orientation="h", y=-0.2),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Query #",
                yaxis_title="Tokens",
            )
            st.plotly_chart(fig_tok, use_container_width=True)

    st.divider()

    # ── Model comparison (if multiple models used) ──
    if df["model"].nunique() > 1:
        st.subheader("Model comparison")
        model_stats = df.groupby("model").agg(
            avg_latency=("latency_s", "mean"),
            avg_tokens=("total_tokens", "mean"),
            queries=("query", "count"),
        ).reset_index()

        col_c, col_d = st.columns(2)
        with col_c:
            fig_cmp = px.bar(
                model_stats,
                x="model",
                y="avg_latency",
                color="model",
                title="Average latency by model",
                height=260,
                labels={"avg_latency": "Avg latency (s)", "model": ""},
            )
            fig_cmp.update_layout(
                showlegend=False,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=0, r=0, t=30, b=0),
            )
            st.plotly_chart(fig_cmp, use_container_width=True)

        with col_d:
            fig_tok2 = px.bar(
                model_stats,
                x="model",
                y="avg_tokens",
                color="model",
                title="Average tokens by model",
                height=260,
                labels={"avg_tokens": "Avg tokens", "model": ""},
            )
            fig_tok2.update_layout(
                showlegend=False,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=0, r=0, t=30, b=0),
            )
            st.plotly_chart(fig_tok2, use_container_width=True)

    # ── Raw query log ──
    with st.expander("Full query log"):
        st.dataframe(df, use_container_width=True)
