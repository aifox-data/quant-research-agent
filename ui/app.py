"""Streamlit UI — minimal, demo-oriented.

Sends a question to the running FastAPI service and renders the answer with
its citations, sub-queries, and validator verdict.
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.environ.get("QRA_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Quant Research Agent", page_icon=None, layout="wide")
st.title("Quantitative Research Agent")
st.caption(
    "Ingests arXiv q-fin papers and SEC filings; answers research "
    "questions with hybrid retrieval, multi-step reasoning, and grounded citations."
)

with st.sidebar:
    st.subheader("Service")
    st.code(API_URL, language=None)
    enable_tools = st.toggle("Enable tool use (FRED, code execution)", value=True)
    timeout_s = st.slider("Request timeout (s)", min_value=20, max_value=180, value=90)

question = st.text_area(
    "Research question",
    placeholder=(
        "e.g. Summarize the empirical evidence for the betting-against-beta "
        "anomaly surviving after 2010, and cite the strongest papers for and against."
    ),
    height=120,
)

if st.button("Run research", type="primary", disabled=not question.strip()):
    with st.spinner("Planning sub-queries, retrieving, synthesizing..."):
        try:
            r = httpx.post(
                f"{API_URL}/research",
                json={"question": question, "enable_tools": enable_tools},
                timeout=timeout_s,
            )
            r.raise_for_status()
            data = r.json()
        except httpx.HTTPError as exc:
            st.error(f"Request failed: {exc}")
            st.stop()

    col_a, col_b = st.columns([3, 1], gap="large")
    with col_a:
        st.subheader("Answer")
        st.markdown(data["answer"])

        st.subheader("Citations")
        for i, c in enumerate(data["citations"], start=1):
            with st.expander(f"[{i}] {c['title'] or c['source_id']}"):
                st.caption(f"source_id: {c['source_id']}  |  chunk #{c['chunk_index']}")
                st.write(c["snippet"])

    with col_b:
        st.subheader("Trace")
        st.code(data["trace_id"], language=None)

        st.subheader("Sub-queries")
        for sq in data.get("sub_queries", []):
            st.write(f"- {sq}")

        st.metric("Chunks retrieved", data.get("chunks_seen", 0))
        st.metric("Latency (s)", data.get("elapsed_seconds", 0.0))
        st.metric("Grounded?", "yes" if data.get("is_grounded") else "no")

        if data.get("validation_notes"):
            st.caption(data["validation_notes"])
