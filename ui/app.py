"""Quant Research Agent — Streamlit demo UI.

Self-contained: loads the in-repo demo corpus and runs BM25 retrieval +
(optional) full LangGraph agent in-process. No external services required.

Run:
    streamlit run ui/app.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quant_agent.ingestion.chunker import Chunk, chunk_text  # noqa: E402
from quant_agent.retrieval.bm25_index import BM25Index  # noqa: E402

DEMO_CORPUS = PROJECT_ROOT / "data" / "golden" / "demo_corpus.jsonl"
ARXIV_CORPUS = PROJECT_ROOT / "data" / "golden" / "arxiv_corpus.jsonl"
EVAL_SET = PROJECT_ROOT / "data" / "golden" / "retrieval_eval.jsonl"


# --------------------------------------------------------------------------- #
# Page config + styling
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="Quantitative Research Agent",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      /* tighten default streamlit padding */
      .block-container { padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1200px; }
      h1 { font-size: 2.0rem !important; letter-spacing: -0.02em; }
      .subtle { color: #6c757d; font-size: 0.92rem; }
      .pill {
        display: inline-block; padding: 2px 9px; border-radius: 999px;
        font-size: 0.78rem; margin-right: 6px; font-weight: 500;
      }
      .pill-green { background: #e6f4ea; color: #1f7a3a; }
      .pill-blue  { background: #e8f0fe; color: #1a56b8; }
      .pill-amber { background: #fff4e5; color: #9a5b00; }
      .pill-grey  { background: #eef0f3; color: #555; }
      .src-box {
        background: #fafbfc; border: 1px solid #e6e8eb; border-radius: 8px;
        padding: 14px 16px; margin-bottom: 10px;
      }
      .src-title { font-weight: 600; font-size: 0.95rem; margin-bottom: 4px; }
      .src-meta  { color: #6c757d; font-size: 0.8rem; margin-bottom: 8px; }
      .src-snippet {
        font-size: 0.88rem; line-height: 1.5; color: #2c3034;
        background: #fff; padding: 10px 12px; border-radius: 6px;
        border: 1px solid #eef0f3;
      }
      .stMetric { background: #fafbfc; border-radius: 8px; padding: 8px 12px;
                  border: 1px solid #eef0f3; }
      mark { background: #fff3a8; padding: 1px 3px; border-radius: 3px; }
      [data-testid="stMetricValue"] { font-size: 1.4rem !important; }
      [data-testid="stMetricLabel"] { color: #6c757d !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #


@st.cache_resource(show_spinner=False)
def load_curated_corpus() -> tuple[list[dict[str, str]], list[Chunk], BM25Index]:
    """The 12 hand-picked, well-labelled q-fin papers shipped with the repo."""
    rows: list[dict[str, str]] = []
    with DEMO_CORPUS.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    chunks: list[Chunk] = []
    for row in rows:
        body = f"{row['title']}\n\n{row['text']}"
        chunks.extend(
            chunk_text(
                body,
                source_id=row["source_id"],
                chunk_size_tokens=384,
                chunk_overlap_tokens=48,
                metadata={
                    "title": row["title"],
                    "authors": row.get("authors", ""),
                    "year": row.get("year", ""),
                    "venue": row.get("venue", ""),
                },
            )
        )

    index = BM25Index(chunks)
    return rows, chunks, index


@st.cache_resource(show_spinner=False)
def load_arxiv_corpus() -> tuple[list[dict[str, str]], list[Chunk], BM25Index] | None:
    """Optional: BM25 corpus produced by `make ingest-arxiv`."""
    if not ARXIV_CORPUS.exists():
        return None
    chunks: list[Chunk] = []
    rows: list[dict[str, str]] = []
    with ARXIV_CORPUS.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            chunks.append(
                Chunk(
                    text=o["text"],
                    source_id=o["source_id"],
                    chunk_index=o["chunk_index"],
                    char_start=o["char_start"],
                    char_end=o["char_end"],
                    metadata=o.get("metadata", {}),
                )
            )
            # Each ingested chunk = one paper (we ingested abstracts only).
            rows.append(
                {
                    "source_id": o["source_id"],
                    "title": o["metadata"].get("title", ""),
                    "authors": o["metadata"].get("authors", ""),
                    "year": (o["metadata"].get("published", "") or "")[:4],
                    "venue": "arXiv " + (o["metadata"].get("primary_category", "") or ""),
                    "text": o["text"],
                }
            )
    if not chunks:
        return None
    return rows, chunks, BM25Index(chunks)


@st.cache_data(show_spinner=False)
def compute_corpus_metrics(_index: BM25Index) -> dict[str, float]:
    """Run the retrieval-only metrics on the golden eval set."""
    if not EVAL_SET.exists():
        return {}
    from quant_agent.eval.retrieval_metrics import evaluate, load_eval_set

    examples = load_eval_set(EVAL_SET)

    def retrieve_fn(q: str) -> list[str]:
        return [h.chunk.source_id for h in _index.search(q, top_k=10)]

    return evaluate(examples, retrieve_fn, k=5)


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #

curated = load_curated_corpus()
arxiv = load_arxiv_corpus()

st.title("Quantitative Research Agent")
st.markdown(
    "<div class='subtle'>"
    "Hybrid retrieval (BM25 + dense + reranker) over q-fin papers and filings, "
    "with multi-step reasoning and grounded citations."
    "</div>",
    unsafe_allow_html=True,
)

api_key_set = bool(os.environ.get("ANTHROPIC_API_KEY"))
mode_pill = (
    "<span class='pill pill-green'>full agent (LLM enabled)</span>"
    if api_key_set
    else "<span class='pill pill-amber'>retrieval-only (set ANTHROPIC_API_KEY for full agent)</span>"
)

# Corpus picker — visible if both curated + ingested arxiv are available.
header_col, picker_col = st.columns([3, 1])
with header_col:
    st.markdown(mode_pill, unsafe_allow_html=True)
with picker_col:
    options = ["Curated (12, hand-labelled)"]
    if arxiv is not None:
        options.append(f"arXiv ingest ({len(arxiv[0])} papers)")
    corpus_choice = st.selectbox(
        "Corpus", options, label_visibility="collapsed", key="corpus_choice"
    )

if corpus_choice.startswith("arXiv") and arxiv is not None:
    rows, chunks, index = arxiv
else:
    rows, chunks, index = curated

st.markdown(
    f"<span class='pill pill-grey'>{len(rows)} papers</span>"
    f"<span class='pill pill-grey'>{len(chunks)} chunks</span>",
    unsafe_allow_html=True,
)

st.divider()

# --------------------------------------------------------------------------- #
# Sidebar: corpus + metrics
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.subheader("Corpus")
    st.caption(
        f"{len(rows)} hand-picked papers covering factor investing, anomalies, "
        "multiple testing, and ML-quant pitfalls. Replace with your own arXiv "
        "ingest via `make ingest-arxiv`."
    )
    # Group by year for a cleaner browse
    rows_by_year = sorted(rows, key=lambda r: r.get("year", ""), reverse=True)
    for row in rows_by_year:
        title = row["title"]
        # Use first author + et al. when there are multiple authors
        authors_full = row.get("authors", "")
        first_author = authors_full.split(",")[0].strip() if authors_full else ""
        author_short = (
            f"{first_author} et al." if "," in authors_full and first_author else first_author
        )
        venue = row.get("venue", "")
        year = row.get("year", "")
        with st.expander(title, expanded=False):
            st.markdown(
                f"<span class='pill pill-grey'>{year}</span>"
                f"<span class='pill pill-blue'>{venue}</span>",
                unsafe_allow_html=True,
            )
            st.caption(author_short)
            st.write(row["text"][:400] + ("..." if len(row["text"]) > 400 else ""))

    st.subheader("Retrieval metrics")
    if corpus_choice.startswith("Curated"):
        st.caption("Run on the golden eval set (`data/golden/retrieval_eval.jsonl`).")
        metrics = compute_corpus_metrics(index)
        if metrics:
            col1, col2 = st.columns(2)
            col1.metric("Recall@5", f"{metrics.get('recall@5', 0):.3f}")
            col2.metric("MRR",      f"{metrics.get('mrr', 0):.3f}")
            col3, col4 = st.columns(2)
            col3.metric("nDCG@5",   f"{metrics.get('ndcg@5', 0):.3f}")
            col4.metric("Examples", f"{int(metrics.get('n_examples', 0))}")
    else:
        st.caption(
            "Eval set is keyed against the curated corpus only — switch back "
            "to **Curated** to see Recall/MRR/nDCG, or write a new eval set "
            "for the ingested arXiv source IDs."
        )

    st.subheader("Architecture")
    st.caption(
        "Planner → Hybrid retrieval (BM25 [+ dense + rerank when configured]) "
        "→ Synthesizer (claude-opus-4-7, adaptive thinking) → Validator. "
        "See `docs/ARCHITECTURE.md`."
    )

# --------------------------------------------------------------------------- #
# Main: question input + sample buttons
# --------------------------------------------------------------------------- #

SAMPLE_QUESTIONS: list[dict[str, str]] = [
    {
        "label": "BAB factor",
        "topic": "Factor model",
        "question": "Explain the betting-against-beta (BAB) factor and the mechanism Frazzini and Pedersen propose for it.",
    },
    {
        "label": "Fama-French 5",
        "topic": "Asset pricing",
        "question": "How does the Fama-French five-factor model differ from the three-factor model? Which factor becomes redundant?",
    },
    {
        "label": "Multiple testing",
        "topic": "Methodology",
        "question": "What multiple-testing concern do Harvey, Liu, and Zhu raise, and what t-stat threshold do they propose?",
    },
    {
        "label": "ML-quant pitfalls",
        "topic": "Research process",
        "question": "What are the most-cited pitfalls in ML-driven systematic trading according to Lopez de Prado?",
    },
    {
        "label": "q-factor vs FF5",
        "topic": "Model comparison",
        "question": "Compare the Hou-Xue-Zhang q-factor model to the Fama-French five-factor model.",
    },
]

st.subheader("Ask a research question")
st.caption("Click a sample to load it, or type your own. Hover a sample to see the full question.")

if "question_text" not in st.session_state:
    st.session_state.question_text = SAMPLE_QUESTIONS[0]["question"]

cols = st.columns(len(SAMPLE_QUESTIONS))
for i, sq in enumerate(SAMPLE_QUESTIONS):
    if cols[i].button(
        sq["label"],
        key=f"sample_{i}",
        help=f"{sq['topic']} — {sq['question']}",
        use_container_width=True,
    ):
        st.session_state.question_text = sq["question"]

question = st.text_area(
    "Your question:",
    value=st.session_state.question_text,
    height=110,
    label_visibility="collapsed",
    key="question_input",
)

run_col, opt_col = st.columns([1, 4])
with run_col:
    run_clicked = st.button("Run research", type="primary", use_container_width=True)
with opt_col:
    use_full_agent = st.toggle(
        "Use full agent (planner → retrieval → synthesis → validator)",
        value=api_key_set,
        disabled=not api_key_set,
        help=("Requires ANTHROPIC_API_KEY in env." if not api_key_set else None),
    )

st.divider()

# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #


def render_retrieval(query: str, top_k: int = 6) -> None:
    import altair as alt
    import pandas as pd

    started = time.perf_counter()
    hits = index.search(query, top_k=top_k)
    elapsed_ms = (time.perf_counter() - started) * 1000

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Hits returned", len(hits))
    m2.metric("Top BM25 score", f"{hits[0].score:.2f}" if hits else "—")
    m3.metric("Latency", f"{elapsed_ms:.1f} ms")
    m4.metric("Corpus size", f"{len(chunks)} chunks")

    if not hits:
        st.warning("No BM25 matches in the demo corpus. Try a different question.")
        return

    # ---- Visualization: retrieval score bar chart ---------------------------
    st.subheader("Score distribution")
    df = pd.DataFrame(
        [
            {
                "rank": f"[{i + 1}] {(h.chunk.metadata.get('title', '')[:50] + '...') if len(h.chunk.metadata.get('title', '')) > 50 else h.chunk.metadata.get('title', '')}",
                "score": float(h.score),
                "source_id": h.chunk.source_id,
                "rank_idx": i + 1,
            }
            for i, h in enumerate(hits)
        ]
    )
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("rank:N", sort=None, title=None, axis=alt.Axis(labelLimit=400)),
            x=alt.X("score:Q", title="BM25 score"),
            color=alt.Color(
                "score:Q",
                scale=alt.Scale(scheme="blues"),
                legend=None,
            ),
            tooltip=["source_id", "score"],
        )
        .properties(height=max(180, 32 * len(hits)))
    )
    st.altair_chart(chart, use_container_width=True)

    # ---- Query analysis -----------------------------------------------------
    from quant_agent.retrieval.bm25_index import tokenize as bm25_tokenize

    raw_tokens = bm25_tokenize(query)
    _STOPWORDS = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was",
        "were", "their", "they", "them", "what", "which", "who", "how", "why",
        "when", "where", "does", "did", "has", "have", "had", "into", "over",
        "than", "then", "but", "not", "you", "your", "our", "its", "his", "her",
        "any", "all", "some", "more", "most", "much", "such", "very", "out",
        "about", "also", "would", "could", "should", "between", "among",
        "explain", "summarize", "describe", "compare", "discuss", "propose",
    }
    keep_tokens = [t for t in raw_tokens if len(t) > 2 and t not in _STOPWORDS]
    with st.expander(f"How BM25 sees your query ({len(keep_tokens)} content tokens)", expanded=False):
        st.markdown(
            "Tokens that drive the BM25 score (stopwords filtered for display only — "
            "the actual BM25 search uses all tokens, weighted by IDF):"
        )
        token_html = " ".join(
            f"<span class='pill pill-blue'>{t}</span>" for t in keep_tokens
        )
        st.markdown(f"<div style='line-height: 2.2;'>{token_html}</div>", unsafe_allow_html=True)

    # ---- Cards --------------------------------------------------------------
    st.subheader("Retrieved passages")
    query_terms = set(keep_tokens)

    # Score-tier coloring: top score gets green, score >= 50% of top gets blue,
    # else grey. Communicates "how confident is BM25 about this hit?".
    top_score = hits[0].score if hits else 1.0

    for i, hit in enumerate(hits, start=1):
        title = hit.chunk.metadata.get("title", "")
        authors = hit.chunk.metadata.get("authors", "")
        year = hit.chunk.metadata.get("year", "")
        venue = hit.chunk.metadata.get("venue", "")

        ratio = hit.score / top_score if top_score > 0 else 0
        if ratio >= 0.85:
            tier_class, tier_label = "pill-green", "strong match"
        elif ratio >= 0.5:
            tier_class, tier_label = "pill-blue", "good match"
        else:
            tier_class, tier_label = "pill-grey", "weak match"

        # Highlight query terms in snippet
        snippet = hit.chunk.text[:600] + ("..." if len(hit.chunk.text) > 600 else "")
        for term in query_terms:
            import re

            pattern = re.compile(rf"\b({re.escape(term)})\b", re.IGNORECASE)
            snippet = pattern.sub(r"<mark>\1</mark>", snippet)

        st.markdown(
            f"""
            <div class='src-box'>
              <div class='src-title'>[{i}] {title}
                <span class='pill {tier_class}' style='margin-left: 8px;'>{tier_label}</span>
              </div>
              <div class='src-meta'>
                <code>{hit.chunk.source_id}</code> &nbsp;·&nbsp;
                {authors} &nbsp;·&nbsp; {venue} {year} &nbsp;·&nbsp;
                BM25 score <b>{hit.score:.2f}</b>
              </div>
              <div class='src-snippet'>{snippet}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---- Download results ---------------------------------------------------
    payload = json.dumps(
        {
            "query": query,
            "tokens_used": keep_tokens,
            "hits": [
                {
                    "rank": i + 1,
                    "source_id": h.chunk.source_id,
                    "title": h.chunk.metadata.get("title", ""),
                    "authors": h.chunk.metadata.get("authors", ""),
                    "year": h.chunk.metadata.get("year", ""),
                    "score": float(h.score),
                    "snippet": h.chunk.text[:600],
                }
                for i, h in enumerate(hits)
            ],
        },
        ensure_ascii=False,
        indent=2,
    )
    st.download_button(
        label="Download results as JSON",
        data=payload,
        file_name="retrieval_results.json",
        mime="application/json",
    )


def run_full_agent(query: str) -> None:
    if not api_key_set:
        st.error("ANTHROPIC_API_KEY not set. Cannot run the full agent.")
        return
    try:
        import anthropic

        from quant_agent.agent.graph import build_graph
        from quant_agent.retrieval.hybrid import HybridRetriever
    except ImportError as exc:
        st.error(f"Missing dependency: {exc}. Run `uv sync` first.")
        return

    retriever = HybridRetriever(bm25=index, dense=None, reranker=None, embed_query=None)
    client = anthropic.Anthropic()
    agent = build_graph(llm=client.messages.create, retriever=retriever, enable_tools=False)

    with st.spinner("Planning, retrieving, synthesizing... (8–25s typical)"):
        started = time.perf_counter()
        try:
            final = agent.invoke({"question": query})
        except Exception as exc:  # pragma: no cover
            st.error(f"Agent failed: {exc}")
            return
        elapsed = time.perf_counter() - started

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sub-queries", len(final.get("sub_queries", [])))
    m2.metric("Chunks", final.get("chunks_seen", 0))
    m3.metric("Latency", f"{elapsed:.1f}s")
    m4.metric("Grounded?", "yes" if final.get("is_grounded") else "no")

    if final.get("sub_queries"):
        with st.expander("Sub-queries the planner produced", expanded=False):
            for sq in final["sub_queries"]:
                st.markdown(f"- {sq}")

    st.subheader("Answer")
    st.markdown(final.get("answer", ""))

    if final.get("citations"):
        st.subheader("Citations")
        for i, c in enumerate(final["citations"], start=1):
            with st.expander(f"[{i}] {c['title']}"):
                st.caption(f"`{c['source_id']}` · chunk #{c['chunk_index']}")
                st.write(c["snippet"])

    if final.get("validation_notes"):
        st.caption(f"**Validator**: {final['validation_notes']}")


if run_clicked and question.strip():
    if use_full_agent and api_key_set:
        st.markdown("### Full agent run")
        run_full_agent(question)
        st.markdown("---")
        st.markdown("### Underlying retrieval (for transparency)")
        render_retrieval(question)
    else:
        render_retrieval(question)
elif not run_clicked:
    c1, c2 = st.columns([2, 1])
    with c1:
        st.info(
            "Pick a sample question above (or type your own) and click "
            "**Run research**. The retrieval-only path runs without an API key; "
            "set `ANTHROPIC_API_KEY` in your shell to enable the full agent.",
        )
    with c2:
        st.markdown(
            f"""
            <div class='src-box'>
              <div class='src-title'>What you'll see</div>
              <div class='src-snippet'>
                <ul style='margin: 0; padding-left: 18px;'>
                  <li>Latency, hit count, top score</li>
                  <li>Score distribution chart</li>
                  <li>Cited passages with query terms highlighted</li>
                  <li>Match-tier badges (strong / good / weak)</li>
                  <li>Downloadable JSON of results</li>
                </ul>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# --------------------------------------------------------------------------- #
# Footer
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <hr style='margin-top: 3rem; border: none; border-top: 1px solid #eef0f3;'/>
    <div style='color: #6c757d; font-size: 0.82rem; text-align: center; padding: 0.6rem 0;'>
      Quantitative Research Agent · Hybrid RAG + LangGraph + RAGAS eval ·
      <code>claude-opus-4-7</code> with adaptive thinking.
      See <code>docs/ARCHITECTURE.md</code> for design notes and
      <code>docs/ROADMAP.md</code> for what's next.
    </div>
    """,
    unsafe_allow_html=True,
)
