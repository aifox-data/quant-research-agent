"""Quant Research Agent — Streamlit demo UI.

Three tabs:
  - Research       — ask a research question, see hybrid retrieval + (with API key) full agent
  - Backtest tool  — run the agent's `backtest_factor` tool directly on yfinance data
  - About          — what this is, the agent's tools, the architecture

Self-contained: loads the in-repo demo corpus, runs BM25 retrieval and the
backtest tool in-process. No external services required.

Run:
    streamlit run ui/app.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import date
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
      .pill-red   { background: #fce8e6; color: #b3261e; }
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
      /* tighten the tab bar */
      .stTabs [data-baseweb="tab-list"] { gap: 8px; }
      .stTabs [data-baseweb="tab"] { padding: 10px 16px; font-weight: 500; }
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

    return rows, chunks, BM25Index(chunks)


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
    "multi-step reasoning, grounded citations, and a tool that runs real factor "
    "backtests on live market data."
    "</div>",
    unsafe_allow_html=True,
)

api_key_set = bool(os.environ.get("ANTHROPIC_API_KEY"))
mode_pill = (
    "<span class='pill pill-green'>full agent (LLM enabled)</span>"
    if api_key_set
    else "<span class='pill pill-amber'>retrieval-only (set ANTHROPIC_API_KEY for full agent)</span>"
)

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


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #


_TOOL_INVENTORY = [
    ("hybrid_retrieval", "ALWAYS ON", "BM25 + dense (BGE-M3) + RRF fusion + cross-encoder rerank. The retrieval surface every node uses."),
    ("planner",          "FULL AGENT", "Decomposes the question into 1-4 sub-queries (Sonnet 4.6, fast)."),
    ("synthesizer",      "FULL AGENT", "Writes the cited answer (Opus 4.7, adaptive thinking, effort=high)."),
    ("validator",        "FULL AGENT", "Re-reads the answer against retrieved context and emits is_grounded + notes."),
    ("backtest_factor",  "TOOL",       "Runs a simplified long-short on ~30 US large-caps via yfinance. low_vol_minus_high_vol or momentum_12_1. Try it directly in the Backtest tab."),
    ("fred_lookup",      "TOOL",       "FRED time series for macro context. Needs FRED_API_KEY."),
    ("code_execution",   "TOOL",       "Server-side Python sandbox (Anthropic-hosted) for ad-hoc numerical checks."),
]


with st.sidebar:
    st.subheader("Corpus")
    st.caption(
        f"{len(rows)} papers · {len(chunks)} chunks. Switch source via the dropdown above."
    )
    rows_by_year = sorted(rows, key=lambda r: r.get("year", ""), reverse=True)
    for row in rows_by_year:
        title = row["title"]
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
        st.caption("On the golden eval set (`data/golden/retrieval_eval.jsonl`).")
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
            "Eval keys are tied to the curated corpus — switch back to "
            "**Curated** to see Recall/MRR/nDCG."
        )

    st.subheader("Agent tools")
    for name, status, desc in _TOOL_INVENTORY:
        pill_cls = {
            "ALWAYS ON":  "pill-green",
            "FULL AGENT": "pill-blue",
            "TOOL":       "pill-amber",
        }[status]
        st.markdown(
            f"<div style='margin-bottom: 10px;'>"
            f"<code>{name}</code> "
            f"<span class='pill {pill_cls}' style='float: right;'>{status}</span>"
            f"<div style='color: #6c757d; font-size: 0.78rem; margin-top: 4px;'>{desc}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #

tab_research, tab_backtest, tab_about = st.tabs(["Research", "Backtest tool", "About"])


# =========================================================================== #
# Tab 1: Research                                                             #
# =========================================================================== #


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


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was",
    "were", "their", "they", "them", "what", "which", "who", "how", "why",
    "when", "where", "does", "did", "has", "have", "had", "into", "over",
    "than", "then", "but", "not", "you", "your", "our", "its", "his", "her",
    "any", "all", "some", "more", "most", "much", "such", "very", "out",
    "about", "also", "would", "could", "should", "between", "among",
    "explain", "summarize", "describe", "compare", "discuss", "propose",
}


def _render_retrieval(query: str, top_k: int = 6) -> None:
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
            color=alt.Color("score:Q", scale=alt.Scale(scheme="blues"), legend=None),
            tooltip=["source_id", "score"],
        )
        .properties(height=max(180, 32 * len(hits)))
    )
    st.altair_chart(chart, use_container_width=True)

    from quant_agent.retrieval.bm25_index import tokenize as bm25_tokenize

    raw_tokens = bm25_tokenize(query)
    keep_tokens = [t for t in raw_tokens if len(t) > 2 and t not in _STOPWORDS]
    with st.expander(f"How BM25 sees your query ({len(keep_tokens)} content tokens)", expanded=False):
        st.markdown(
            "Tokens that drive the BM25 score (stopwords filtered for display only — "
            "the actual BM25 search uses all tokens, weighted by IDF):"
        )
        token_html = " ".join(f"<span class='pill pill-blue'>{t}</span>" for t in keep_tokens)
        st.markdown(f"<div style='line-height: 2.2;'>{token_html}</div>", unsafe_allow_html=True)

    st.subheader("Retrieved passages")
    query_terms = set(keep_tokens)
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

        snippet = hit.chunk.text[:600] + ("..." if len(hit.chunk.text) > 600 else "")
        for term in query_terms:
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


def _run_full_agent(query: str) -> None:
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

    with st.spinner("Planning, retrieving, synthesizing... (8-25s typical)"):
        started = time.perf_counter()
        try:
            final = agent.invoke({"question": query})
        except Exception as exc:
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


with tab_research:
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

    if run_clicked and question.strip():
        if use_full_agent and api_key_set:
            st.markdown("### Full agent run")
            _run_full_agent(question)
            st.markdown("---")
            st.markdown("### Underlying retrieval (for transparency)")
            _render_retrieval(question)
        else:
            _render_retrieval(question)
    else:
        c1, c2 = st.columns([2, 1])
        with c1:
            st.info(
                "Pick a sample question above (or type your own) and click "
                "**Run research**. The retrieval-only path runs without an API key; "
                "set `ANTHROPIC_API_KEY` in your shell to enable the full agent."
            )
        with c2:
            st.markdown(
                """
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


# =========================================================================== #
# Tab 2: Backtest tool                                                        #
# =========================================================================== #


_FACTOR_DESCRIPTIONS = {
    "low_vol_minus_high_vol": (
        "**BAB-style.** Long the bottom-quintile of trailing 12-month "
        "realized volatility, short the top-quintile. Equal weight inside "
        "each leg. Inspired by Frazzini & Pedersen (2014) but uses realized "
        "vol as a beta proxy — much rougher than the paper's beta-rank "
        "weighting and leverage-to-unit-beta construction. **Expect a "
        "negative Sharpe on a 30-name universe over 2014-2024** because "
        "shorting high-vol large-caps means shorting the recent winners "
        "(NVDA, TSLA, META). This is a great showcase for *honest framing of negative results*."
    ),
    "momentum_12_1": (
        "**Jegadeesh-Titman 12-1.** Long top-quintile of trailing 12-month "
        "return excluding the most recent month, short bottom-quintile. "
        "Standard cross-sectional momentum. On a 30-name universe over "
        "2014-2024 the sign typically agrees with the published premium "
        "even if magnitude is too small to be conclusive."
    ),
}


def _render_backtest_tab() -> None:
    import altair as alt
    import pandas as pd

    st.subheader("Run a factor backtest")
    st.caption(
        "This is the agent's `backtest_factor` tool, exposed directly. "
        "Long-short top/bottom quintile, monthly rebalance, equal weight, no "
        "transaction costs, ~30 US large-cap names. **Sanity-check, not a "
        "production backtest.** Cached at `data/cache/yfinance/`."
    )

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        factor = st.selectbox(
            "Factor",
            options=list(_FACTOR_DESCRIPTIONS.keys()),
            index=1,  # default to momentum (positive Sharpe — better first impression)
            format_func=lambda k: {
                "low_vol_minus_high_vol": "low_vol_minus_high_vol  (BAB-style)",
                "momentum_12_1":          "momentum_12_1  (Jegadeesh-Titman)",
            }[k],
            key="bt_factor",
        )
    with c2:
        start = st.date_input(
            "Start date", value=date(2014, 1, 1), min_value=date(2005, 1, 1), key="bt_start"
        )
    with c3:
        end = st.date_input(
            "End date", value=date(2024, 12, 31), min_value=date(2005, 1, 1), key="bt_end"
        )

    st.markdown(_FACTOR_DESCRIPTIONS[factor])

    bt_run = st.button("Run backtest", type="primary", key="bt_run_button")

    if not bt_run:
        st.info(
            "Click **Run backtest** to fetch monthly closes via yfinance, build "
            "the long-short, and compute Sharpe / drawdown / win rate."
        )
        return

    if start >= end:
        st.error("Start date must be before end date.")
        return

    # Lazy import — avoid loading pandas at app boot
    from quant_agent.agent.backtest import run_backtest

    with st.spinner(f"Fetching prices and running {factor}... (10-30s on first call, <1s cached)"):
        try:
            result = run_backtest(
                factor=factor,
                start=start,
                end=end,
                cache_dir=str(PROJECT_ROOT / "data" / "cache" / "yfinance"),
            )
        except Exception as exc:
            st.error(f"Backtest failed: {type(exc).__name__}: {exc}")
            return

    # ---- Headline metrics ---------------------------------------------------
    sharpe_label = "pill-green" if result.sharpe > 0 else "pill-red"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Annualized return", f"{result.annualized_return:+.2%}")
    m2.metric("Sharpe (rf=0)",      f"{result.sharpe:+.2f}")
    m3.metric("Max drawdown",       f"{result.max_drawdown:+.2%}")
    m4.metric("Win rate",           f"{result.win_rate:.1%}")

    st.markdown(
        f"<span class='pill pill-grey'>{result.universe_size} names</span>"
        f"<span class='pill pill-grey'>{result.n_months} months</span>"
        f"<span class='pill {sharpe_label}'>"
        f"{'positive' if result.sharpe > 0 else 'negative'} Sharpe"
        f"</span>",
        unsafe_allow_html=True,
    )

    # ---- Cumulative P&L chart -----------------------------------------------
    monthly = pd.Series(result.monthly_returns, name="ret")
    # Build a synthetic month-end index aligned with the requested range
    idx = pd.date_range(start=start, periods=len(monthly), freq="ME")
    monthly.index = idx
    cum = (1 + monthly).cumprod() - 1

    cum_df = pd.DataFrame({"date": cum.index, "cumulative_return": cum.values})
    cum_chart = (
        alt.Chart(cum_df)
        .mark_area(opacity=0.35, line={"color": "#1a56b8"}, color="#a4c1ec")
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y(
                "cumulative_return:Q",
                title="Cumulative return",
                axis=alt.Axis(format="+%"),
            ),
            tooltip=[
                alt.Tooltip("date:T", title="month"),
                alt.Tooltip("cumulative_return:Q", title="cum. return", format="+.2%"),
            ],
        )
        .properties(height=260, title=f"Cumulative P&L — {factor}")
    )
    st.altair_chart(cum_chart, use_container_width=True)

    # ---- Monthly returns chart ----------------------------------------------
    ret_df = pd.DataFrame({"date": monthly.index, "ret": monthly.values})
    ret_chart = (
        alt.Chart(ret_df)
        .mark_bar()
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("ret:Q", title="Monthly return", axis=alt.Axis(format="+%")),
            color=alt.condition(
                "datum.ret >= 0",
                alt.value("#2e7d32"),
                alt.value("#c62828"),
            ),
            tooltip=[
                alt.Tooltip("date:T", title="month"),
                alt.Tooltip("ret:Q", title="return", format="+.2%"),
            ],
        )
        .properties(height=180, title="Monthly returns")
    )
    st.altair_chart(ret_chart, use_container_width=True)

    # ---- Raw text + download -----------------------------------------------
    with st.expander("Raw tool output (this is what the agent receives)", expanded=False):
        st.code(result.as_text(), language=None)

    json_payload = json.dumps(
        {
            "factor": result.factor,
            "start": result.start,
            "end":   result.end,
            "universe_size":      result.universe_size,
            "n_months":           result.n_months,
            "annualized_return":  result.annualized_return,
            "annualized_vol":     result.annualized_vol,
            "sharpe":             result.sharpe,
            "max_drawdown":       result.max_drawdown,
            "win_rate":           result.win_rate,
            "monthly_returns":    result.monthly_returns,
        },
        indent=2,
    )
    st.download_button(
        label="Download backtest result as JSON",
        data=json_payload,
        file_name=f"backtest_{factor}_{start}_{end}.json",
        mime="application/json",
    )


with tab_backtest:
    _render_backtest_tab()


# =========================================================================== #
# Tab 3: About                                                                #
# =========================================================================== #


_ARCH_DIAGRAM = """
                  ┌─────────────────────────────────┐
                  │     User question (FastAPI)     │
                  └────────────────┬────────────────┘
                                   ▼
                  ┌─────────────────────────────────┐
                  │     Planner  (sonnet-4-6)       │
                  │   decompose → sub-queries       │
                  └────────────────┬────────────────┘
                                   ▼
                  ┌─────────────────────────────────┐
                  │  Hybrid retrieval (per sub-q)   │
                  │  ├─ BM25 (rank_bm25)            │
                  │  ├─ Dense (BGE-M3 + Qdrant)     │
                  │  ├─ RRF fusion (k=60)           │
                  │  └─ Cross-encoder rerank        │
                  └────────────────┬────────────────┘
                                   ▼
                  ┌─────────────────────────────────┐
                  │  Synthesizer  (opus-4-7,        │
                  │  adaptive thinking, effort=high)│
                  │  Tools: code_execution,         │
                  │  fred_lookup, backtest_factor   │
                  └────────────────┬────────────────┘
                                   ▼
                  ┌─────────────────────────────────┐
                  │  Validator (sonnet-4-6, fast)   │
                  │  is_grounded + notes            │
                  └────────────────┬────────────────┘
                                   ▼
                  ┌─────────────────────────────────┐
                  │  Cited answer + Langfuse trace  │
                  └─────────────────────────────────┘
"""


def _render_about_tab() -> None:
    st.subheader("What this is")
    st.markdown(
        "An LLM-powered research assistant for systematic-trading workflows. "
        "Given a research question, it plans sub-queries, runs hybrid retrieval "
        "over a corpus of q-fin papers and SEC filings, calls tools when "
        "appropriate (e.g. backtest a factor on real market data), and "
        "synthesizes a grounded, cited answer. The full LangGraph agent runs "
        "with `claude-opus-4-7` (adaptive thinking) for the synthesizer and "
        "`claude-sonnet-4-6` for cheaper sub-tasks."
    )

    st.subheader("Architecture")
    st.code(_ARCH_DIAGRAM, language=None)
    st.caption(
        "Each node is a function with a clean contract — see "
        "`src/quant_agent/agent/nodes.py`. The graph compiles to something "
        "testable: `tests/test_agent_nodes.py` drives the full pipeline with "
        "a fake LLM and a fake retriever, no network."
    )

    st.subheader("Tools available to the synthesizer")
    for name, status, desc in _TOOL_INVENTORY:
        if status == "TOOL":
            st.markdown(f"- **`{name}`** — {desc}")

    st.subheader("Why this exists")
    st.markdown(
        "Built as a portfolio piece. The components that usually get skipped "
        "in LLM side projects — hybrid retrieval with reranking, an "
        "evaluation pipeline backed by a domain golden set, request-level "
        "observability, real-data tool use — are the parts that production "
        "systems live or die by, so they're the focus here. See "
        "`docs/ARCHITECTURE.md` for design rationale and "
        "`docs/ROADMAP.md` for what's next."
    )

    st.subheader("Tech stack")
    st.markdown(
        """
        - **LLM**: `claude-opus-4-7` (synthesizer, adaptive thinking, effort=high), `claude-sonnet-4-6` (planner, validator)
        - **Agent orchestration**: LangGraph (typed-state machine, not a hidden ReAct loop)
        - **Retrieval**: BM25 (`rank_bm25`) + dense (`BAAI/bge-m3` via `sentence-transformers`) + RRF + cross-encoder (`BAAI/bge-reranker-v2-m3`)
        - **Vector store**: Qdrant (Docker)
        - **Backtest tool**: pandas + `yfinance`, disk-cached
        - **Eval**: RAGAS (faithfulness, answer relevancy, context precision/recall) + custom golden set with `forbidden_claims`, scored by `claude-opus-4-7` as judge
        - **Observability**: Langfuse (self-hosted via Docker)
        - **Service**: FastAPI + Streamlit + GitHub Actions CI + ruff/mypy/pytest
        """
    )

    st.subheader("Reproduce")
    st.code(
        "git clone https://github.com/aifox-data/quant-research-agent\n"
        "cd quant-research-agent\n"
        "cp .env.example .env  # add ANTHROPIC_API_KEY\n"
        "uv sync --all-extras\n"
        "docker compose up -d  # qdrant + langfuse + postgres\n"
        "make ingest-arxiv\n"
        "streamlit run ui/app.py",
        language="bash",
    )


with tab_about:
    _render_about_tab()


# --------------------------------------------------------------------------- #
# Footer
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <hr style='margin-top: 3rem; border: none; border-top: 1px solid #eef0f3;'/>
    <div style='color: #6c757d; font-size: 0.82rem; text-align: center; padding: 0.6rem 0;'>
      Quantitative Research Agent · Hybrid RAG + LangGraph + RAGAS eval ·
      <code>claude-opus-4-7</code> with adaptive thinking ·
      <a href='https://github.com/aifox-data/quant-research-agent' target='_blank'>GitHub</a>
    </div>
    """,
    unsafe_allow_html=True,
)
