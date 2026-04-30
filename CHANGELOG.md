# Changelog

## Unreleased — v0.3 backtest tool

### Added

- **`backtest_factor` agent tool** — client-side tool that runs a
  simplified factor long-short on a 30-name US large-cap universe via
  `yfinance`, monthly rebalance, equal-weight top/bottom quintile.
  Returns annualized Sharpe, return, vol, max drawdown, win rate. Two
  factors supported in v0.1: `low_vol_minus_high_vol` (BAB-style) and
  `momentum_12_1` (Jegadeesh-Titman). Cache to disk so repeated calls
  don't hammer yfinance.
- **`src/quant_agent/agent/backtest.py`** — pure-pandas implementation
  with `backtest_from_prices()` (offline, fully unit-testable) and
  `run_backtest()` (fetch + compute) split for testability.
- **8 backtest unit tests** (`tests/test_backtest.py`), fully offline
  with synthetic price panels — covers signal builders, rank cuts,
  drift detection, summary text, empty-range error.
- **Synthesizer prompt updated** to mention the new tool and constrain
  framing: "always frame results as 'a simplified validation on a
  30-name universe', NOT as evidence for or against the paper's full
  empirical results."
- **`docs/DEMO_OUTPUT.md` rewritten** as a four-layer demonstration:
  retrieval metrics, three synthesizer answers (BAB / FF5 / HLZ
  multiple-testing), and one tool-using run that calls
  `backtest_factor` on real yfinance data and writes a regime-aware,
  multiple-testing-conscious answer about a negative live result.

### Tests

- 37 / 37 passing (29 prior + 8 backtest).

---

## Unreleased — v0.1 polish

### Added

- **SEC EDGAR ingestion** (`src/quant_agent/ingestion/sec_edgar.py`):
  ticker→CIK resolver (24h disk-cached), rate-limit-aware fetcher,
  10-K / 10-Q listing via the submissions API, dependency-light HTML
  stripper, best-effort `Item N.` section splitting, and a
  `documents_to_corpus` adapter that emits per-section chunks when
  sections are detected.
- **12 SEC EDGAR unit tests** (network-free): HTML stripping, item
  splitting, section-bleed checks, source_id stability, corpus adapter.
- **`--bm25-only` flag** on the ingestion pipeline: skip
  Qdrant/embeddings for setups without Docker. Also `--output` to
  override the BM25 corpus path.
- **30-paper real arXiv corpus** at `data/golden/arxiv_corpus.jsonl`,
  produced by `python -m quant_agent.ingestion.pipeline --query
  "factor investing momentum value" --max-papers 30 --bm25-only`.
- **Corpus picker** in the Streamlit UI: toggle between the 12-paper
  curated set (with eval-set metrics shown) and the 30-paper arXiv ingest.
- **Real synthesizer output** captured to `docs/DEMO_OUTPUT.md` —
  Claude run with the exact synthesizer system prompt + retrieved
  context, demonstrating the agent's actual cited answer for the BAB
  question.

### Changed

- `pipeline.run()` is now `bm25_only`-aware; no longer requires
  Qdrant + sentence-transformers in the runtime path when called with
  the new flag.
- Sample buttons in the UI now show distinct topic labels
  (BAB factor / Fama-French 5 / Multiple testing / ML-quant pitfalls /
  q-factor vs FF5) instead of "Sample 1..5". Hover reveals the full
  question + topic.

### Tests

- 29 / 29 passing (17 prior + 12 new SEC EDGAR).

---

## v0.1.0 — initial scaffold

### Added

- arXiv loader using the `arxiv` package; produces `Document` records.
- Recursive token-aware chunker (`tiktoken` `cl100k_base`) with
  paragraph/sentence/word fallback and configurable overlap.
- BM25 sparse retrieval (`rank_bm25`), in-memory, with simple alphanumeric
  tokenizer that preserves tickers/factor names.
- BGE-M3 dense embedder via `sentence-transformers`, lazy-loaded so unit
  tests stay fast.
- Qdrant vector-store wrapper with payload-based metadata.
- BGE-reranker-v2-m3 cross-encoder reranker via `FlagEmbedding`.
- Reciprocal Rank Fusion (k=60) for fusing BM25 + dense rankings.
- LangGraph agent: planner → retriever → synthesizer → validator. State
  is a `TypedDict` with immutable updates.
- Two tools: server-side `code_execution_20260120` and client-side
  `fred_lookup` for macro time series.
- Three eval layers: retrieval-only metrics (Recall@k, MRR, nDCG), RAGAS
  (faithfulness, answer relevancy, context precision/recall), and a
  domain golden set scored by Opus 4.7 as judge with a structured rubric.
- FastAPI service (`POST /research`) with request-level Langfuse traces.
- Streamlit demo UI (`ui/app.py`): self-contained, loads the in-repo
  demo corpus, BM25 retrieval with score-distribution chart and
  query-term highlighting, optional full-agent toggle when API key set.
- Docker compose: Qdrant + Langfuse + Postgres for self-hosted
  observability.
- GitHub Actions CI: ruff format + ruff lint + mypy + pytest.
- Scheduled Claude Code resume task: `scheduled-resume.bat` +
  Task Scheduler XML + queue protocol (`.claude-queue/next-task.md`).
- Documentation: `README.md`, `docs/ARCHITECTURE.md`, `docs/EVAL.md`,
  `docs/DEMO_OUTPUT.md`, `docs/ROADMAP.md`.
- Demo corpus: 12 hand-picked q-fin papers (BAB, Fama-French 3/5,
  Carhart, Jegadeesh-Titman, AMP, Novy-Marx, HLZ, q-factor, time-series
  momentum, López de Prado, AMH).
- Golden eval sets: 10 retrieval queries with relevant source IDs;
  7 domain questions with required claims, required citations, and
  forbidden claims.
- Tests: 17 passing, including end-to-end LangGraph traversal with a
  fake LLM and fake retriever.

### Verified

- BM25 retrieval on the in-repo eval set:
  Recall@5 = **0.950**, MRR = **0.950**, nDCG@5 = **0.924** over 10 queries.
- All 17 unit + integration tests pass.
- Streamlit UI renders end-to-end with retrieval results + altair score
  chart + query-term highlighting.

### Known limitations

- Without `ANTHROPIC_API_KEY` set, the full LangGraph agent path cannot
  run. The demo falls back to BM25-only retrieval.
- BGE-M3 / FlagEmbedding cold load is slow (~30 s on first dense query
  while the model downloads); subsequent queries are sub-second.
- Cross-encoder reranker is CPU-only by default; ~400 ms per top-50
  rerank batch on a modern laptop.
- SEC EDGAR ingestion is documented in the roadmap but not implemented
  in v0.1.
