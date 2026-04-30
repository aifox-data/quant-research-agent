# Roadmap

Honest list of what's built versus what would graduate this from a portfolio
piece to a production system.

## Built (v0.1)

- [x] arXiv ingestion + recursive token-aware chunking
- [x] Hybrid retrieval: BM25 + dense (BGE-M3) + RRF + cross-encoder rerank
- [x] LangGraph agent: planner → retriever → synthesizer → validator
- [x] Tool use: code execution (server-side), FRED lookup (client-side)
- [x] Evaluation: retrieval metrics, RAGAS, domain golden judge
- [x] FastAPI service + Streamlit UI
- [x] Langfuse observability hook
- [x] Docker compose for Qdrant + Langfuse
- [x] CI: ruff + mypy + pytest
- [x] Scheduled-resume task for unattended Claude Code runs

## v0.2 — corpus depth (1–2 weeks)

- [x] **SEC EDGAR ingestion** — `src/quant_agent/ingestion/sec_edgar.py`.
      Ticker→CIK resolver with 24h disk cache, rate-limit-aware fetcher
      (150ms between requests, well under the 10/s SEC limit), 10-K /
      10-Q listing via the submissions API, plain-text extraction via a
      dependency-light HTML stripper, and best-effort splitting on
      `Item N.` headers (Risk Factors, MD&A, Q&Q Disclosures, etc.).
      12 unit tests (`tests/test_sec_edgar.py`), all network-free.
- [ ] **FOMC statement / minutes ingestion**. Treat as a separate
      timeline-tagged corpus. Date filter on retrieval.
- [ ] **arXiv full-PDF download path**. Currently we index title +
      abstract; full PDFs add another 10× context. Use `pypdf` + section
      detection.
- [ ] **Time-aware retrieval**. Recency-weighted reranker — most q-fin
      questions are stale-sensitive (a 1997 finding may be superseded).

## v0.3 — verification, not just retrieval (1 week)

- [x] **Backtest tool** — `src/quant_agent/agent/backtest.py` plus
      `backtest_factor` registered as a client-side tool. Pure-pandas
      monthly long-short on a 30-name US large-cap universe via
      `yfinance`, with disk caching at `data/cache/yfinance/`. Two
      factors in v0.1 (`low_vol_minus_high_vol`, `momentum_12_1`); 8
      offline unit tests with synthetic price panels. Synthesizer
      prompt updated so the agent calls the tool only with explicit
      "simplified validation, not the paper's full result" framing —
      see `docs/DEMO_OUTPUT.md` Layer 3 for the canonical run.
- [ ] **More factors**. Add value (HML), profitability (RMW), and a
      betting-against-beta variant with proper beta-rank weighting
      (CAPM-regression beta against SPY) instead of realized-vol proxy.
- [ ] **FRED tool with charts**. Currently returns a textual table;
      extend to return inline matplotlib chart for sanity-check vision.
- [ ] **Citation snippet alignment**. Map `[n]` markers back to the exact
      sentence span in the source, not just the chunk.

## v0.4 — production engineering (2 weeks)

- [ ] **Streaming responses**. End-to-end `messages.stream` with
      token-level updates to the Streamlit UI. Currently the whole answer
      arrives at once.
- [ ] **Anthropic prompt caching**. Profile the system prompt + tool
      list; place `cache_control` on the frozen prefix once tools
      stabilize. Verify with `usage.cache_read_input_tokens`.
- [ ] **LLM router**. Cheap model first pass (Haiku 4.5 for retrieval
      query rewriting), escalate to Sonnet 4.6 for synthesis, Opus 4.7
      reserved for hard reasoning. ~3× cost reduction expected on the
      median request.
- [ ] **Background ingestion worker**. Replace CLI ingestion with
      Celery/Arq so corpus refresh doesn't require a developer at the
      keyboard.
- [ ] **Multi-tenant scoping**. Per-user corpus partitions, payload
      filters in Qdrant, per-trace user IDs in Langfuse.

## v0.5 — eval depth (2 weeks)

- [ ] **Golden set growth**. Current 7 hand-curated questions → 200,
      stratified across factor / macro / regulatory / methodology
      categories.
- [ ] **Held-out eval set**. Half the golden set held out from any
      iteration cycle to detect overfitting on prompts.
- [ ] **Pairwise human eval harness**. A/B comparison of answers from
      two checkpoints, scored by LLM judge with a structured rubric;
      occasionally validated by a human.
- [ ] **Failure-mode taxonomy**. Group golden-set failures by category
      (missing citation, wrong attribution, anachronism, hedge-without-
      evidence) so regressions are addressable, not just numerically
      tracked.

## Open questions

- **Reranker latency budget.** Cross-encoder is ~400 ms on CPU for top-50;
  is that acceptable for the chat UX, or does it need to move to GPU /
  smaller distilled cross-encoder?
- **Multi-paper synthesis vs single-paper Q&A.** Different prompts and
  different eval criteria. Worth splitting the agent into two specialized
  graphs?
- **Long-context vs RAG.** With Opus 4.7's 1M context window, is RAG
  still the right call for sub-50-paper corpora? Worth measuring
  faithfulness side-by-side.
