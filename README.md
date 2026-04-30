# Quantitative Research Agent

An LLM-powered research assistant for systematic-trading workflows.
Ingests academic papers (arXiv q-fin), regulatory filings (SEC EDGAR), and
macro data (FRED), and answers research questions with multi-step planning,
hybrid retrieval, and grounded citations.

> Built as a portfolio piece. Engineered with the parts that usually get
> skipped in LLM side-projects — hybrid retrieval with reranking, an
> evaluation pipeline backed by a domain golden set, and request-level
> observability — because those are the parts that production systems
> actually live or die by.

---

## What it does

Given a research question, the agent:

1. **Plans** — decomposes the question into sub-queries (LangGraph planner node).
2. **Retrieves** — runs hybrid retrieval (BM25 + dense BGE-M3) over the corpus,
   fuses with Reciprocal Rank Fusion, then reranks the top candidates with
   `BAAI/bge-reranker-v2-m3`.
3. **Reasons** — uses a tool-using agent with code execution for ad-hoc
   numerical checks (e.g., "compute the in-sample Sharpe of this factor on
   FRED's `DGS10` series").
4. **Synthesizes** — produces a structured answer with inline citations
   keyed to source spans.

Example questions it can handle:

- *"What's the empirical evidence for the betting-against-beta anomaly
  surviving after 2010? Cite the strongest paper for and against."*
- *"Summarize the discussion of macro risk factors in the latest 10-K
  filings for the largest two US bond ETFs."*
- *"Frazzini & Pedersen's BAB factor — what's the formula, and what
  practical issues are raised in subsequent literature?"*

---

## Architecture

```
                  ┌─────────────────────────────────┐
                  │     User question (FastAPI)     │
                  └────────────────┬────────────────┘
                                   │
                                   ▼
                  ┌─────────────────────────────────┐
                  │     Planner  (claude-opus-4-7)  │
                  │   decompose → sub-queries       │
                  └────────────────┬────────────────┘
                                   │
                ┌──────────────────┼──────────────────┐
                ▼                  ▼                  ▼
        ┌───────────────┐  ┌───────────────┐  ┌───────────────┐
        │  Retriever    │  │  Retriever    │  │  Retriever    │
        │  (sub-q 1)    │  │  (sub-q 2)    │  │  (sub-q 3)    │
        └───────┬───────┘  └───────┬───────┘  └───────┬───────┘
                │                  │                  │
                └──────────────────┼──────────────────┘
                                   ▼
                  ┌─────────────────────────────────┐
                  │  Hybrid retrieval               │
                  │  ├─ BM25 (rank_bm25)            │
                  │  ├─ Dense (BGE-M3 + Qdrant)     │
                  │  ├─ RRF fusion                  │
                  │  └─ Cross-encoder rerank        │
                  └────────────────┬────────────────┘
                                   ▼
                  ┌─────────────────────────────────┐
                  │  Synthesizer                    │
                  │  (tools: code_exec, fred_lookup)│
                  └────────────────┬────────────────┘
                                   ▼
                  ┌─────────────────────────────────┐
                  │  Cited answer + audit trail     │
                  │  (Langfuse trace)               │
                  └─────────────────────────────────┘
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for design rationale,
trade-offs considered, and the things explicitly left out.

---

## Tech choices, with rationale

| Component | Choice | Why |
|---|---|---|
| Foundation model | `claude-opus-4-7` (adaptive thinking) | Best reasoning for multi-step research; adaptive thinking gives variable depth without manual `budget_tokens` tuning. Sonnet 4.6 used for cheaper sub-tasks. |
| Embeddings | `BAAI/bge-m3` | Multilingual, multi-granularity (dense + sparse + ColBERT). Top-tier on MTEB without requiring an API. |
| Reranker | `BAAI/bge-reranker-v2-m3` | Closes the recall–precision gap that dense retrieval alone can't. Cross-encoder, slow on full corpus but cheap on top-50. |
| Vector store | Qdrant | Fast filtered search, payload filtering for metadata (paper year, ticker, filing date), trivial Docker deployment. |
| Sparse retrieval | `rank_bm25` | Catches exact-term matches that dense embeddings miss (ticker symbols, factor names like "BAB", legal boilerplate). |
| Fusion | Reciprocal Rank Fusion (k=60) | Hyperparameter-light, robust across query types. Cormack et al. 2009. |
| Agent orchestration | LangGraph | Explicit state machine instead of hidden ReAct loop — easier to test, observe, and bound execution. |
| Evaluation | RAGAS + custom golden set | Faithfulness, answer relevancy, context precision/recall. Plus a domain-specific golden set scored with LLM-as-judge. |
| Observability | Langfuse (self-hosted) | Trace-level visibility per request: token usage, retrieval candidates, tool calls, latency. |
| API / UI | FastAPI + Streamlit | FastAPI for proper service contract. Streamlit for a demo UI a recruiter can click through. |

---

## Evaluation

The eval pipeline is the part that distinguishes this from yet-another
chat-with-PDF demo.

**Three layers:**

1. **Retrieval metrics** (no LLM-as-judge): Recall@k, MRR, nDCG against a
   labelled relevance set. Run with `make eval-retrieval`.
2. **RAGAS metrics** on end-to-end answers:
   - *Faithfulness* — does the answer follow from the retrieved context?
   - *Answer relevancy* — does it actually address the question?
   - *Context precision* — are the top-ranked chunks actually relevant?
   - *Context recall* — did we retrieve everything needed?
3. **Domain golden set** (`data/golden/qfin_questions.jsonl`) — 30 hand-written
   research questions with expected key claims and required citations, scored
   by `claude-opus-4-7` as judge.

### Measured (BM25-only, on the in-repo demo corpus, n=10 questions)

| Metric | Score |
|---|---|
| Recall@5 | **0.950** |
| MRR | **0.950** |
| nDCG@5 | **0.924** |
| Latency (BM25 search, in-memory) | ~0.2 ms / query |

Reproduce: `python scripts/demo.py --no-llm` → numbers land in
`docs/DEMO_OUTPUT.md`.

### Pending (need `ANTHROPIC_API_KEY` + full corpus ingest)

| Metric | Run |
|---|---|
| Retrieval Recall@10 (hybrid + rerank, larger corpus) | `make eval-retrieval` |
| RAGAS faithfulness / answer relevancy / context precision-recall | `make eval-ragas` |
| Golden-set citation recall | `make eval-golden` |
| Avg latency p50 / p95 | logged in Langfuse |

See [`docs/EVAL.md`](docs/EVAL.md) for methodology and
[`docs/DEMO_OUTPUT.md`](docs/DEMO_OUTPUT.md) for an actual run.

---

## Setup

**Prerequisites:** Docker, Python 3.11+, `uv` ([install](https://docs.astral.sh/uv/)).

```bash
# 1. Clone and enter
git clone <your-fork-url> quant-research-agent
cd quant-research-agent

# 2. Configure secrets
cp .env.example .env
# Edit .env: set ANTHROPIC_API_KEY, FRED_API_KEY, LANGFUSE_*

# 3. Bring up infra (Qdrant + Langfuse + Postgres)
docker compose up -d

# 4. Install Python deps
uv sync

# 5. Ingest a small starter corpus (~30 q-fin papers)
uv run python -m quant_agent.ingestion.pipeline --source arxiv --query "factor investing" --max-papers 30

# 6. Start the API
uv run uvicorn quant_agent.api.main:app --reload --port 8000

# 7. (optional) Streamlit UI
uv run streamlit run ui/app.py
```

**One-shot smoke test:**

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize the evidence for momentum factor in equities since 2000."}'
```

---

## Project layout

```
src/quant_agent/
├── config.py                # Pydantic settings, env loading
├── ingestion/               # Corpus loaders + chunking
│   ├── arxiv_loader.py
│   ├── chunker.py           # Recursive + semantic chunking
│   └── pipeline.py          # CLI entry point
├── retrieval/               # Hybrid retrieval stack
│   ├── embeddings.py        # BGE-M3 wrapper
│   ├── vector_store.py      # Qdrant client
│   ├── bm25_index.py
│   ├── reranker.py          # BGE cross-encoder
│   └── hybrid.py            # RRF fusion + reranking
├── agent/                   # LangGraph agent
│   ├── state.py             # TypedDict graph state
│   ├── prompts.py
│   ├── tools.py             # code_exec, fred_lookup
│   ├── nodes.py             # planner, retriever, synthesizer
│   └── graph.py             # graph compilation
├── eval/                    # RAGAS + golden set scoring
│   ├── run_ragas.py
│   ├── retrieval_metrics.py
│   └── golden_judge.py
├── observability/
│   └── langfuse_client.py   # Trace decorator
└── api/
    └── main.py              # FastAPI app
ui/app.py                    # Streamlit UI
data/golden/                 # Golden eval set (committed)
docs/                        # Architecture, eval methodology
```

---

## Roadmap

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the full breakdown by version
(corpus depth → verification → production engineering → eval depth).

## Project status

Done in v0.1: scaffold, hybrid retrieval, agent, eval pipeline, UI, CI,
scheduler. Current numbers and known limitations live in
[`CHANGELOG.md`](CHANGELOG.md).

---

## License

MIT.
