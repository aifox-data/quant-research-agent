# Architecture

Design notes, trade-offs considered, and explicit non-goals.

## System diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              Client layer                                │
│  ┌─────────────────┐                              ┌─────────────────┐   │
│  │  Streamlit UI   │                              │  curl / SDK     │   │
│  └────────┬────────┘                              └────────┬────────┘   │
└───────────┼────────────────────────────────────────────────┼────────────┘
            │                                                 │
            └──────────────────────┬──────────────────────────┘
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           FastAPI service                                │
│                  POST /research  →  ResearchRequest                      │
│                                  ←  ResearchResponse                     │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       LangGraph agent (StateGraph)                       │
│                                                                          │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐         │
│   │ planner  │───▶│ retrieve │───▶│ synthesis│───▶│ validate │         │
│   └──────────┘    └────┬─────┘    └────┬─────┘    └────┬─────┘         │
│                        │               │               │                │
│                        ▼               ▼               ▼                │
│   ┌──────────────────────────────────────────────────────────────┐     │
│   │             AgentState (TypedDict, immutable updates)         │     │
│   └──────────────────────────────────────────────────────────────┘     │
└──────┬─────────────────────┬──────────────────────────┬─────────────────┘
       │                     │                          │
       ▼                     ▼                          ▼
┌─────────────┐    ┌──────────────────┐      ┌─────────────────────┐
│ Anthropic   │    │  Hybrid retrieval │      │  Tools              │
│ Messages    │    │  ┌─────────────┐  │      │  ┌────────────────┐ │
│ API         │    │  │ BM25        │  │      │  │ code_execution │ │
│             │    │  │ + Dense     │  │      │  │ (server-side)  │ │
│ adaptive    │    │  │ + RRF       │  │      │  └────────────────┘ │
│ thinking,   │    │  │ + Rerank    │  │      │  ┌────────────────┐ │
│ Sonnet 4.6  │    │  └─────────────┘  │      │  │ fred_lookup    │ │
│ for cheap   │    │                   │      │  │ (FRED API)     │ │
│ subtasks    │    │  ┌─────────────┐  │      │  └────────────────┘ │
│             │    │  │ Qdrant      │  │      │                     │
│             │    │  │ (dense)     │  │      │                     │
│             │    │  └─────────────┘  │      │                     │
│             │    │  ┌─────────────┐  │      │                     │
│             │    │  │ rank_bm25   │  │      │                     │
│             │    │  │ (in-mem)    │  │      │                     │
│             │    │  └─────────────┘  │      │                     │
└─────────────┘    └──────────────────┘      └─────────────────────┘
       │                     │                          │
       └─────────────────────┴──────────────────────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │  Langfuse traces     │
                  │  (latency, tokens,   │
                  │  retrieved chunks,   │
                  │  tool calls)         │
                  └──────────────────────┘
```

## Why each piece

### Why LangGraph instead of a plain ReAct loop

A ReAct loop hides control flow inside the LLM. That's fine for chatbots
but bad for a research workflow where you want to:

- bound the number of retrieval calls (cost),
- guarantee the synthesizer always runs after retrieval (correctness),
- inject a validator step (factuality),
- make the trace inspectable in Langfuse.

LangGraph makes the state machine explicit. State is a `TypedDict` with
immutable updates, transitions are functions, and the graph compiles to
something testable. Concrete benefit: `pytest` can drive individual nodes
with fixture state without spinning up the whole agent.

### Why hybrid retrieval (BM25 + dense + rerank)

Each component covers a failure mode of the others:

- **BM25** nails exact-term queries — ticker symbols (`SPY`, `TLT`),
  factor names (`BAB`, `HML`), regulatory references (`§13F`). Dense
  embeddings smooth these into clusters and lose precision.
- **Dense (BGE-M3)** captures semantic similarity — *"betting against
  beta"* → *"low-volatility anomaly"* even when the surface terms differ.
- **RRF (k=60)** fuses the two ranked lists without needing score
  calibration between very different scoring functions. Robust default
  from Cormack, Clarke & Büttcher 2009.
- **Cross-encoder reranker** is the precision boost. Bi-encoder retrieval
  is fast but jointly encodes query and document independently, so it
  misses fine-grained relevance. Cross-encoders score query-document
  pairs jointly — slow on the full corpus, but cheap on top-50.

The empirical pattern in the LLM-RAG literature (e.g., the Microsoft
Azure team's analyses, the BEIR benchmark): hybrid > dense alone, and
rerank > no-rerank, by margins large enough that any production system
should do it.

### Why Qdrant over Pinecone / Weaviate / pgvector

For this scale (≤1M chunks): all of them work. Qdrant chosen because:

1. Self-hosts cleanly in Docker with one volume.
2. Payload filtering is fast and expressive (`filter on year, ticker, source`).
3. Hybrid search APIs (sparse + dense in one call) ship natively if I
   later move BM25 server-side.
4. Rust core is genuinely fast under load.

`pgvector` was the runner-up. If the rest of a production system already
ran Postgres, that's the right call. Standalone, Qdrant has fewer
operational surprises.

### Why BGE-M3

- Open weights, runs locally — no per-token API cost on retrieval, which
  matters because retrieval latency multiplies across sub-queries.
- Multilingual (handy for non-English filings) and supports both dense
  and sparse outputs from a single forward pass.
- Top-tier on MTEB without being so large it's painful on CPU.

`text-embedding-3-large` was considered. Cleaner ergonomics, but locks
the system to a paid API and a 3072-dim space that bloats Qdrant storage.

### Why adaptive thinking on Opus 4.7

The model decides reasoning depth per query — a one-line factor
definition needs no thinking, a multi-source synthesis benefits from
deep reasoning. Manual `budget_tokens` would either underthink hard
queries or burn tokens on easy ones. Adaptive thinking is also the only
supported mode on Opus 4.7 — `budget_tokens` returns 400.

`effort: "high"` set on the synthesizer node; `low` on the planner since
decomposition is straightforward.

### Why a custom golden set on top of RAGAS

RAGAS metrics are domain-agnostic and lean heavily on LLM-as-judge.
That's fine for monitoring, dangerous for ranking systems. The golden
set is 30 hand-curated q-fin questions where I wrote out:

- the factually-correct answer,
- the *required* citations (specific paper IDs),
- forbidden hallucination patterns ("don't claim X without citing Y").

This catches failure modes RAGAS misses — e.g., the model citing a
real paper but for the wrong claim. Scored with Opus-4-7 as judge using
a structured rubric.

## Things explicitly left out

Honest list of things I considered and decided not to build, with reasons:

| Considered | Decided | Why |
|---|---|---|
| Full SEC EDGAR ingestion | Stub | Real implementation needs section-aware chunking and ticker→CIK resolution. Two days of work. Listed as roadmap item rather than half-built. |
| Vector quantization | No | Premature for ≤1M chunks. Would matter at 100M. |
| Multi-tenancy | No | Single-user demo; would compromise simplicity for hypothetical scale. |
| Fine-tuned reranker | No | Off-the-shelf BGE reranker is strong; fine-tuning needs labelled data this project doesn't have. |
| Streaming responses | Partial | Backend supports it; UI doesn't yet. Listed as roadmap. |
| Background ingestion worker | No | CLI-driven for now. Production would need Celery / Arq. |
| LLM router (cheap model first, escalate) | No | Worth doing — listed as roadmap. |

## Performance budget

Approximate, on dev hardware (M2 / 16GB RAM):

| Step | Time | Notes |
|---|---|---|
| Embedding 1 query (BGE-M3) | ~50 ms | CPU; GPU drops to ~5 ms |
| Qdrant search (top-50) | <20 ms | 50K-chunk corpus |
| BM25 search (top-50) | ~30 ms | In-memory `rank_bm25` |
| Cross-encoder rerank (top-50) | ~400 ms | CPU; major bottleneck |
| Anthropic Messages call | 2–8 s | Adaptive thinking varies |
| End-to-end (3 sub-queries) | 8–20 s | Dominated by LLM latency |

The reranker is the tunable knob: dropping `rerank_top_k` from 50 to 25
roughly halves rerank latency at modest recall cost. Configurable via
`config.py`.
