"""End-to-end demo against the built-in q-fin corpus.

Runs three layers progressively, depending on what's available locally:

  1. Always: BM25 retrieval over the in-memory demo corpus.
  2. If `ANTHROPIC_API_KEY` is set: full agent (planner → retrieval →
     synthesizer → validator) producing a cited answer.
  3. If `--full` is passed and the heavy ML deps are installed: dense
     retrieval (BGE-M3) + cross-encoder rerank.

This is the smoke test the README points at. It's also the safest way to
prove the system works without standing up Docker/Qdrant.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quant_agent.eval.retrieval_metrics import (  # noqa: E402
    evaluate as eval_retrieval,
    load_eval_set,
)
from quant_agent.ingestion.chunker import chunk_text  # noqa: E402
from quant_agent.retrieval.bm25_index import BM25Index  # noqa: E402

DEMO_CORPUS = PROJECT_ROOT / "data" / "golden" / "demo_corpus.jsonl"
DEMO_QUESTIONS = [
    "Explain the betting-against-beta (BAB) factor and the mechanism Frazzini and Pedersen propose for it.",
    "How does the Fama-French five-factor model differ from the three-factor model, and what factor becomes redundant?",
    "What multiple-testing concern do Harvey, Liu, and Zhu raise about cross-sectional factor research, and what threshold do they propose?",
]


# --------------------------------------------------------------------------- #
# Corpus loading
# --------------------------------------------------------------------------- #


def load_corpus(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def chunkify(rows: Iterable[dict[str, str]]) -> list:
    chunks = []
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
    return chunks


# --------------------------------------------------------------------------- #
# Layer 1: BM25 retrieval
# --------------------------------------------------------------------------- #


def show_retrieval(bm25: BM25Index, query: str, top_k: int = 3, *, out: list[str]) -> None:
    out.append(f"\n## Query: {query}\n")
    hits = bm25.search(query, top_k=top_k)
    if not hits:
        out.append("(no BM25 hits)")
        return
    for i, hit in enumerate(hits, start=1):
        title = hit.chunk.metadata.get("title", "")
        out.append(f"**[{i}]** `{hit.chunk.source_id}`  *{title}*  (BM25 score: {hit.score:.2f})")
        out.append("")
        out.append("> " + hit.chunk.text[:300].replace("\n", " ") + ("..." if len(hit.chunk.text) > 300 else ""))
        out.append("")


# --------------------------------------------------------------------------- #
# Layer 1.5: retrieval metrics
# --------------------------------------------------------------------------- #


def show_retrieval_metrics(bm25: BM25Index, *, out: list[str]) -> None:
    eval_path = PROJECT_ROOT / "data" / "golden" / "retrieval_eval.jsonl"
    if not eval_path.exists():
        return
    examples = load_eval_set(eval_path)

    def retrieve_fn(q: str) -> list[str]:
        return [h.chunk.source_id for h in bm25.search(q, top_k=10)]

    metrics = eval_retrieval(examples, retrieve_fn, k=5)
    out.append("\n## Retrieval metrics (BM25 only, on golden eval set)\n")
    out.append("| metric | value |")
    out.append("| --- | --- |")
    for k, v in metrics.items():
        out.append(f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |")
    out.append("")


# --------------------------------------------------------------------------- #
# Layer 2: full agent with Anthropic API
# --------------------------------------------------------------------------- #


def run_full_agent(question: str, chunks: list, *, out: list[str]) -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        out.append("\n_(Skipping full-agent run: no `ANTHROPIC_API_KEY` set.)_\n")
        return

    try:
        import anthropic

        from quant_agent.agent.graph import build_graph
        from quant_agent.retrieval.hybrid import HybridRetriever
    except ImportError as exc:
        out.append(f"\n_(Skipping full-agent run: missing dep — {exc})_\n")
        return

    bm25 = BM25Index(chunks)
    retriever = HybridRetriever(bm25=bm25, dense=None, reranker=None, embed_query=None)
    client = anthropic.Anthropic()
    agent = build_graph(llm=client.messages.create, retriever=retriever, enable_tools=False)

    out.append(f"\n## Full-agent run: {question}\n")
    started = perf_counter()
    try:
        final = agent.invoke({"question": question})
    except Exception as exc:  # pragma: no cover - demo-only path
        out.append(f"_Agent invocation failed: {exc}_")
        return
    elapsed = perf_counter() - started

    out.append(f"**Sub-queries** ({len(final.get('sub_queries', []))}):")
    for sq in final.get("sub_queries", []):
        out.append(f"- {sq}")
    out.append("")
    out.append(f"**Chunks retrieved**: {final.get('chunks_seen', 0)}")
    out.append(f"**Latency**: {elapsed:.2f}s")
    out.append(f"**Grounded?**: {'yes' if final.get('is_grounded') else 'no'}  —  {final.get('validation_notes', '')}")
    out.append("")
    out.append("**Answer:**")
    out.append("")
    out.append(final.get("answer", ""))
    out.append("")
    out.append("**Citations:**")
    for i, c in enumerate(final.get("citations", []), start=1):
        out.append(f"- [{i}] `{c['source_id']}` — *{c['title']}*")
    out.append("")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end demo.")
    parser.add_argument("--no-llm", action="store_true", help="Skip the LLM-backed agent run.")
    parser.add_argument(
        "--question",
        action="append",
        default=None,
        help="Question to ask. May be given multiple times.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "docs" / "DEMO_OUTPUT.md",
        help="Where to write the captured demo output.",
    )
    args = parser.parse_args(argv)

    questions = args.question or DEMO_QUESTIONS

    print("Loading corpus...")
    rows = load_corpus(DEMO_CORPUS)
    print(f"  {len(rows)} papers")

    print("Chunking...")
    chunks = chunkify(rows)
    print(f"  {len(chunks)} chunks")

    print("Building BM25 index...")
    bm25 = BM25Index(chunks)

    md: list[str] = []
    md.append("# Demo Output")
    md.append("")
    md.append(f"_Captured by `scripts/demo.py` over {len(rows)} papers / {len(chunks)} chunks._")
    md.append("")

    md.append("# Layer 1 — Hybrid retrieval (BM25 only in this demo)")
    for q in questions:
        show_retrieval(bm25, q, top_k=3, out=md)

    show_retrieval_metrics(bm25, out=md)

    if not args.no_llm:
        md.append("\n# Layer 2 — Full agent (planner → retrieval → synthesis → validation)")
        for q in questions[:1]:  # one full run is enough for a demo
            run_full_agent(q, chunks, out=md)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote {args.out}")
    print("\n" + "=" * 80)
    print("Demo complete.")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
