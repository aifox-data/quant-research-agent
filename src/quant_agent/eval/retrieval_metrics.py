"""Retrieval-only metrics — no LLM needed.

Recall@k, MRR, and nDCG@k against a labeled relevance set.

Input file format (`data/golden/retrieval_eval.jsonl`):

    {"query": "...", "relevant_source_ids": ["arxiv:2401.12345", ...]}

Each example lists the ground-truth source IDs that should appear in the
top-k retrieval. We score retrieval at the source-id level (not chunk
level) since the same paper produces multiple chunks.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from quant_agent.config import get_settings


@dataclass(slots=True)
class EvalExample:
    query: str
    relevant_source_ids: set[str]


def load_eval_set(path: Path) -> list[EvalExample]:
    rows: list[EvalExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            rows.append(
                EvalExample(
                    query=o["query"],
                    relevant_source_ids=set(o["relevant_source_ids"]),
                )
            )
    return rows


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    retrieved_top = set(retrieved_ids[:k])
    return len(retrieved_top & relevant_ids) / len(relevant_ids)


def mean_reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for i, sid in enumerate(retrieved_ids, start=1):
        if sid in relevant_ids:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    dcg = 0.0
    for i, sid in enumerate(retrieved_ids[:k], start=1):
        if sid in relevant_ids:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(examples: Iterable[EvalExample], retrieve_fn: object, *, k: int = 10) -> dict[str, float]:
    """Run retrieval for each example and report aggregate metrics.

    `retrieve_fn(query) -> list[source_id]` — we keep this decoupled so the
    eval module doesn't depend on the full HybridRetriever wiring.
    """
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    for ex in examples:
        ranked_ids = retrieve_fn(ex.query)  # type: ignore[operator]
        recalls.append(recall_at_k(ranked_ids, ex.relevant_source_ids, k))
        mrrs.append(mean_reciprocal_rank(ranked_ids, ex.relevant_source_ids))
        ndcgs.append(ndcg_at_k(ranked_ids, ex.relevant_source_ids, k))

    n = len(recalls) or 1
    return {
        f"recall@{k}": sum(recalls) / n,
        "mrr": sum(mrrs) / n,
        f"ndcg@{k}": sum(ndcgs) / n,
        "n_examples": float(len(recalls)),
    }


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    p = argparse.ArgumentParser()
    p.add_argument(
        "--eval-set",
        type=Path,
        default=get_settings().data_dir / "golden" / "retrieval_eval.jsonl",
    )
    p.add_argument("--k", type=int, default=10)
    args = p.parse_args(argv)

    if not args.eval_set.exists():
        print(f"No eval set at {args.eval_set} — write one first.", file=sys.stderr)
        return 1

    from quant_agent.eval._retriever_factory import build_retriever_for_eval

    retriever = build_retriever_for_eval()

    def retrieve_fn(q: str) -> list[str]:
        hits = retriever.retrieve(q, rerank_top_k=args.k)
        return [h.chunk.source_id for h in hits]

    metrics = evaluate(load_eval_set(args.eval_set), retrieve_fn, k=args.k)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
