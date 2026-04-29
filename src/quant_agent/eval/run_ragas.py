"""RAGAS evaluation: faithfulness, answer relevancy, context precision/recall.

Runs the agent over a JSONL of (question, ground_truth) pairs, captures the
retrieved contexts and final answer, and pipes them to RAGAS.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from quant_agent.config import get_settings


def _load_dataset(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset",
        type=Path,
        default=get_settings().data_dir / "golden" / "ragas_eval.jsonl",
    )
    args = p.parse_args(argv)

    if not args.dataset.exists():
        print(f"No dataset at {args.dataset}", file=sys.stderr)
        return 1

    import anthropic

    from quant_agent.eval._retriever_factory import build_agent_for_eval

    client = anthropic.Anthropic()
    agent = build_agent_for_eval(client)

    questions: list[str] = []
    ground_truths: list[str] = []
    answers: list[str] = []
    contexts: list[list[str]] = []

    for row in _load_dataset(args.dataset):
        q = row["question"]
        gt = row.get("ground_truth", "")
        result = agent.invoke({"question": q})
        questions.append(q)
        ground_truths.append(gt)
        answers.append(result.get("answer", ""))
        ctx_chunks = result.get("retrieved", []) or []
        contexts.append([rc.chunk.text for rc in ctx_chunks[:8]])

    # Lazy import RAGAS so the module loads without it for unit tests.
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    ds = Dataset.from_dict(
        {
            "question": questions,
            "ground_truth": ground_truths,
            "answer": answers,
            "contexts": contexts,
        }
    )
    metrics_result = evaluate(
        ds,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    print(json.dumps(dict(metrics_result), indent=2, default=float))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
