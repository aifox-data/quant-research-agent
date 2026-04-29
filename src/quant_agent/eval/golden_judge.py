"""Domain golden-set scoring.

For each example in `data/golden/qfin_questions.jsonl` (fields: question,
required_claims, required_citations, forbidden_claims), runs the agent
end-to-end and asks Opus 4.7 (LLM-as-judge) whether each required item is
covered and no forbidden item is asserted.

Output: per-example pass/fail JSON + aggregate metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quant_agent.config import get_settings


@dataclass(slots=True)
class GoldenExample:
    question: str
    required_claims: list[str]
    required_citations: list[str]
    forbidden_claims: list[str]


def load_examples(path: Path) -> list[GoldenExample]:
    rows: list[GoldenExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            rows.append(
                GoldenExample(
                    question=o["question"],
                    required_claims=list(o.get("required_claims", [])),
                    required_citations=list(o.get("required_citations", [])),
                    forbidden_claims=list(o.get("forbidden_claims", [])),
                )
            )
    return rows


JUDGE_SYSTEM = """You are a strict evaluator of a quantitative-finance research answer.

You will be given:
- A research question.
- A list of required factual claims that the answer should make.
- A list of required citation source IDs that the answer should reference.
- A list of forbidden claims that the answer must NOT make.
- The candidate answer.

For each item, decide pass / fail with brief justification.

Respond as strict JSON:
{
  "required_claims": [{"claim": "...", "covered": true|false, "note": "..."}],
  "required_citations": [{"source_id": "...", "cited": true|false}],
  "forbidden_claims": [{"claim": "...", "asserted": true|false, "note": "..."}],
  "score": <float in [0, 1]>
}
"""


def _judge_one(client: Any, example: GoldenExample, answer: str) -> dict[str, Any]:
    s = get_settings()
    user = json.dumps(
        {
            "question": example.question,
            "required_claims": example.required_claims,
            "required_citations": example.required_citations,
            "forbidden_claims": example.forbidden_claims,
            "answer": answer,
        },
        ensure_ascii=False,
        indent=2,
    )
    resp = client.messages.create(
        model=s.anthropic_model_primary,
        max_tokens=1024,
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": user}],
    )
    text = ""
    for b in resp.content:
        if getattr(b, "type", None) == "text":
            text = b.text  # type: ignore[attr-defined]
            break
    return _safe_json(text)


def _safe_json(text: str) -> dict[str, Any]:
    """Tolerant JSON extraction."""
    import re

    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {"score": 0.0, "parse_error": text[:200]}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        return {"score": 0.0, "parse_error": str(exc), "raw": text[:200]}


def aggregate(records: list[dict[str, Any]]) -> dict[str, float]:
    if not records:
        return {"n": 0.0, "mean_score": 0.0}
    scores = [float(r.get("score", 0.0)) for r in records]
    return {
        "n": float(len(scores)),
        "mean_score": sum(scores) / len(scores),
    }


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--examples",
        type=Path,
        default=get_settings().data_dir / "golden" / "qfin_questions.jsonl",
    )
    parser.add_argument("--out", type=Path, default=get_settings().data_dir / "golden_results.jsonl")
    args = parser.parse_args(argv)

    if not args.examples.exists():
        print(f"No golden set at {args.examples}", file=sys.stderr)
        return 1

    import anthropic

    from quant_agent.eval._retriever_factory import build_agent_for_eval

    client = anthropic.Anthropic()
    agent = build_agent_for_eval(client)

    examples = load_examples(args.examples)
    out_records: list[dict[str, Any]] = []

    with args.out.open("w", encoding="utf-8") as f:
        for ex in examples:
            final_state = agent.invoke({"question": ex.question})
            answer = final_state.get("answer", "")
            judge_result = _judge_one(client, ex, answer)
            record = {
                "question": ex.question,
                "answer": answer,
                "judge": judge_result,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_records.append(judge_result)
            print(f"  {ex.question[:60]!r:65s}  score={judge_result.get('score', 0.0):.2f}")

    summary = aggregate(out_records)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
