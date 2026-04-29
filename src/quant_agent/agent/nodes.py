"""LangGraph nodes.

Each node takes the current `AgentState` and returns a partial dict with
its updates. Nodes are functions, not classes, so they're trivially
testable with fixture states.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import structlog

from quant_agent.agent.prompts import (
    PLANNER_SYSTEM,
    PLANNER_USER,
    SYNTHESIZER_SYSTEM,
    SYNTHESIZER_USER,
    VALIDATOR_SYSTEM,
    VALIDATOR_USER,
)
from quant_agent.agent.state import AgentState, Citation
from quant_agent.agent.tools import client_side_tools, run_tool, server_side_tools
from quant_agent.config import get_settings
from quant_agent.retrieval.hybrid import HybridRetriever, RetrievedChunk

logger = structlog.get_logger(__name__)

# A type alias that documents what we expect from the LLM client.
# Kept structural so a fake/mocked client is straightforward to inject in tests.
LLMCaller = Callable[..., Any]


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> dict[str, Any]:
    """LLMs sometimes wrap JSON in fences or add a trailing line. Be tolerant."""
    match = _JSON_BLOCK_RE.search(text)
    if not match:
        raise ValueError(f"no JSON object found in: {text[:200]}...")
    return json.loads(match.group(0))


def make_planner_node(llm: LLMCaller) -> Callable[[AgentState], dict[str, Any]]:
    """Returns a node that decomposes the question into sub-queries."""
    settings = get_settings()

    def node(state: AgentState) -> dict[str, Any]:
        question = state["question"]
        resp = llm(
            model=settings.anthropic_model_fast,
            max_tokens=1024,
            system=PLANNER_SYSTEM,
            messages=[{"role": "user", "content": PLANNER_USER.format(question=question)}],
        )
        raw = _first_text(resp)
        try:
            payload = _extract_json(raw)
            sub_queries = [str(s).strip() for s in payload.get("sub_queries", []) if str(s).strip()]
        except (ValueError, json.JSONDecodeError) as exc:
            logger.warning("planner_parse_failed", error=str(exc), raw=raw[:200])
            sub_queries = [question]

        if not sub_queries:
            sub_queries = [question]

        return {"sub_queries": sub_queries[:4], "sub_query_count": len(sub_queries[:4])}

    return node


# --------------------------------------------------------------------------- #
# Retriever
# --------------------------------------------------------------------------- #


def make_retrieval_node(
    retriever: HybridRetriever,
    *,
    per_query_top_k: int | None = None,
) -> Callable[[AgentState], dict[str, Any]]:
    """Run hybrid retrieval for each sub-query, accumulate, dedupe."""

    def node(state: AgentState) -> dict[str, Any]:
        sub_queries = state.get("sub_queries") or [state["question"]]
        seen: dict[tuple[str, int], RetrievedChunk] = {}
        for sq in sub_queries:
            hits = retriever.retrieve(sq, rerank_top_k=per_query_top_k)
            for h in hits:
                key = (h.chunk.source_id, h.chunk.chunk_index)
                # Keep the best score per chunk across sub-queries
                existing = seen.get(key)
                if existing is None or h.score > existing.score:
                    seen[key] = h
        retrieved = sorted(seen.values(), key=lambda r: r.score, reverse=True)
        return {"retrieved": retrieved, "chunks_seen": len(retrieved)}

    return node


# --------------------------------------------------------------------------- #
# Synthesizer
# --------------------------------------------------------------------------- #


def _format_context(retrieved: list[RetrievedChunk], max_chunks: int = 12) -> str:
    """Render retrieved chunks as numbered passages for the LLM."""
    lines: list[str] = []
    for i, hit in enumerate(retrieved[:max_chunks], start=1):
        title = hit.chunk.metadata.get("title", "")
        head = f"[{i}] (source_id={hit.chunk.source_id}"
        if title:
            head += f", title={title!r}"
        head += ")"
        lines.append(head)
        lines.append(hit.chunk.text.strip())
        lines.append("")
    return "\n".join(lines).strip()


def _build_citations(retrieved: list[RetrievedChunk], answer: str) -> list[Citation]:
    """Extract `[n]` markers from the answer and resolve to citations."""
    used_indices = sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer)})
    citations: list[Citation] = []
    for n in used_indices:
        if 1 <= n <= len(retrieved):
            chunk = retrieved[n - 1].chunk
            citations.append(
                Citation(
                    source_id=chunk.source_id,
                    title=chunk.metadata.get("title", ""),
                    chunk_index=chunk.chunk_index,
                    snippet=chunk.text[:240],
                )
            )
    return citations


def make_synthesis_node(
    llm: LLMCaller,
    *,
    enable_tools: bool = True,
    max_tool_iterations: int = 4,
) -> Callable[[AgentState], dict[str, Any]]:
    """Synthesize the final answer with optional tool use."""
    settings = get_settings()

    def node(state: AgentState) -> dict[str, Any]:
        retrieved: list[RetrievedChunk] = state.get("retrieved") or []
        if not retrieved:
            return {
                "answer": (
                    "The retrieved corpus does not contain passages relevant to "
                    f"this question: {state['question']!r}."
                ),
                "citations": [],
            }

        context = _format_context(retrieved)
        user_msg = SYNTHESIZER_USER.format(question=state["question"], context=context)

        kwargs: dict[str, Any] = {
            "model": settings.anthropic_model_primary,
            "max_tokens": 4096,
            "system": SYNTHESIZER_SYSTEM,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": user_msg}],
        }
        if enable_tools:
            kwargs["tools"] = [*server_side_tools(), *client_side_tools()]

        # Manual tool loop. We could use the SDK tool runner; doing it manually
        # keeps client-side tools (fred_lookup) and server-side tools
        # (code_execution) in one place and makes tracing easier.
        for _ in range(max_tool_iterations):
            resp = llm(**kwargs)
            stop = getattr(resp, "stop_reason", None)
            if stop == "tool_use":
                # Append assistant turn, execute client tools, send results
                kwargs["messages"] = list(kwargs["messages"])
                kwargs["messages"].append({"role": "assistant", "content": resp.content})
                tool_results = []
                for block in resp.content:
                    if getattr(block, "type", None) == "tool_use":
                        result = run_tool(block.name, block.input)
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": result,
                            }
                        )
                if not tool_results:
                    break
                kwargs["messages"].append({"role": "user", "content": tool_results})
                continue
            break
        else:
            logger.warning("synthesis_tool_loop_exhausted")

        answer = _first_text(resp).strip()
        return {"answer": answer, "citations": _build_citations(retrieved, answer)}

    return node


# --------------------------------------------------------------------------- #
# Validator
# --------------------------------------------------------------------------- #


def make_validator_node(llm: LLMCaller) -> Callable[[AgentState], dict[str, Any]]:
    """Check that the answer is grounded in the cited passages."""
    settings = get_settings()

    def node(state: AgentState) -> dict[str, Any]:
        answer = state.get("answer") or ""
        retrieved: list[RetrievedChunk] = state.get("retrieved") or []
        if not answer or not retrieved:
            return {"is_grounded": False, "validation_notes": "no answer or no retrieval"}

        context = _format_context(retrieved)
        resp = llm(
            model=settings.anthropic_model_fast,
            max_tokens=512,
            system=VALIDATOR_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": VALIDATOR_USER.format(
                        question=state["question"], context=context, answer=answer
                    ),
                }
            ],
        )
        raw = _first_text(resp)
        try:
            payload = _extract_json(raw)
            return {
                "is_grounded": bool(payload.get("is_grounded", False)),
                "validation_notes": str(payload.get("notes", "")),
            }
        except (ValueError, json.JSONDecodeError):
            return {"is_grounded": False, "validation_notes": f"validator parse failed: {raw[:120]}"}

    return node


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _first_text(resp: Any) -> str:
    """Extract the first text block from an Anthropic Messages response."""
    content = getattr(resp, "content", []) or []
    for block in content:
        if getattr(block, "type", None) == "text":
            return str(getattr(block, "text", ""))
    return ""
