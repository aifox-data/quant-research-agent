"""Tests for individual agent nodes, exercising the full LangGraph end-to-end
with a fake LLM and a fake retriever.

The point is to verify the *control flow* — that the planner output drives
retrieval, the synthesizer sees the retrieved chunks, citations are extracted,
and the validator runs — without any network calls.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pytest

from quant_agent.agent.graph import build_graph
from quant_agent.ingestion.chunker import Chunk
from quant_agent.retrieval.hybrid import HybridRetriever, RetrievedChunk


# --------------------------------------------------------------------------- #
# Doubles
# --------------------------------------------------------------------------- #


@dataclass
class _FakeBlock:
    type: str
    text: str = ""


@dataclass
class _FakeResp:
    content: list[_FakeBlock]
    stop_reason: str = "end_turn"


def make_fake_llm(answers_by_system_prefix: dict[str, str]) -> object:
    """Returns a callable matching `client.messages.create`.

    Dispatches on the system prompt prefix to pick the canned answer.
    """

    def call(**kwargs: Any) -> _FakeResp:
        system = kwargs.get("system") or ""
        for key, body in answers_by_system_prefix.items():
            if system.startswith(key):
                return _FakeResp(content=[_FakeBlock(type="text", text=body)])
        return _FakeResp(content=[_FakeBlock(type="text", text="(no fixture)")])

    return call


class _FakeRetriever(HybridRetriever):
    """Bypasses the real `__init__` so we don't need a populated BM25Index."""

    def __init__(self, chunks: list[Chunk]) -> None:  # noqa: D401, ANN401
        self._chunks = chunks

    def retrieve(self, query: str, **_: Any) -> list[RetrievedChunk]:  # type: ignore[override]
        return [
            RetrievedChunk(
                chunk=c, score=1.0 / (i + 1), bm25_rank=i + 1, dense_rank=None, rerank_score=None
            )
            for i, c in enumerate(self._chunks)
        ]


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


@pytest.fixture
def chunks() -> list[Chunk]:
    return [
        Chunk(
            text="Frazzini and Pedersen (2014) introduce the BAB factor.",
            source_id="arxiv:bab.1",
            chunk_index=0,
            char_start=0,
            char_end=60,
            metadata={"title": "Betting Against Beta"},
        ),
        Chunk(
            text="The BAB factor goes long low-beta and short high-beta.",
            source_id="arxiv:bab.1",
            chunk_index=1,
            char_start=60,
            char_end=120,
            metadata={"title": "Betting Against Beta"},
        ),
    ]


def test_full_graph_runs_end_to_end(chunks: list[Chunk]) -> None:
    fake_llm = make_fake_llm(
        {
            "You are a senior quantitative-finance research planner": json.dumps(
                {"sub_queries": ["BAB factor methodology", "BAB performance after 2010"]}
            ),
            "You are a quantitative-finance research analyst": (
                "The BAB factor [1] goes long low-beta and short high-beta [2]."
            ),
            "You are a fact-checker": json.dumps({"is_grounded": True, "notes": "ok"}),
        }
    )
    retriever = _FakeRetriever(chunks)
    agent = build_graph(llm=fake_llm, retriever=retriever, enable_tools=False)

    final = agent.invoke({"question": "What is the BAB factor?"})

    assert final["sub_queries"] == ["BAB factor methodology", "BAB performance after 2010"]
    assert final["chunks_seen"] >= 2
    assert "BAB" in final["answer"]
    assert len(final["citations"]) == 2
    assert final["citations"][0]["source_id"] == "arxiv:bab.1"
    assert final["is_grounded"] is True


def test_planner_falls_back_to_question_when_llm_returns_garbage(chunks: list[Chunk]) -> None:
    fake_llm = make_fake_llm(
        {
            "You are a senior quantitative-finance research planner": "not even close to JSON",
            "You are a quantitative-finance research analyst": "Stub answer.",
            "You are a fact-checker": json.dumps({"is_grounded": False, "notes": "stub"}),
        }
    )
    agent = build_graph(llm=fake_llm, retriever=_FakeRetriever(chunks), enable_tools=False)
    final = agent.invoke({"question": "Q"})
    assert final["sub_queries"] == ["Q"]


def test_synthesizer_short_circuits_on_no_retrieval() -> None:
    fake_llm = make_fake_llm(
        {
            "You are a senior quantitative-finance research planner": json.dumps(
                {"sub_queries": ["x"]}
            ),
            "You are a fact-checker": json.dumps({"is_grounded": False, "notes": "no answer"}),
        }
    )
    agent = build_graph(llm=fake_llm, retriever=_FakeRetriever([]), enable_tools=False)
    final = agent.invoke({"question": "Empty corpus question"})
    assert "does not contain" in final["answer"]
    assert final["citations"] == []
