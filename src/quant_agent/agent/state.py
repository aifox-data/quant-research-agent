"""LangGraph state definitions.

The state is the single source of truth as the graph executes. We use a
TypedDict so each node returns a partial state dict and LangGraph merges
it (via the configured reducers) into the running state.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from quant_agent.retrieval.hybrid import RetrievedChunk


class Citation(TypedDict):
    source_id: str
    title: str
    chunk_index: int
    snippet: str


class AgentState(TypedDict, total=False):
    """The running state for one research request."""

    # Input
    question: str

    # Planner output
    sub_queries: list[str]

    # Retrieval output: per-sub-query, then accumulated unique
    retrieved: Annotated[list[RetrievedChunk], operator.add]

    # Synthesis output
    answer: str
    citations: list[Citation]

    # Validation
    validation_notes: str
    is_grounded: bool

    # Metadata for the response envelope
    trace_id: str
    sub_query_count: int
    chunks_seen: int
