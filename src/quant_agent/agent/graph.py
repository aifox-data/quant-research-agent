"""Compiled LangGraph for the research agent.

Graph shape:

    START → planner → retriever → synthesizer → validator → END

The validator is informational, not corrective: it labels the answer
``is_grounded`` and we surface that in the response. A future iteration
could route back to the synthesizer with a "fix this" message when
``is_grounded`` is false.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from quant_agent.agent.nodes import (
    make_planner_node,
    make_retrieval_node,
    make_synthesis_node,
    make_validator_node,
)
from quant_agent.agent.state import AgentState
from quant_agent.retrieval.hybrid import HybridRetriever


def build_graph(
    *,
    llm: Any,
    retriever: HybridRetriever,
    enable_tools: bool = True,
) -> Any:
    """Compile the agent. `llm` is a callable matching `Anthropic().messages.create`."""
    g: StateGraph = StateGraph(AgentState)

    g.add_node("planner", make_planner_node(llm))
    g.add_node("retriever", make_retrieval_node(retriever))
    g.add_node("synthesizer", make_synthesis_node(llm, enable_tools=enable_tools))
    g.add_node("validator", make_validator_node(llm))

    g.add_edge(START, "planner")
    g.add_edge("planner", "retriever")
    g.add_edge("retriever", "synthesizer")
    g.add_edge("synthesizer", "validator")
    g.add_edge("validator", END)

    return g.compile()
