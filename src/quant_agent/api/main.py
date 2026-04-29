"""FastAPI service.

POST /research  →  ResearchRequest      →  ResearchResponse
GET  /health    →  liveness
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import anthropic
import structlog
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from quant_agent.agent.graph import build_graph
from quant_agent.config import get_settings
from quant_agent.eval._retriever_factory import build_retriever_for_eval
from quant_agent.observability.langfuse_client import trace

logger = structlog.get_logger(__name__)


# --------------------------------------------------------------------------- #
# Request / response models
# --------------------------------------------------------------------------- #


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=4, max_length=2000)
    enable_tools: bool = True


class CitationOut(BaseModel):
    source_id: str
    title: str
    chunk_index: int
    snippet: str


class ResearchResponse(BaseModel):
    trace_id: str
    question: str
    answer: str
    citations: list[CitationOut]
    sub_queries: list[str]
    chunks_seen: int
    is_grounded: bool
    validation_notes: str
    elapsed_seconds: float


# --------------------------------------------------------------------------- #
# Lifespan: build agent once at startup
# --------------------------------------------------------------------------- #


@asynccontextmanager
async def lifespan(app: FastAPI) -> Any:
    settings = get_settings()
    if not settings.anthropic_api_key:
        logger.warning("api_starting_without_anthropic_key")
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key or None)
    retriever = build_retriever_for_eval()
    app.state.client = client
    app.state.retriever = retriever
    app.state.agent = build_graph(llm=client.messages.create, retriever=retriever)
    logger.info("api_ready")
    yield


app = FastAPI(title="Quantitative Research Agent", version="0.1.0", lifespan=lifespan)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/research", response_model=ResearchResponse)
async def research(req: ResearchRequest) -> ResearchResponse:
    started = time.perf_counter()
    trace_id = uuid.uuid4().hex

    log = logger.bind(trace_id=trace_id, question=req.question)
    log.info("research_request_received")

    if not hasattr(app.state, "agent"):  # pragma: no cover
        raise HTTPException(status_code=503, detail="agent not initialized")

    tr = trace(name="research", trace_id=trace_id, question=req.question)
    try:
        result = app.state.agent.invoke(
            {"question": req.question, "trace_id": trace_id},
        )
    except Exception as exc:  # pragma: no cover - surfaced to caller
        log.exception("agent_invoke_failed")
        raise HTTPException(status_code=500, detail=f"agent error: {exc}") from exc
    finally:
        if hasattr(tr, "end"):
            tr.end()

    elapsed = time.perf_counter() - started
    citations = [
        CitationOut(
            source_id=c["source_id"],
            title=c["title"],
            chunk_index=c["chunk_index"],
            snippet=c["snippet"],
        )
        for c in result.get("citations", [])
    ]
    return ResearchResponse(
        trace_id=trace_id,
        question=req.question,
        answer=result.get("answer", ""),
        citations=citations,
        sub_queries=result.get("sub_queries", []),
        chunks_seen=int(result.get("chunks_seen", 0)),
        is_grounded=bool(result.get("is_grounded", False)),
        validation_notes=str(result.get("validation_notes", "")),
        elapsed_seconds=round(elapsed, 3),
    )
