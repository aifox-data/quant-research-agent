"""Build a `HybridRetriever` from the persisted corpus.

Used by the eval modules so they don't reach into the API or pipeline modules.
Reads chunks from `data/bm25_corpus.jsonl` (written by the ingestion pipeline)
and reconnects to the live Qdrant collection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quant_agent.config import get_settings
from quant_agent.ingestion.chunker import Chunk
from quant_agent.retrieval.bm25_index import BM25Index
from quant_agent.retrieval.hybrid import HybridRetriever


def _load_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            chunks.append(
                Chunk(
                    text=o["text"],
                    source_id=o["source_id"],
                    chunk_index=o["chunk_index"],
                    char_start=o["char_start"],
                    char_end=o["char_end"],
                    metadata=o.get("metadata", {}),
                )
            )
    return chunks


def build_retriever_for_eval(*, with_dense: bool = True, with_rerank: bool = True) -> HybridRetriever:
    settings = get_settings()
    chunks = _load_chunks(settings.data_dir / "bm25_corpus.jsonl")
    bm25 = BM25Index(chunks)

    dense = None
    embed_query = None
    if with_dense:
        from quant_agent.retrieval.embeddings import get_embedder
        from quant_agent.retrieval.vector_store import QdrantStore

        embedder = get_embedder()
        dense = QdrantStore(vector_size=embedder.dim)
        embed_query = embedder.embed_query

    reranker = None
    if with_rerank:
        from quant_agent.retrieval.reranker import get_reranker

        reranker = get_reranker()

    return HybridRetriever(bm25=bm25, dense=dense, reranker=reranker, embed_query=embed_query)


def build_agent_for_eval(client: Any) -> Any:
    """Build the compiled LangGraph agent for end-to-end eval runs."""
    from quant_agent.agent.graph import build_graph

    retriever = build_retriever_for_eval()
    return build_graph(llm=client.messages.create, retriever=retriever)
