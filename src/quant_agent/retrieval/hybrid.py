"""Hybrid retrieval: BM25 + dense → RRF → cross-encoder rerank.

Reciprocal Rank Fusion (RRF) — Cormack, Clarke & Büttcher 2009 —
combines ranked lists without needing per-list score calibration:

    RRF_score(d) = sum_i  1 / (k + rank_i(d))

`k=60` is the original paper's default and remains the field standard.
RRF is robust because it depends only on rank ordering, so wildly
different score scales (BM25 unbounded, cosine in [-1, 1]) don't break
the fusion.
"""

from __future__ import annotations

from dataclasses import dataclass

from quant_agent.config import get_settings
from quant_agent.ingestion.chunker import Chunk
from quant_agent.retrieval.bm25_index import BM25Index
from quant_agent.retrieval.bm25_index import ScoredChunk as BM25Hit
from quant_agent.retrieval.reranker import Reranker
from quant_agent.retrieval.vector_store import QdrantStore
from quant_agent.retrieval.vector_store import ScoredChunk as DenseHit


@dataclass(slots=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None
    rerank_score: float | None


def _chunk_key(c: Chunk) -> tuple[str, int]:
    return (c.source_id, c.chunk_index)


def reciprocal_rank_fusion(
    bm25_hits: list[BM25Hit],
    dense_hits: list[DenseHit],
    *,
    k: int = 60,
) -> list[RetrievedChunk]:
    """Fuse two ranked lists using RRF. Returns a deduplicated, RRF-sorted list."""
    table: dict[tuple[str, int], RetrievedChunk] = {}

    for rank, hit in enumerate(bm25_hits, start=1):
        key = _chunk_key(hit.chunk)
        contribution = 1.0 / (k + rank)
        existing = table.get(key)
        if existing is None:
            table[key] = RetrievedChunk(
                chunk=hit.chunk,
                score=contribution,
                bm25_rank=rank,
                dense_rank=None,
                rerank_score=None,
            )
        else:
            table[key] = RetrievedChunk(
                chunk=existing.chunk,
                score=existing.score + contribution,
                bm25_rank=rank,
                dense_rank=existing.dense_rank,
                rerank_score=existing.rerank_score,
            )

    for rank, hit in enumerate(dense_hits, start=1):
        key = _chunk_key(hit.chunk)
        contribution = 1.0 / (k + rank)
        existing = table.get(key)
        if existing is None:
            table[key] = RetrievedChunk(
                chunk=hit.chunk,
                score=contribution,
                bm25_rank=None,
                dense_rank=rank,
                rerank_score=None,
            )
        else:
            table[key] = RetrievedChunk(
                chunk=existing.chunk,
                score=existing.score + contribution,
                bm25_rank=existing.bm25_rank,
                dense_rank=rank,
                rerank_score=existing.rerank_score,
            )

    return sorted(table.values(), key=lambda r: r.score, reverse=True)


class HybridRetriever:
    """Wires BM25 + Qdrant + reranker together."""

    def __init__(
        self,
        bm25: BM25Index,
        dense: QdrantStore | None,
        reranker: Reranker | None,
        embed_query: object | None = None,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker
        # Callable: str -> np.ndarray. Decoupled from embedder class for testability.
        self.embed_query = embed_query

    def retrieve(
        self,
        query: str,
        *,
        bm25_top_k: int | None = None,
        dense_top_k: int | None = None,
        rerank_top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        s = get_settings()
        bm25_k = bm25_top_k or s.bm25_top_k
        dense_k = dense_top_k or s.dense_top_k
        rerank_k = rerank_top_k or s.rerank_top_k

        bm25_hits = self.bm25.search(query, top_k=bm25_k)
        dense_hits: list[DenseHit] = []
        if self.dense is not None and self.embed_query is not None:
            qvec = self.embed_query(query)  # type: ignore[operator]
            dense_hits = self.dense.search(qvec, top_k=dense_k)

        fused = reciprocal_rank_fusion(bm25_hits, dense_hits, k=s.rrf_k)

        # Reranker stage — only on top RERANK_INPUT_K candidates (heuristic: 5x rerank_k)
        rerank_input_k = max(rerank_k * 5, 25)
        head = fused[:rerank_input_k]

        if self.reranker is not None and head:
            reranked = self.reranker.rerank(query, [r.chunk for r in head], top_k=rerank_k)
            out: list[RetrievedChunk] = []
            head_by_key = {_chunk_key(r.chunk): r for r in head}
            for chunk, score in reranked:
                base = head_by_key[_chunk_key(chunk)]
                out.append(
                    RetrievedChunk(
                        chunk=base.chunk,
                        score=base.score,
                        bm25_rank=base.bm25_rank,
                        dense_rank=base.dense_rank,
                        rerank_score=float(score),
                    )
                )
            return out

        return fused[:rerank_k]
