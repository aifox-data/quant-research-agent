"""Reciprocal Rank Fusion correctness tests."""

from __future__ import annotations

from quant_agent.ingestion.chunker import Chunk
from quant_agent.retrieval.bm25_index import ScoredChunk as BM25Hit
from quant_agent.retrieval.hybrid import reciprocal_rank_fusion
from quant_agent.retrieval.vector_store import ScoredChunk as DenseHit


def _chunk(source_id: str, idx: int = 0) -> Chunk:
    return Chunk(
        text=f"text {source_id}",
        source_id=source_id,
        chunk_index=idx,
        char_start=0,
        char_end=10,
        metadata={},
    )


def test_rrf_ranks_chunks_appearing_in_both_lists_first() -> None:
    a, b, c = _chunk("A"), _chunk("B"), _chunk("C")
    # 'A' is rank 1 in both lists -> highest RRF score
    bm25 = [BM25Hit(chunk=a, score=10.0), BM25Hit(chunk=b, score=5.0)]
    dense = [DenseHit(chunk=a, score=0.9), DenseHit(chunk=c, score=0.8)]
    fused = reciprocal_rank_fusion(bm25, dense, k=60)
    assert fused[0].chunk.source_id == "A"
    assert fused[0].bm25_rank == 1
    assert fused[0].dense_rank == 1


def test_rrf_dedupes_chunks_by_source_id_and_index() -> None:
    a, a_dup = _chunk("A", idx=0), _chunk("A", idx=0)  # same key
    b = _chunk("B", idx=0)
    fused = reciprocal_rank_fusion(
        [BM25Hit(chunk=a, score=1.0), BM25Hit(chunk=b, score=0.5)],
        [DenseHit(chunk=a_dup, score=0.99)],
    )
    keys = [(r.chunk.source_id, r.chunk.chunk_index) for r in fused]
    assert ("A", 0) in keys
    assert keys.count(("A", 0)) == 1


def test_rrf_score_formula_is_correct() -> None:
    a = _chunk("A")
    fused = reciprocal_rank_fusion(
        [BM25Hit(chunk=a, score=1.0)],
        [DenseHit(chunk=a, score=0.5)],
        k=60,
    )
    assert len(fused) == 1
    expected = 1.0 / (60 + 1) + 1.0 / (60 + 1)
    assert abs(fused[0].score - expected) < 1e-9


def test_rrf_handles_empty_lists() -> None:
    assert reciprocal_rank_fusion([], []) == []
