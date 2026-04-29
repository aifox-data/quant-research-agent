from __future__ import annotations

import pytest

from quant_agent.ingestion.chunker import Chunk
from quant_agent.retrieval.bm25_index import BM25Index, tokenize


def _chunk(text: str, source_id: str, idx: int = 0) -> Chunk:
    return Chunk(
        text=text,
        source_id=source_id,
        chunk_index=idx,
        char_start=0,
        char_end=len(text),
        metadata={},
    )


def test_tokenize_preserves_alphanumeric_terms() -> None:
    toks = tokenize("The BAB factor uses 5-year returns of HML and SMB.")
    assert "bab" in toks
    assert "hml" in toks
    assert "smb" in toks
    # Punctuation and casing dropped
    assert "." not in toks
    assert "BAB" not in toks


def test_bm25_finds_exact_term_matches() -> None:
    chunks = [
        _chunk("Momentum factor in equities", "doc1", 0),
        _chunk("Betting against beta is the BAB factor of Frazzini", "doc2", 0),
        _chunk("Value premium in international markets", "doc3", 0),
    ]
    index = BM25Index(chunks)
    hits = index.search("BAB factor", top_k=3)
    assert hits[0].chunk.source_id == "doc2"
    assert hits[0].score > 0


def test_bm25_returns_no_results_for_off_corpus_query() -> None:
    chunks = [_chunk("Momentum factor in equities", "doc1", 0)]
    index = BM25Index(chunks)
    hits = index.search("xyzqxyzq", top_k=10)
    assert hits == []


def test_bm25_empty_corpus_raises() -> None:
    with pytest.raises(ValueError):
        BM25Index([])


def test_bm25_respects_top_k() -> None:
    chunks = [_chunk(f"factor {i} discussion of momentum", f"d{i}", 0) for i in range(20)]
    index = BM25Index(chunks)
    hits = index.search("momentum", top_k=5)
    assert len(hits) == 5
