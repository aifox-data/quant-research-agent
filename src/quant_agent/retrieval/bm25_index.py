"""BM25 sparse retrieval. In-memory `rank_bm25` for simplicity.

Suitable for ≤1M chunks. Above that, move to a server-side sparse index
(Qdrant native sparse vectors, Elasticsearch, or Vespa).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from quant_agent.ingestion.chunker import Chunk

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer.

    Deliberately simple — preserves things BM25 should match exactly:
    tickers (`SPY`), factor names (`HML`, `BAB`), section refs (`13F`).
    Stemming was considered and skipped: in q-fin text it conflates terms
    that should stay distinct (`returns` vs `return`).
    """
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass(slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float


class BM25Index:
    """Wraps `rank_bm25.BM25Okapi` with our `Chunk` type."""

    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("BM25Index requires at least one chunk")
        self._chunks = chunks
        self._tokenized = [tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized)

    def __len__(self) -> int:
        return len(self._chunks)

    def search(self, query: str, top_k: int = 50) -> list[ScoredChunk]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        # argsort descending; only return non-zero matches to avoid noise
        ranked = sorted(
            ((i, s) for i, s in enumerate(scores) if s > 0),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]
        return [ScoredChunk(chunk=self._chunks[i], score=float(s)) for i, s in ranked]
