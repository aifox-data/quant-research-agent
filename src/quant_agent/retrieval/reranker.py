"""Cross-encoder reranker (BGE reranker v2 m3).

Cross-encoders score (query, passage) jointly; bi-encoders score them
separately and compare. The cross-encoder is more accurate but quadratic
in candidates × query, so we run it only on the top-N output of hybrid
retrieval.
"""

from __future__ import annotations

from functools import lru_cache

from quant_agent.config import get_settings
from quant_agent.ingestion.chunker import Chunk


class Reranker:
    """Lazy-loaded cross-encoder wrapper."""

    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        self.model_name = model_name or get_settings().reranker_model
        self._device = device
        self._model: object | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from FlagEmbedding import FlagReranker

        self._model = FlagReranker(self.model_name, use_fp16=False)

    def rerank(
        self,
        query: str,
        candidates: list[Chunk],
        top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        if not candidates:
            return []
        self._load()
        assert self._model is not None
        pairs = [(query, c.text) for c in candidates]
        scores = self._model.compute_score(pairs, normalize=True)  # type: ignore[attr-defined]
        # Single-pair edge case
        if isinstance(scores, float):
            scores = [scores]
        zipped = sorted(zip(candidates, scores, strict=True), key=lambda x: x[1], reverse=True)
        return zipped[: top_k or len(zipped)]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()
