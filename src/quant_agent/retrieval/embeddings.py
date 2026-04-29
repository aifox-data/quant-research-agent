"""Dense embeddings via BGE-M3.

BGE-M3 produces dense + sparse + ColBERT outputs from one forward pass.
We use the dense output here. The sparse output could replace BM25 for a
denser-still hybrid setup; left as a future improvement.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from quant_agent.config import get_settings


class DenseEmbedder:
    """Lazy-loaded sentence-transformers wrapper.

    Importing sentence-transformers eagerly at module load is expensive
    (Torch, transformers, tokenizers); the lazy load keeps unit-test
    runtime ~instant when no embedding is needed.
    """

    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        self.model_name = model_name or get_settings().embedding_model
        self._device = device
        self._model: object | None = None
        self._dim: int | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        kwargs: dict[str, object] = {}
        if self._device:
            kwargs["device"] = self._device
        self._model = SentenceTransformer(self.model_name, **kwargs)
        # Force a single embedding to surface dim
        sample = self._encode_raw(["dim probe"])
        self._dim = int(sample.shape[1])

    @property
    def dim(self) -> int:
        self._load()
        assert self._dim is not None
        return self._dim

    def _encode_raw(self, texts: list[str]) -> np.ndarray:
        assert self._model is not None
        emb = self._model.encode(  # type: ignore[attr-defined]
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        self._load()
        return self._encode_raw(texts)

    def embed_query(self, text: str) -> np.ndarray:
        self._load()
        return self._encode_raw([text])[0]


@lru_cache(maxsize=1)
def get_embedder() -> DenseEmbedder:
    return DenseEmbedder()
