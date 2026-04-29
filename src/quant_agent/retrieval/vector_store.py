"""Qdrant vector store wrapper.

Stores chunks with full payload so we can return `Chunk` objects on search
without an external metadata DB. Fine at this scale; at >10M chunks, payload
should move to a relational store and Qdrant should hold IDs only.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)

from quant_agent.config import get_settings
from quant_agent.ingestion.chunker import Chunk


@dataclass(slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float


class QdrantStore:
    def __init__(
        self,
        *,
        collection: str | None = None,
        url: str | None = None,
        vector_size: int = 1024,
    ) -> None:
        s = get_settings()
        self.collection = collection or s.qdrant_collection
        self.client = QdrantClient(url=url or s.qdrant_url, timeout=30)
        self.vector_size = vector_size

    def ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection in existing:
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
        )

    def upsert(self, chunks: Iterable[Chunk], embeddings: np.ndarray) -> None:
        chunks_list = list(chunks)
        if not chunks_list:
            return
        if len(chunks_list) != embeddings.shape[0]:
            raise ValueError("chunks and embeddings have different lengths")
        points = []
        for chunk, vec in zip(chunks_list, embeddings, strict=True):
            payload = {
                "text": chunk.text,
                "source_id": chunk.source_id,
                "chunk_index": chunk.chunk_index,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                **{f"meta_{k}": v for k, v in chunk.metadata.items()},
            }
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vec.tolist(),
                    payload=payload,
                )
            )
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query_vector: np.ndarray, top_k: int = 50) -> list[ScoredChunk]:
        results = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector.tolist(),
            limit=top_k,
            with_payload=True,
        )
        return [_point_to_scored_chunk(r) for r in results]

    def count(self) -> int:
        return self.client.count(collection_name=self.collection).count


def _point_to_scored_chunk(point: object) -> ScoredChunk:
    p = point.payload or {}  # type: ignore[attr-defined]
    metadata = {k.removeprefix("meta_"): v for k, v in p.items() if k.startswith("meta_")}
    chunk = Chunk(
        text=p["text"],
        source_id=p["source_id"],
        chunk_index=p["chunk_index"],
        char_start=p["char_start"],
        char_end=p["char_end"],
        metadata=metadata,
    )
    return ScoredChunk(chunk=chunk, score=float(point.score))  # type: ignore[attr-defined]
