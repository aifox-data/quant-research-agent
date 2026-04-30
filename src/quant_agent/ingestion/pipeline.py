"""End-to-end ingestion: arXiv → chunk → embed → upsert.

Run as a CLI:

    python -m quant_agent.ingestion.pipeline --query "factor investing" --max-papers 30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import structlog

from quant_agent.config import get_settings
from quant_agent.ingestion.arxiv_loader import search_arxiv
from quant_agent.ingestion.chunker import chunk_text

logger = structlog.get_logger(__name__)


def run(
    *,
    query: str,
    max_papers: int,
    chunk_size_tokens: int = 512,
    chunk_overlap_tokens: int = 64,
    bm25_only: bool = False,
    output_path: str | None = None,
) -> None:
    settings = get_settings()
    logger.info("ingest_start", query=query, max_papers=max_papers, bm25_only=bm25_only)

    docs = search_arxiv(query, max_results=max_papers)
    logger.info("arxiv_fetched", n=len(docs))

    chunks = []
    for d in docs:
        chunks.extend(
            chunk_text(
                d.as_text(),
                source_id=d.source_id,
                chunk_size_tokens=chunk_size_tokens,
                chunk_overlap_tokens=chunk_overlap_tokens,
                metadata=d.metadata(),
            )
        )
    logger.info("chunked", n_chunks=len(chunks), n_docs=len(docs))

    if not bm25_only:
        # Dense path: embed + upsert to Qdrant.
        # Lazy imports keep unit tests free of torch / qdrant-client.
        from quant_agent.retrieval.embeddings import get_embedder
        from quant_agent.retrieval.vector_store import QdrantStore

        embedder = get_embedder()
        embeddings = embedder.embed_documents([c.text for c in chunks])
        store = QdrantStore(vector_size=embedder.dim)
        store.ensure_collection()
        store.upsert(chunks, embeddings)
        total = store.count()
        logger.info("dense_upserted", upserted=len(chunks), collection_total=total)
    else:
        logger.info("dense_skipped", reason="bm25_only=True")

    # Always persist the BM25 corpus.
    import json

    if output_path:
        bm25_dump = Path(output_path)
        bm25_dump.parent.mkdir(parents=True, exist_ok=True)
    else:
        bm25_dump = settings.data_dir / "bm25_corpus.jsonl"

    with bm25_dump.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(
                json.dumps(
                    {
                        "text": c.text,
                        "source_id": c.source_id,
                        "chunk_index": c.chunk_index,
                        "char_start": c.char_start,
                        "char_end": c.char_end,
                        "metadata": c.metadata,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    logger.info("bm25_corpus_written", path=str(bm25_dump), n_chunks=len(chunks))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ingest a corpus into Qdrant + BM25.")
    p.add_argument("--source", choices=["arxiv"], default="arxiv")
    p.add_argument("--query", required=True, help="Search query")
    p.add_argument("--max-papers", type=int, default=30)
    p.add_argument("--chunk-size-tokens", type=int, default=512)
    p.add_argument("--chunk-overlap-tokens", type=int, default=64)
    p.add_argument(
        "--bm25-only",
        action="store_true",
        help="Skip dense embeddings + Qdrant upsert. Useful when you don't have Docker.",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Override the BM25 corpus output path.",
    )
    args = p.parse_args(argv)

    run(
        query=args.query,
        max_papers=args.max_papers,
        chunk_size_tokens=args.chunk_size_tokens,
        chunk_overlap_tokens=args.chunk_overlap_tokens,
        bm25_only=args.bm25_only,
        output_path=args.output,
    )
    return 0


def _ensure_data_dir() -> Path:
    d = get_settings().data_dir
    d.mkdir(parents=True, exist_ok=True)
    return d


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
