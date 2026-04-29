from __future__ import annotations

from quant_agent.ingestion.chunker import chunk_text


def test_chunker_returns_at_least_one_chunk_for_short_text() -> None:
    chunks = chunk_text(
        "Short paper abstract about momentum.",
        source_id="test-1",
        chunk_size_tokens=128,
    )
    assert len(chunks) == 1
    assert chunks[0].source_id == "test-1"
    assert chunks[0].chunk_index == 0


def test_chunker_splits_long_text_into_multiple_chunks() -> None:
    big = "Paragraph about factors. " * 800  # ~5000+ tokens
    chunks = chunk_text(big, source_id="test-2", chunk_size_tokens=256, chunk_overlap_tokens=32)
    assert len(chunks) >= 4
    # Indices are sequential
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    # Each chunk has approximately the requested size (allowing slack from
    # paragraph boundaries and overlap carry-forward).
    for c in chunks[:-1]:
        assert c.token_count() <= 320


def test_chunker_metadata_propagates() -> None:
    chunks = chunk_text(
        "x" * 100,
        source_id="test-3",
        metadata={"title": "Test Paper", "year": "2025"},
    )
    assert chunks[0].metadata == {"title": "Test Paper", "year": "2025"}


def test_chunker_handles_empty_text_gracefully() -> None:
    assert chunk_text("", source_id="empty") == []


def test_chunker_normalizes_whitespace() -> None:
    text = "para one.\r\n\r\n\n\npara two.\r\n"
    chunks = chunk_text(text, source_id="t")
    assert len(chunks) == 1
    assert "\r" not in chunks[0].text
    assert "\n\n\n" not in chunks[0].text
