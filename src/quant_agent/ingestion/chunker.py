"""Recursive text chunking with token-aware sizes.

Why recursive: respects natural boundaries (paragraph, sentence) before falling
back to character cuts. For research papers, paragraph-aware chunking preserves
the locality of citations and equations within a thought.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import tiktoken

_ENCODER = tiktoken.get_encoding("cl100k_base")


@dataclass(frozen=True, slots=True)
class Chunk:
    """A chunk of text plus the metadata we need downstream."""

    text: str
    source_id: str
    chunk_index: int
    char_start: int
    char_end: int
    metadata: dict[str, str]

    def token_count(self) -> int:
        return len(_ENCODER.encode(self.text))


def _split_with_separators(text: str, separators: Sequence[str]) -> list[str]:
    """Split greedily on the first separator that produces multiple parts."""
    for sep in separators:
        if sep in text:
            parts = text.split(sep)
            return [p + sep for p in parts[:-1]] + [parts[-1]]
    return [text]


def _approx_token_len(text: str) -> int:
    return len(_ENCODER.encode(text))


def chunk_text(
    text: str,
    *,
    source_id: str,
    chunk_size_tokens: int = 512,
    chunk_overlap_tokens: int = 64,
    metadata: dict[str, str] | None = None,
) -> list[Chunk]:
    """Token-aware recursive chunking.

    Strategy:
    1. Split on `\\n\\n` (paragraph), then `\\n`, then `. ` (sentence), then ` `.
    2. Pack splits into chunks of ~`chunk_size_tokens` tokens.
    3. Carry the last `chunk_overlap_tokens` tokens into the next chunk.

    Char offsets returned in `Chunk` are with respect to the *cleaned* input
    text (after whitespace normalization), which is fine for retrieval and
    citation snippet display but is not byte-faithful to the original PDF.
    """
    metadata = metadata or {}
    cleaned = _normalize_whitespace(text)

    raw_splits = _split_with_separators(cleaned, ["\n\n", "\n", ". ", " "])
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_tokens = 0
    char_cursor = 0

    for piece in raw_splits:
        if not piece:
            continue
        piece_tokens = _approx_token_len(piece)
        if buf_tokens + piece_tokens > chunk_size_tokens and buf:
            chunk_text_str = "".join(buf).strip()
            chunks.append(
                Chunk(
                    text=chunk_text_str,
                    source_id=source_id,
                    chunk_index=len(chunks),
                    char_start=char_cursor,
                    char_end=char_cursor + len(chunk_text_str),
                    metadata=metadata,
                )
            )
            char_cursor += len(chunk_text_str)
            # carry overlap
            buf, buf_tokens = _trailing_overlap(buf, chunk_overlap_tokens)
        buf.append(piece)
        buf_tokens += piece_tokens

    if buf:
        tail = "".join(buf).strip()
        if tail:
            chunks.append(
                Chunk(
                    text=tail,
                    source_id=source_id,
                    chunk_index=len(chunks),
                    char_start=char_cursor,
                    char_end=char_cursor + len(tail),
                    metadata=metadata,
                )
            )

    return chunks


def _trailing_overlap(buf: list[str], overlap_tokens: int) -> tuple[list[str], int]:
    """Return the trailing pieces of `buf` whose token total ~= `overlap_tokens`."""
    if overlap_tokens <= 0:
        return [], 0
    out: list[str] = []
    total = 0
    for piece in reversed(buf):
        ptok = _approx_token_len(piece)
        out.insert(0, piece)
        total += ptok
        if total >= overlap_tokens:
            break
    return out, total


_WS_RE = re.compile(r"[ \t]+")
_NL_RE = re.compile(r"\n{3,}")


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub(" ", text)
    text = _NL_RE.sub("\n\n", text)
    return text.strip()
