"""Fetch papers from arXiv.

Uses the official `arxiv` package (lazy import to keep test runtime fast).
Returns plain `Document` records. Downstream chunking is the chunker's job.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class Document:
    """A single paper record. Content is title + abstract; full PDF download
    is optional and handled by the pipeline."""

    source_id: str
    title: str
    authors: list[str]
    abstract: str
    published: datetime
    primary_category: str
    pdf_url: str

    def as_text(self) -> str:
        """Concatenated text suitable for indexing when no PDF is fetched."""
        return f"{self.title}\n\n{self.abstract}"

    def metadata(self) -> dict[str, str]:
        return {
            "title": self.title,
            "authors": ", ".join(self.authors),
            "published": self.published.date().isoformat(),
            "primary_category": self.primary_category,
            "pdf_url": self.pdf_url,
        }


def search_arxiv(query: str, *, max_results: int = 30, category: str = "q-fin") -> list[Document]:
    """Search arXiv. Default category is q-fin (quantitative finance)."""
    import arxiv

    client = arxiv.Client(page_size=min(max_results, 100), delay_seconds=3, num_retries=3)
    full_query = f"cat:{category}.* AND {query}" if category else query
    search = arxiv.Search(
        query=full_query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    docs: list[Document] = []
    for result in client.results(search):
        docs.append(
            Document(
                source_id=result.entry_id,
                title=result.title.strip(),
                authors=[a.name for a in result.authors],
                abstract=result.summary.strip(),
                published=result.published,
                primary_category=result.primary_category,
                pdf_url=result.pdf_url,
            )
        )
    return docs


def documents_to_corpus(docs: Iterable[Document]) -> list[tuple[str, str, dict[str, str]]]:
    """Flatten to (source_id, text, metadata) tuples for the chunker."""
    return [(d.source_id, d.as_text(), d.metadata()) for d in docs]
