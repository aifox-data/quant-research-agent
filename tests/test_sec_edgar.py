"""SEC EDGAR ingestion tests.

Network-free: we test parsing, section detection, and the corpus adapter
with hand-built fixture text. Live EDGAR fetches are exercised in
integration tests under `tests/integration/` (skipped by default).
"""

from __future__ import annotations

import pytest

from quant_agent.ingestion.sec_edgar import (
    Filing,
    FilingDocument,
    _strip_html,
    documents_to_corpus,
    split_into_items,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _filing(ticker: str = "AAPL", form: str = "10-K", date: str = "2024-09-28") -> Filing:
    return Filing(
        cik=320193,
        ticker=ticker,
        company_name="Apple Inc.",
        form=form,
        filing_date=date,
        accession_number="0000320193-24-000123",
        primary_document="aapl-20240928.htm",
    )


# Synthetic 10-K body that exercises the regex on standard headers.
_FAKE_10K = """
PART I

Item 1. Business
Apple Inc. designs, manufactures and markets smartphones, personal
computers, tablets, wearables and accessories, and sells a variety
of related services. The Company's products are sold worldwide
through its retail stores, online stores, and direct sales force.
This is a placeholder paragraph describing the business in some
detail so the section is non-trivial in length and survives the
200-character minimum-length filter applied by the parser.

Item 1A. Risk Factors
The Company's business, operations and financial condition are
subject to various risks. We have provided in the following
discussion a summary of those risks that we believe are most
significant. Investors should carefully consider these risks before
making an investment decision regarding the Company's stock.

Item 7. Management's Discussion and Analysis of Financial Condition
The following discussion should be read in conjunction with the
consolidated financial statements and the related notes thereto.
This commentary is intended to give a high-level walkthrough of
year-over-year changes in revenue, gross margin, and operating
expenses, with cross-references to the financial statements.

Item 7A. Quantitative and Qualitative Disclosures about Market Risk
The Company is exposed to economic risk from interest rates and
foreign currency exchange rates. The Company uses derivative
financial instruments to manage these risks. This section provides
sensitivity analyses for the most material exposures.
"""


# --------------------------------------------------------------------------- #
# HTML strip
# --------------------------------------------------------------------------- #


def test_strip_html_removes_tags_and_decodes_entities() -> None:
    html = (
        "<html><head><style>body { color: red; }</style></head>"
        "<body><p>Apple &amp; Inc. <b>reported</b> revenue&nbsp;of $X.</p>"
        "<script>evil();</script>"
        "<p>Risk &mdash; supply chain.</p></body></html>"
    )
    out = _strip_html(html)
    assert "Apple & Inc. reported revenue of $X." in out
    assert "Risk — supply chain." in out
    assert "<" not in out
    assert "evil()" not in out  # script content dropped
    assert "color: red" not in out  # style content dropped


def test_strip_html_collapses_whitespace() -> None:
    html = "<p>line     one</p>\n\n\n\n\n<p>line   two</p>"
    out = _strip_html(html)
    assert "line one" in out
    assert "line two" in out
    # Three or more blank lines are collapsed
    assert "\n\n\n" not in out


# --------------------------------------------------------------------------- #
# Item-section splitting
# --------------------------------------------------------------------------- #


def test_split_into_items_finds_standard_10k_sections() -> None:
    sections = split_into_items(_FAKE_10K)
    assert "Business" in sections
    assert "Risk Factors" in sections
    assert "Management's Discussion and Analysis (MD&A)" in sections
    assert "Quantitative and Qualitative Disclosures about Market Risk" in sections


def test_split_into_items_keeps_section_bodies_distinct() -> None:
    sections = split_into_items(_FAKE_10K)
    # Each section should contain its own keyword and not bleed into neighbors
    assert "smartphones" in sections["Business"]
    assert "smartphones" not in sections["Risk Factors"]
    assert "interest rates" in sections["Quantitative and Qualitative Disclosures about Market Risk"]


def test_split_into_items_drops_short_sections() -> None:
    """Short section bodies (TOC references) should be filtered out."""
    short_text = "Item 1. Business\nshort\n\nItem 1A. Risk Factors\nalso short\n"
    sections = split_into_items(short_text)
    # Both sections are <200 chars, both should be dropped
    assert sections == {}


def test_split_into_items_handles_no_items() -> None:
    sections = split_into_items("Plain text with no Item N. headers anywhere.")
    assert sections == {}


# --------------------------------------------------------------------------- #
# Filing -> source_id / url
# --------------------------------------------------------------------------- #


def test_filing_source_id_is_stable_and_human_readable() -> None:
    f = _filing()
    assert f.source_id == "sec:AAPL:10-K:2024-09-28"


def test_filing_url_uses_accession_no_dashes() -> None:
    f = _filing()
    assert "000032019324000123" in f.url
    assert "aapl-20240928.htm" in f.url
    assert f.url.startswith("https://www.sec.gov/Archives/edgar/data/320193/")


# --------------------------------------------------------------------------- #
# Corpus adapter
# --------------------------------------------------------------------------- #


def test_documents_to_corpus_emits_one_entry_per_section_when_use_sections_true() -> None:
    f = _filing()
    sections = split_into_items(_FAKE_10K)
    doc = FilingDocument(filing=f, full_text=_FAKE_10K, sections=sections)

    out = documents_to_corpus([doc], use_sections=True)
    # One entry per detected section
    assert len(out) == len(sections)
    # source_ids are namespaced by section
    source_ids = [s for s, _t, _m in out]
    assert all(sid.startswith("sec:AAPL:10-K:2024-09-28#") for sid in source_ids)
    # metadata carries the section name
    sections_in_meta = {m["section"] for _s, _t, m in out}
    assert sections_in_meta == set(sections.keys())


def test_documents_to_corpus_falls_back_to_full_text_when_no_sections() -> None:
    f = _filing()
    doc = FilingDocument(filing=f, full_text="plain body", sections={})
    out = documents_to_corpus([doc], use_sections=True)
    assert len(out) == 1
    src_id, text, meta = out[0]
    assert src_id == "sec:AAPL:10-K:2024-09-28"
    assert text == "plain body"
    assert "section" not in meta


def test_documents_to_corpus_can_force_full_text_mode() -> None:
    f = _filing()
    sections = split_into_items(_FAKE_10K)
    doc = FilingDocument(filing=f, full_text=_FAKE_10K, sections=sections)

    out = documents_to_corpus([doc], use_sections=False)
    assert len(out) == 1
    assert out[0][1] == _FAKE_10K


# --------------------------------------------------------------------------- #
# Negative paths
# --------------------------------------------------------------------------- #


def test_resolve_cik_raises_for_unknown_ticker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Don't go to the network. Inject a fake ticker map."""
    from quant_agent.ingestion import sec_edgar as mod

    monkeypatch.setattr(mod, "_load_tickers", lambda: {"AAPL": {"cik": 320193, "title": "Apple Inc."}})
    with pytest.raises(KeyError, match="Unknown ticker"):
        mod.resolve_cik("NOPE")
