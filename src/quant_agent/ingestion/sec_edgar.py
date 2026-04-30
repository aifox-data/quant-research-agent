"""SEC EDGAR ingestion.

Fetches 10-K and 10-Q filings from EDGAR, extracts plain text from the
primary document, and (best-effort) splits into Item-level sections so the
chunker keeps risk-factor / MD&A locality.

EDGAR rules we honor:
- A descriptive User-Agent (`name <email>`) is mandatory; the SEC blocks
  default Python user-agents.
- Rate limit is documented at 10 requests / second; we sleep 150ms between
  requests as a safety margin.
- All endpoints return JSON or HTML. We use `httpx` with `follow_redirects`.

The ticker -> CIK map is fetched once and cached on disk for 24h.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import structlog

from quant_agent.config import get_settings

logger = structlog.get_logger(__name__)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# Required by EDGAR. Override via SEC_EDGAR_USER_AGENT env var if needed.
DEFAULT_USER_AGENT = "quant-research-agent/0.1 (research demo; contact: noreply@example.com)"

EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
EDGAR_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_no_dashes}/{primary_doc}"

REQUEST_DELAY_S = 0.15  # ~6.6 req/s, well under the 10/s limit
TICKERS_CACHE_TTL = timedelta(hours=24)


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Filing:
    """One filing record returned by the EDGAR submissions API."""

    cik: int
    ticker: str
    company_name: str
    form: str  # "10-K", "10-Q", etc.
    filing_date: str  # YYYY-MM-DD
    accession_number: str  # 0001234567-25-000123
    primary_document: str  # e.g. "aapl-20240928.htm"

    @property
    def source_id(self) -> str:
        # Stable, human-readable identifier suitable for citations.
        return f"sec:{self.ticker}:{self.form}:{self.filing_date}"

    @property
    def url(self) -> str:
        accession_no_dashes = self.accession_number.replace("-", "")
        return EDGAR_ARCHIVE_URL.format(
            cik=self.cik,
            accession_no_dashes=accession_no_dashes,
            primary_doc=self.primary_document,
        )


@dataclass(frozen=True, slots=True)
class FilingDocument:
    """A parsed 10-K / 10-Q with optional per-section breakdown."""

    filing: Filing
    full_text: str
    sections: dict[str, str]  # section_name -> text

    def as_text(self) -> str:
        return self.full_text

    def metadata(self) -> dict[str, str]:
        return {
            "title": f"{self.filing.company_name} {self.filing.form} ({self.filing.filing_date})",
            "ticker": self.filing.ticker,
            "form": self.filing.form,
            "filing_date": self.filing.filing_date,
            "accession": self.filing.accession_number,
            "url": self.filing.url,
        }


# --------------------------------------------------------------------------- #
# HTTP client
# --------------------------------------------------------------------------- #


def _user_agent() -> str:
    import os

    return os.environ.get("SEC_EDGAR_USER_AGENT", DEFAULT_USER_AGENT)


def _client() -> httpx.Client:
    return httpx.Client(
        headers={
            "User-Agent": _user_agent(),
            "Accept-Encoding": "gzip, deflate",
            "Host": None,  # let httpx set per-request
        },
        timeout=30.0,
        follow_redirects=True,
    )


def _rate_limit_sleep() -> None:
    time.sleep(REQUEST_DELAY_S)


# --------------------------------------------------------------------------- #
# Ticker -> CIK resolution
# --------------------------------------------------------------------------- #


def _tickers_cache_path() -> Path:
    return get_settings().data_dir / "cache" / "edgar_tickers.json"


def _load_tickers() -> dict[str, dict[str, object]]:
    """Returns {ticker_upper: {"cik": int, "title": str}}.

    Cached on disk for 24h to avoid hammering EDGAR on repeated runs.
    """
    cache = _tickers_cache_path()
    if cache.exists():
        age = datetime.now(UTC) - datetime.fromtimestamp(cache.stat().st_mtime, UTC)
        if age < TICKERS_CACHE_TTL:
            return json.loads(cache.read_text(encoding="utf-8"))

    cache.parent.mkdir(parents=True, exist_ok=True)
    with _client() as c:
        resp = c.get(EDGAR_TICKERS_URL)
    _rate_limit_sleep()
    resp.raise_for_status()
    raw = resp.json()
    # Source format: {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "..."}, ...}
    out: dict[str, dict[str, object]] = {}
    for entry in raw.values():
        ticker = str(entry.get("ticker", "")).upper()
        if not ticker:
            continue
        out[ticker] = {"cik": int(entry["cik_str"]), "title": str(entry["title"])}
    cache.write_text(json.dumps(out), encoding="utf-8")
    logger.info("edgar_tickers_cached", n=len(out))
    return out


def resolve_cik(ticker: str) -> tuple[int, str]:
    """Returns (cik, company_name) for a ticker. Raises on unknown tickers."""
    table = _load_tickers()
    key = ticker.upper().strip()
    if key not in table:
        raise KeyError(f"Unknown ticker: {ticker!r}")
    entry = table[key]
    return int(entry["cik"]), str(entry["title"])  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Filings listing
# --------------------------------------------------------------------------- #


def list_recent_filings(
    ticker: str,
    *,
    forms: tuple[str, ...] = ("10-K",),
    n: int = 1,
) -> list[Filing]:
    """Most-recent N filings of the requested form types for a ticker."""
    cik, company_name = resolve_cik(ticker)
    url = EDGAR_SUBMISSIONS_URL.format(cik=cik)
    with _client() as c:
        resp = c.get(url)
    _rate_limit_sleep()
    resp.raise_for_status()
    payload = resp.json()
    recent = payload.get("filings", {}).get("recent", {})
    accessions = recent.get("accessionNumber", [])
    forms_arr = recent.get("form", [])
    dates = recent.get("filingDate", [])
    primary = recent.get("primaryDocument", [])

    out: list[Filing] = []
    for acc, form, date, doc in zip(accessions, forms_arr, dates, primary, strict=True):
        if form not in forms:
            continue
        out.append(
            Filing(
                cik=cik,
                ticker=ticker.upper(),
                company_name=company_name,
                form=form,
                filing_date=date,
                accession_number=acc,
                primary_document=doc,
            )
        )
        if len(out) >= n:
            break
    return out


# --------------------------------------------------------------------------- #
# Filing text extraction
# --------------------------------------------------------------------------- #

# Match "Item 1.", "Item 1A.", "ITEM 7A.", with optional whitespace + dot.
_ITEM_HEADER_RE = re.compile(
    r"(?im)^\s*item\s+(\d{1,2}[A-Za-z]?)\s*[.\-:]\s*(.{0,140}?)$",
)

# Common 10-K item map for human-readable section labels in metadata.
_ITEM_LABELS = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "2": "Properties",
    "3": "Legal Proceedings",
    "5": "Market for Registrant's Common Equity",
    "6": "Selected Financial Data",
    "7": "Management's Discussion and Analysis (MD&A)",
    "7A": "Quantitative and Qualitative Disclosures about Market Risk",
    "8": "Financial Statements",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership",
    "13": "Related Transactions and Director Independence",
    "14": "Principal Accounting Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
}


def _strip_html(html: str) -> str:
    """Best-effort HTML → text. Avoids a heavy `beautifulsoup4` dep."""
    # 1. Drop scripts and styles entirely
    no_script = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    # 2. Replace block-level tags with newlines
    block_subbed = re.sub(r"(?i)</?(p|div|br|tr|h[1-6]|li)[^>]*>", "\n", no_script)
    # 3. Remove all remaining tags
    no_tags = re.sub(r"<[^>]+>", " ", block_subbed)
    # 4. Decode common HTML entities
    no_tags = (
        no_tags.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&mdash;", "—")
        .replace("&ndash;", "–")
    )
    # 5. Collapse whitespace
    no_tags = re.sub(r"[ \t]+", " ", no_tags)
    no_tags = re.sub(r"\n{3,}", "\n\n", no_tags)
    return no_tags.strip()


def split_into_items(text: str) -> dict[str, str]:
    """Split a 10-K body by Item N. headers.

    Best-effort: many filings use non-standard formatting. We only extract
    sections we can confidently identify; the rest fall through to the
    full_text. Returns {item_label: section_text}.
    """
    matches = list(_ITEM_HEADER_RE.finditer(text))
    if not matches:
        return {}

    sections: dict[str, str] = {}
    for i, m in enumerate(matches):
        item_id = m.group(1).upper()
        label = _ITEM_LABELS.get(item_id, f"Item {item_id}")
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if len(body) < 200:
            # Probably a TOC reference or empty section; skip.
            continue
        # If we hit the same item twice (TOC + body), prefer the longer one.
        if label not in sections or len(body) > len(sections[label]):
            sections[label] = body
    return sections


def fetch_filing(filing: Filing) -> FilingDocument:
    """Download and parse a filing into plain text + per-section breakdown."""
    with _client() as c:
        resp = c.get(filing.url)
    _rate_limit_sleep()
    resp.raise_for_status()
    raw = resp.text
    text = _strip_html(raw)
    sections = split_into_items(text)
    return FilingDocument(filing=filing, full_text=text, sections=sections)


# --------------------------------------------------------------------------- #
# Adapter to chunker
# --------------------------------------------------------------------------- #


def documents_to_corpus(
    docs: list[FilingDocument],
    *,
    use_sections: bool = True,
) -> list[tuple[str, str, dict[str, str]]]:
    """Flatten to (source_id, text, metadata) tuples for the chunker.

    When `use_sections=True` and the parser identified item-level sections,
    each section becomes its own chunkable unit with section-tagged metadata.
    This preserves the locality of e.g. "Risk Factors" claims and avoids
    chunk boundaries falling mid-disclosure.
    """
    out: list[tuple[str, str, dict[str, str]]] = []
    for d in docs:
        if use_sections and d.sections:
            for section_name, body in d.sections.items():
                meta = d.metadata() | {"section": section_name}
                out.append((f"{d.filing.source_id}#{section_name}", body, meta))
        else:
            out.append((d.filing.source_id, d.full_text, d.metadata()))
    return out


# --------------------------------------------------------------------------- #
# Convenience top-level
# --------------------------------------------------------------------------- #


def fetch_recent_for_tickers(
    tickers: list[str],
    *,
    forms: tuple[str, ...] = ("10-K",),
    n_per_ticker: int = 1,
) -> list[FilingDocument]:
    """Convenience: fetch + parse the most recent filings for a list of tickers."""
    docs: list[FilingDocument] = []
    for ticker in tickers:
        try:
            filings = list_recent_filings(ticker, forms=forms, n=n_per_ticker)
        except (KeyError, httpx.HTTPError) as exc:
            logger.warning("edgar_listing_failed", ticker=ticker, error=str(exc))
            continue
        for f in filings:
            try:
                docs.append(fetch_filing(f))
                logger.info(
                    "edgar_fetched",
                    ticker=ticker,
                    form=f.form,
                    date=f.filing_date,
                    n_sections=len(docs[-1].sections),
                )
            except httpx.HTTPError as exc:
                logger.warning(
                    "edgar_fetch_failed",
                    ticker=ticker,
                    accession=f.accession_number,
                    error=str(exc),
                )
                continue
    return docs
