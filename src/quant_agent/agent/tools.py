"""Anthropic tool definitions for the synthesizer agent.

Two tools:

1. ``code_execution`` — server-side. Anthropic-hosted sandbox runs Python
   for ad-hoc numerical sanity checks ("is this Sharpe plausible?").
2. ``fred_lookup`` — client-side. Resolves FRED series IDs to recent
   observations. Cheap and side-effect-free.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import httpx

from quant_agent.config import get_settings


def server_side_tools() -> list[dict[str, str]]:
    """Tools executed on Anthropic's side. Just declare and they run."""
    return [
        {"type": "code_execution_20260120", "name": "code_execution"},
    ]


def client_side_tools() -> list[dict[str, Any]]:
    """Tools we execute locally. Schema only; dispatch is in `run_tool`."""
    return [
        {
            "name": "fred_lookup",
            "description": (
                "Fetch the most recent N observations of a FRED time series. "
                "Use to verify or contextualize macro claims (e.g. DGS10, CPIAUCSL). "
                "Requires an exact FRED series ID. Returns dates and values."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "series_id": {
                        "type": "string",
                        "description": "FRED series ID, e.g. 'DGS10' or 'CPIAUCSL'.",
                    },
                    "n_observations": {
                        "type": "integer",
                        "description": "Number of most recent observations.",
                        "minimum": 1,
                        "maximum": 200,
                    },
                },
                "required": ["series_id"],
            },
        },
        {
            "name": "backtest_factor",
            "description": (
                "Run a simplified factor backtest on a small US large-cap universe "
                "(~30 names, monthly rebalance, equal-weight long-short top/bottom "
                "quintile). Returns annualized Sharpe, return, vol, max drawdown, "
                "and win rate. Use when a paper proposes a testable factor and you "
                "want a sanity check on whether the claim survives a 5-line "
                "implementation on real data — e.g. is BAB-style low-vol still "
                "earning a positive Sharpe in the last 10 years on a simplified "
                "universe? This is NOT a production backtest (no transaction costs, "
                "small universe, no survivor-bias correction). Always frame results "
                "as 'simplified validation', not as the paper's actual result."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "factor": {
                        "type": "string",
                        "enum": ["low_vol_minus_high_vol", "momentum_12_1"],
                        "description": (
                            "Pre-built factor recipe. "
                            "'low_vol_minus_high_vol' is BAB-style (long bottom-vol "
                            "quintile, short top-vol). "
                            "'momentum_12_1' is Jegadeesh-Titman (long top 12-1m "
                            "return quintile, short bottom)."
                        ),
                    },
                    "start_date": {
                        "type": "string",
                        "description": "Backtest start date, YYYY-MM-DD.",
                    },
                    "end_date": {
                        "type": "string",
                        "description": "Backtest end date, YYYY-MM-DD.",
                    },
                },
                "required": ["factor", "start_date", "end_date"],
            },
        },
    ]


def run_tool(name: str, tool_input: dict[str, Any]) -> str:
    """Dispatch a client-side tool call. Returns a string for `tool_result`."""
    if name == "fred_lookup":
        return _fred_lookup(
            series_id=tool_input["series_id"],
            n_observations=int(tool_input.get("n_observations", 10)),
        )
    if name == "backtest_factor":
        return _backtest_factor(
            factor=tool_input["factor"],
            start_date=tool_input["start_date"],
            end_date=tool_input["end_date"],
        )
    return f"Error: unknown tool {name!r}"


def _backtest_factor(*, factor: str, start_date: str, end_date: str) -> str:
    """Run a factor backtest and return a text summary suitable for tool_result."""
    from datetime import date

    from quant_agent.agent.backtest import run_backtest

    try:
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
    except ValueError as exc:
        return f"backtest_factor error: invalid date — {exc}"

    try:
        result = run_backtest(
            factor=factor,
            start=start,
            end=end,
            cache_dir=str(get_settings().data_dir / "cache" / "yfinance"),
        )
    except Exception as exc:  # network errors, missing data, etc.
        return (
            f"backtest_factor error: {type(exc).__name__}: {exc}. "
            "Continue without backtest data; flag the limitation in the answer."
        )

    return result.as_text()


def _fred_lookup(*, series_id: str, n_observations: int) -> str:
    api_key = get_settings().fred_api_key
    if not api_key:
        return (
            "fred_lookup unavailable: no FRED_API_KEY configured. "
            "Continue without macro data; flag the limitation in the answer."
        )
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "sort_order": "desc",
        "limit": n_observations,
    }
    try:
        r = httpx.get(url, params=params, timeout=15.0)
        r.raise_for_status()
        data = r.json()
    except (httpx.HTTPError, ValueError) as exc:
        return f"fred_lookup error for series_id={series_id!r}: {exc}"

    obs = data.get("observations", [])
    if not obs:
        return f"fred_lookup: no observations for series_id={series_id!r}"

    lines = [f"FRED series {series_id}, latest {len(obs)} observations:"]
    for o in obs:
        date_s = o.get("date", "?")
        val = o.get("value", "?")
        lines.append(f"  {date_s}: {val}")
    fetched = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    lines.append(f"(fetched {fetched})")
    return "\n".join(lines)
