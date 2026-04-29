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
    ]


def run_tool(name: str, tool_input: dict[str, Any]) -> str:
    """Dispatch a client-side tool call. Returns a string for `tool_result`."""
    if name == "fred_lookup":
        return _fred_lookup(
            series_id=tool_input["series_id"],
            n_observations=int(tool_input.get("n_observations", 10)),
        )
    return f"Error: unknown tool {name!r}"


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
