"""Lightweight factor backtest.

Used by the agent's `backtest_factor` tool. Deliberately minimal:
- Pre-defined factor recipes only (no free-form factor expressions).
- Small universe (~30 large caps) to bound `yfinance` traffic.
- Monthly rebalance, equal-weight long top decile / short bottom decile.
- No transaction costs in v0.1.

This isn't a production backtester. It's a "did the paper's claim survive
a 5-line implementation on real data?" sanity check, so the agent can
write answers like *"BAB on a simplified universe gives Sharpe 0.6 from
2014–2024"* instead of just paraphrasing the abstract.

Real backtests need: full universe, survivor-bias-free history,
transaction costs, borrowing costs, capacity constraints — all out of
scope here and listed in `docs/ROADMAP.md`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

# Small large-cap universe. Picked for liquidity, sector diversity, and
# data availability back to ~2010. Roughly the SPY top-30 by weight.
DEFAULT_UNIVERSE = [
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "BRK-B",
    "AVGO", "JPM", "LLY", "V", "XOM", "UNH", "JNJ", "PG", "HD", "MA",
    "MRK", "COST", "ABBV", "PEP", "KO", "ADBE", "CVX", "WMT", "BAC",
    "PFE", "CRM", "MCD",
]


# --------------------------------------------------------------------------- #
# Result type
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class BacktestResult:
    factor: str
    start: str
    end: str
    universe_size: int
    n_months: int
    annualized_return: float
    annualized_vol: float
    sharpe: float
    max_drawdown: float
    win_rate: float
    monthly_returns: list[float]

    def as_text(self) -> str:
        return (
            f"Backtest result for `{self.factor}` ({self.start} to {self.end}, "
            f"{self.universe_size} names, {self.n_months} months):\n"
            f"  annualized return: {self.annualized_return:>+7.2%}\n"
            f"  annualized vol:    {self.annualized_vol:>7.2%}\n"
            f"  Sharpe (rf=0):     {self.sharpe:>+7.2f}\n"
            f"  max drawdown:      {self.max_drawdown:>+7.2%}\n"
            f"  win rate:          {self.win_rate:>7.1%}"
        )


# --------------------------------------------------------------------------- #
# Factor signal builders
# --------------------------------------------------------------------------- #


def _signal_low_vol_minus_high_vol(monthly_close: pd.DataFrame) -> pd.DataFrame:
    """Long bottom-quintile vol, short top-quintile vol. Equal-weight inside.

    Volatility = trailing 12-month std of monthly returns. The signal is
    -volatility (so high signal = low vol = long).
    """
    monthly_ret = monthly_close.pct_change()
    vol12 = monthly_ret.rolling(12).std()
    return -vol12  # higher = more attractive (less volatile)


def _signal_momentum_12_1(monthly_close: pd.DataFrame) -> pd.DataFrame:
    """Standard 12-1 momentum: trailing 12m return excluding the most-recent month."""
    monthly_ret = monthly_close.pct_change()
    # cumulative log return over t-12 .. t-2 (i.e. skip month t-1)
    log_ret = np.log1p(monthly_ret)
    skip1_12 = log_ret.shift(1).rolling(11).sum()
    return skip1_12


def _signal_size_smb(monthly_close: pd.DataFrame, market_cap_proxy: pd.DataFrame) -> pd.DataFrame:
    """Long bottom-quintile size, short top-quintile size. Equal-weight."""
    return -market_cap_proxy  # higher signal = smaller = long


_SIGNAL_BUILDERS = {
    "low_vol_minus_high_vol": _signal_low_vol_minus_high_vol,
    "momentum_12_1": _signal_momentum_12_1,
}


# --------------------------------------------------------------------------- #
# Backtest core
# --------------------------------------------------------------------------- #


def _build_long_short_weights(signal: pd.DataFrame, top_pct: float = 0.2) -> pd.DataFrame:
    """At each rebalance, long top-quintile signal / short bottom-quintile, equal weight.

    Returns a weight matrix aligned with `signal`. Net dollar exposure ~0
    (long-side weights = +1/N_long, short-side = -1/N_short).
    """
    weights = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    for ts in signal.index:
        row = signal.loc[ts].dropna()
        if len(row) < 5:
            continue
        n_each_side = max(int(np.ceil(len(row) * top_pct)), 1)
        ranked = row.sort_values()
        shorts = ranked.head(n_each_side).index
        longs = ranked.tail(n_each_side).index
        if len(longs):
            weights.loc[ts, longs] = 1.0 / len(longs)
        if len(shorts):
            weights.loc[ts, shorts] = -1.0 / len(shorts)
    return weights


def backtest_from_prices(
    monthly_close: pd.DataFrame,
    *,
    factor: str,
    start: date,
    end: date,
    top_pct: float = 0.2,
) -> BacktestResult:
    """Run a backtest given a pre-fetched monthly-close price panel.

    Splitting fetch from compute makes the unit tests fully offline:
    pass a synthetic `monthly_close` and verify the math.
    """
    if factor not in _SIGNAL_BUILDERS:
        raise ValueError(
            f"Unknown factor {factor!r}; supported: {sorted(_SIGNAL_BUILDERS)}"
        )

    signal = _SIGNAL_BUILDERS[factor](monthly_close)
    # Lag the signal by one month — we trade on next month's open using
    # this month's signal, the standard convention.
    weights = _build_long_short_weights(signal).shift(1)
    monthly_ret = monthly_close.pct_change()

    # Align and clip to the requested date range
    weights = weights.loc[(weights.index >= pd.Timestamp(start)) & (weights.index <= pd.Timestamp(end))]
    monthly_ret = monthly_ret.loc[weights.index]

    portfolio_ret = (weights * monthly_ret).sum(axis=1).dropna()
    if portfolio_ret.empty:
        raise ValueError("No portfolio returns produced — check the date range and signal warm-up.")

    monthly_mean = float(portfolio_ret.mean())
    monthly_std = float(portfolio_ret.std(ddof=1))
    ann_ret = monthly_mean * 12
    ann_vol = monthly_std * np.sqrt(12)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0

    cum = (1 + portfolio_ret).cumprod()
    rolling_max = cum.cummax()
    dd = cum / rolling_max - 1
    max_dd = float(dd.min()) if not dd.empty else 0.0
    win_rate = float((portfolio_ret > 0).mean())

    return BacktestResult(
        factor=factor,
        start=str(start),
        end=str(end),
        universe_size=int(monthly_close.shape[1]),
        n_months=int(len(portfolio_ret)),
        annualized_return=ann_ret,
        annualized_vol=ann_vol,
        sharpe=sharpe,
        max_drawdown=max_dd,
        win_rate=win_rate,
        monthly_returns=portfolio_ret.tolist(),
    )


# --------------------------------------------------------------------------- #
# Top-level: fetch + run
# --------------------------------------------------------------------------- #


def fetch_monthly_close(
    universe: list[str],
    *,
    start: date,
    end: date,
    cache_dir: str | None = None,
) -> pd.DataFrame:
    """Download daily close from yfinance, resample to month-end. Lazy import."""
    import yfinance as yf

    cache_path = None
    if cache_dir:
        from pathlib import Path

        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        key = f"{'-'.join(universe[:4])}_{start}_{end}.parquet"
        cache_path = Path(cache_dir) / key
        if cache_path.exists():
            return pd.read_parquet(cache_path)

    df = yf.download(
        universe,
        start=start.isoformat(),
        end=end.isoformat(),
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    # yfinance MultiIndex columns vary by version; flatten safely
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.levels[0]:
            df = df["Close"]
        elif "Close" in df.columns.levels[1]:
            df = df.xs("Close", axis=1, level=1)
    monthly = df.resample("ME").last().dropna(how="all")
    if cache_path is not None:
        monthly.to_parquet(cache_path)
    return monthly


def run_backtest(
    factor: str,
    *,
    start: date,
    end: date,
    universe: list[str] | None = None,
    cache_dir: str | None = None,
) -> BacktestResult:
    """Convenience wrapper used by the agent tool: fetch + compute."""
    universe = universe or DEFAULT_UNIVERSE
    prices = fetch_monthly_close(universe, start=start, end=end, cache_dir=cache_dir)
    return backtest_from_prices(prices, factor=factor, start=start, end=end)


def list_supported_factors() -> list[str]:
    return sorted(_SIGNAL_BUILDERS)
