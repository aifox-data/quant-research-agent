"""Backtest module tests — fully offline.

We synthesize a price panel rather than calling yfinance, so:
- the test runs without network,
- the test runs in <1s,
- the assertion targets are exactly computable from inputs.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from quant_agent.agent.backtest import (
    backtest_from_prices,
    list_supported_factors,
    run_backtest,
)


# --------------------------------------------------------------------------- #
# Synthetic price panel
# --------------------------------------------------------------------------- #


def _synth_panel(
    n_months: int = 60,
    n_names: int = 20,
    seed: int = 7,
) -> pd.DataFrame:
    """Build a panel with one obvious low-vol winner and one obvious mover.

    Each name has different drift + vol so the cross-section has rank
    differentiation in both vol and momentum dimensions. No NaNs.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-31", periods=n_months, freq="ME")
    names = [f"T{i:02d}" for i in range(n_names)]

    # Per-name drift & vol gradients so the rank ordering is stable
    drifts = np.linspace(-0.005, 0.012, n_names)
    vols = np.linspace(0.01, 0.10, n_names)

    rets = np.zeros((n_months, n_names))
    for j in range(n_names):
        rets[:, j] = rng.normal(drifts[j], vols[j], size=n_months)

    prices = 100.0 * np.cumprod(1 + rets, axis=0)
    return pd.DataFrame(prices, index=idx, columns=names)


# --------------------------------------------------------------------------- #
# Smoke tests
# --------------------------------------------------------------------------- #


def test_list_supported_factors_returns_known_set() -> None:
    factors = list_supported_factors()
    assert "low_vol_minus_high_vol" in factors
    assert "momentum_12_1" in factors
    assert factors == sorted(factors)


def test_unknown_factor_raises_with_helpful_message() -> None:
    panel = _synth_panel()
    with pytest.raises(ValueError, match="Unknown factor 'fake_factor'"):
        backtest_from_prices(panel, factor="fake_factor", start=date(2018, 1, 1), end=date(2023, 1, 1))


# --------------------------------------------------------------------------- #
# Math correctness
# --------------------------------------------------------------------------- #


def test_low_vol_minus_high_vol_runs_end_to_end() -> None:
    panel = _synth_panel(n_months=60, n_names=20)
    result = backtest_from_prices(
        panel,
        factor="low_vol_minus_high_vol",
        start=date(2019, 6, 1),
        end=date(2022, 12, 31),
    )
    assert result.factor == "low_vol_minus_high_vol"
    assert result.universe_size == 20
    assert result.n_months > 20  # depends on signal warm-up
    # Sanity: returned summaries are finite numbers
    assert np.isfinite(result.sharpe)
    assert np.isfinite(result.annualized_return)
    assert np.isfinite(result.annualized_vol)
    assert -1.0 <= result.max_drawdown <= 0.0
    assert 0.0 <= result.win_rate <= 1.0


def test_momentum_12_1_runs_end_to_end() -> None:
    panel = _synth_panel(n_months=72, n_names=15)
    result = backtest_from_prices(
        panel,
        factor="momentum_12_1",
        start=date(2019, 6, 1),
        end=date(2022, 12, 31),
    )
    assert result.n_months > 0
    assert result.annualized_vol > 0


def test_drift_picked_up_by_momentum() -> None:
    """A strongly-trending universe should yield a positive momentum Sharpe."""
    panel = _synth_panel(n_months=72, n_names=20, seed=42)
    result = backtest_from_prices(
        panel,
        factor="momentum_12_1",
        start=date(2019, 6, 1),
        end=date(2023, 12, 31),
    )
    # Synthetic universe has monotonic drift across names — long top drift,
    # short bottom drift should be reliably positive.
    assert result.annualized_return > 0


def test_summary_text_includes_all_metrics() -> None:
    panel = _synth_panel(n_months=48, n_names=15)
    result = backtest_from_prices(
        panel,
        factor="low_vol_minus_high_vol",
        start=date(2019, 6, 1),
        end=date(2022, 1, 1),
    )
    text = result.as_text()
    for token in ["Sharpe", "annualized return", "annualized vol", "max drawdown", "win rate"]:
        assert token in text


def test_empty_date_range_raises() -> None:
    panel = _synth_panel()
    with pytest.raises(ValueError, match="No portfolio returns"):
        backtest_from_prices(
            panel,
            factor="low_vol_minus_high_vol",
            start=date(2030, 1, 1),  # outside the panel
            end=date(2031, 1, 1),
        )


# --------------------------------------------------------------------------- #
# Wiring smoke (run_backtest dispatches to the right path)
# --------------------------------------------------------------------------- #


def test_run_backtest_passes_through_to_backtest_from_prices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """We don't call yfinance in tests; verify run_backtest threads correctly."""
    panel = _synth_panel()
    from quant_agent.agent import backtest as mod

    monkeypatch.setattr(mod, "fetch_monthly_close", lambda *a, **kw: panel)
    result = run_backtest(
        "low_vol_minus_high_vol",
        start=date(2019, 6, 1),
        end=date(2022, 12, 1),
    )
    assert result.factor == "low_vol_minus_high_vol"
    assert result.universe_size == panel.shape[1]
