"""
Performance metrics, with the error bars left in.

The previous evaluation reported annualised Sharpe ratios of 7.8 to 13.9. That was
not a coding error: it is what the arithmetic gives when you compound ~37 daily
observations up to a year and divide by a volatility estimated from the same 37
days. The number is real; the setup it describes is not. Two rules follow, and
this module enforces both.

1. Never show a Sharpe without its standard error. For returns sampled `ppy` times
   a year over `yrs` years, SE(S) ~= sqrt((1 + S^2 / (2*ppy)) / yrs). Three years
   of daily data gives SE ~= 0.58 at S = 1 -- so three years cannot distinguish a
   Sharpe of 0.5 from one of 1.5, let alone certify 13.9. The error bar is not a
   footnote, it is the finding.

2. Sharpe is an *excess* return ratio. India's short rate is ~6.5%, which is a
   large fraction of what an equity book earns; omitting it flatters everything.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252
DEFAULT_RF_ANNUAL = 0.065  # India short rate, approximate; configurable everywhere


def _as_series(returns) -> pd.Series:
    s = pd.Series(returns).astype(float)
    return s[np.isfinite(s)]


def sharpe_standard_error(sharpe: float, n_obs: int, ppy: int = TRADING_DAYS) -> float:
    """
    Standard error of an annualised Sharpe ratio under an iid-returns assumption.

    Derived from the per-period result SE(s) = sqrt((1 + s^2/2) / n) and the scaling
    S = s * sqrt(ppy). This is the optimistic case: real returns are autocorrelated
    and fat-tailed, which widens it further. Treat it as a lower bound on your
    uncertainty, never an upper one.
    """
    if n_obs < 2 or ppy <= 0:
        return float('nan')
    yrs = n_obs / ppy
    if yrs <= 0:
        return float('nan')
    return float(np.sqrt((1.0 + (sharpe ** 2) / (2.0 * ppy)) / yrs))


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    return float((equity / peak - 1.0).min())


@dataclass
class Summary:
    n_obs: int
    years: float
    total_return: float
    cagr: float
    ann_vol: float
    sharpe: float
    sharpe_se: float
    sharpe_t: float
    sortino: float
    max_drawdown: float
    calmar: float
    hit_rate: float
    worst_day: float
    best_day: float

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def summarise(returns, rf_annual: float = DEFAULT_RF_ANNUAL,
              ppy: int = TRADING_DAYS) -> Summary:
    """Summarise a series of per-period simple returns."""
    r = _as_series(returns)
    n = int(r.size)
    if n < 2:
        return Summary(n, 0.0, 0.0, 0.0, 0.0, 0.0, float('nan'), float('nan'),
                       0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    yrs = n / ppy
    growth = float((1.0 + r).prod())
    total = growth - 1.0
    cagr = growth ** (1.0 / yrs) - 1.0 if growth > 0 and yrs > 0 else -1.0
    vol = float(r.std(ddof=1)) * np.sqrt(ppy)

    # Excess return, geometric, over the same horizon.
    rf_period = (1.0 + rf_annual) ** (1.0 / ppy) - 1.0
    excess = r - rf_period
    ann_excess = float(excess.mean()) * ppy
    sharpe = ann_excess / vol if vol > 0 else 0.0

    downside = excess[excess < 0]
    dvol = float(downside.std(ddof=1)) * np.sqrt(ppy) if downside.size > 1 else 0.0
    sortino = ann_excess / dvol if dvol > 0 else 0.0

    equity = (1.0 + r).cumprod()
    mdd = max_drawdown(equity)
    se = sharpe_standard_error(sharpe, n, ppy)

    return Summary(
        n_obs=n, years=yrs, total_return=total, cagr=cagr, ann_vol=vol,
        sharpe=sharpe, sharpe_se=se,
        sharpe_t=(sharpe / se if se and np.isfinite(se) and se > 0 else float('nan')),
        sortino=sortino, max_drawdown=mdd,
        calmar=(cagr / abs(mdd) if mdd < 0 else 0.0),
        hit_rate=float((r > 0).mean()), worst_day=float(r.min()), best_day=float(r.max()),
    )


def information_ratio(returns, benchmark_returns,
                      ppy: int = TRADING_DAYS) -> Dict[str, float]:
    """
    Active return per unit of tracking error, with its own error bar.

    This, not Sharpe, is the number that answers "does it beat the benchmark?".
    """
    a = _as_series(returns)
    b = _as_series(benchmark_returns)
    idx = a.index.intersection(b.index) if hasattr(a, 'index') else None
    if idx is not None and len(idx):
        a, b = a.loc[idx], b.loc[idx]
    n = int(min(a.size, b.size))
    if n < 2:
        return {'active_return': 0.0, 'tracking_error': 0.0, 'info_ratio': 0.0,
                'info_ratio_se': float('nan'), 'info_ratio_t': float('nan'), 'n_obs': n}
    d = np.asarray(a)[:n] - np.asarray(b)[:n]
    te = float(np.std(d, ddof=1)) * np.sqrt(ppy)
    ar = float(np.mean(d)) * ppy
    ir = ar / te if te > 0 else 0.0
    se = sharpe_standard_error(ir, n, ppy)
    return {'active_return': ar, 'tracking_error': te, 'info_ratio': ir,
            'info_ratio_se': se,
            'info_ratio_t': (ir / se if se and np.isfinite(se) and se > 0 else float('nan')),
            'n_obs': n}
