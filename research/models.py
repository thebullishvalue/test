"""
Target-weight models: the things being measured, and the things they must beat.

Each exposes `target_weights(asof) -> {symbol: weight}` and may read only data
dated on or before `asof`. The benchmarks here are deliberately hard. An equal-
weight book rebalanced monthly is a famously stubborn opponent, and the random-K
null is stubborner still: it holds the same number of names, sized the same way,
traded the same way, paying the same costs. If a selection model cannot clear that
distribution it has demonstrated nothing except that concentration adds variance.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def _returns_panel(bars: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    cols = {s: df.sort_index()['close'].astype(float).pct_change()
            for s, df in bars.items() if df is not None and not df.empty}
    return pd.DataFrame(cols).sort_index()


class EqualWeight:
    """Equal weight across every symbol with a bar as of the date."""
    def __init__(self, symbols: Sequence[str], name: str = 'EqualWeight'):
        self.symbols = list(symbols)
        self.name = name

    def target_weights(self, asof) -> Dict[str, float]:
        w = 1.0 / len(self.symbols) if self.symbols else 0.0
        return {s: w for s in self.symbols}


class BuyAndHold:
    """Single-instrument benchmark, e.g. the NIFTY 50 index."""
    def __init__(self, symbol: str, name: Optional[str] = None):
        self.symbol = symbol
        self.name = name or f'BuyAndHold({symbol})'

    def target_weights(self, asof) -> Dict[str, float]:
        return {self.symbol: 1.0}


class InverseVolatility:
    """
    Weights proportional to 1/sigma over a trailing window, with a weight cap.

    This is the baseline I actually expect to be hard to beat, and it is the one
    piece of portfolio construction that has kept working after publication: most
    of the risk-adjusted improvement available in a correlated universe comes from
    not letting the most volatile sleeve dominate, rather than from predicting
    which sleeve wins.
    """
    def __init__(self, bars: Dict[str, pd.DataFrame], lookback: int = 60,
                 max_weight: float = 0.20, min_obs: int = 30,
                 name: str = 'InverseVol'):
        self.returns = _returns_panel(bars)
        self.lookback = lookback
        self.max_weight = max_weight
        self.min_obs = min_obs
        self.name = name

    def target_weights(self, asof) -> Dict[str, float]:
        hist = self.returns.loc[self.returns.index <= asof].tail(self.lookback)
        if hist.empty:
            return {}
        vol = hist.std(ddof=1)
        vol = vol[(hist.notna().sum() >= self.min_obs) & (vol > 0)]
        if vol.empty:
            return {}
        inv = 1.0 / vol
        w = inv / inv.sum()
        # Cap and redistribute by water-filling rather than clip-and-renormalise,
        # which would push capped names back over the cap.
        for _ in range(50):
            over = w > self.max_weight
            if not over.any():
                break
            excess = float((w[over] - self.max_weight).sum())
            w[over] = self.max_weight
            free = ~over
            if not free.any() or w[free].sum() <= 0:
                break
            w[free] = w[free] + excess * w[free] / w[free].sum()
        return {s: float(v) for s, v in w.items() if v > 0}


class RandomK:
    """
    The null hypothesis: K names drawn at random each rebalance, equal weighted.

    Drawn fresh at every rebalance, so it pays realistic turnover and is not a
    lucky fixed basket. Run a few thousand of these and you have the distribution
    any selection model has to beat.
    """
    def __init__(self, symbols: Sequence[str], k: int, seed: int,
                 name: Optional[str] = None):
        self.symbols = list(symbols)
        self.k = min(int(k), len(self.symbols))
        self.rng = np.random.default_rng(seed)
        self.name = name or f'Random{k}#{seed}'

    def target_weights(self, asof) -> Dict[str, float]:
        picks = self.rng.choice(len(self.symbols), size=self.k, replace=False)
        w = 1.0 / self.k
        return {self.symbols[i]: w for i in picks}
