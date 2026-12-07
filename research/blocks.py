"""
The two-layer allocator.

The measurement work produced three facts that between them determine this design,
and all three argue against trying to be clever.

1. Breadth is worth ~4pp of CAGR a year in this universe, free. Random 15-name
   portfolios returned a median 5.1% against equal-weight-30's 9.3%. So this model
   holds every name in a block it is allocated to. It never picks 15 of 30.

2. Cross-sectional selection could not be validated on 2.4 years of history, and
   the engine's attempt at it was value-destroying even gross of cost. So there is
   no selection layer at all. Nothing here forecasts which sector wins.

3. The only genuine diversification in the list is gold, silver, and US equity.
   Twenty-four of the thirty tickers are slices of the same Indian market,
   correlated 0.7-0.9, and scoring them against each other mostly shuffles noise.
   Allocating *across* the blocks is where the benchmark-relative return is.

So: risk-parity across blocks, each block's exposure gated by its own trend, the
whole thing scaled to a volatility target, and full breadth inside each block.
Three parameters, each with a defensible prior, and no cross-sectional bet.

The trend gate deserves a note. Rather than a threshold on an index level -- which
needs a scale parameter nobody can set honestly -- a block's exposure is the
*fraction of its members trading above their own long moving average*. That is
naturally bounded in [0, 1], needs no scaling, degrades smoothly instead of
flipping, and is a breadth measure, which point 1 says is the thing that matters.

Vol targeting only ever de-risks: the scale factor is capped at 1.0, so there is no
leverage. It is the one construction choice in quantitative finance that has kept
working after publication, and it is where I expect most of the drawdown reduction
to come from.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# Blocks, by what the holding actually exposes you to rather than by issuer.
# MASPTOP50 (S&P 500 top 50) and MON100 (NASDAQ 100) are US equity and belong with
# each other, not with the Indian sector sleeves they sit beside in the sheet.
BLOCKS: Dict[str, List[str]] = {
    'india_broad': [
        'NIFTYIETF.NS', 'MONIFTY500.NS', 'MIDCAPIETF.NS', 'MOSMALL250.NS',
    ],
    'india_sector': [
        'AUTOIETF.NS', 'COMMOIETF.NS', 'CONSUMIETF.NS', 'CPSEETF.NS',
        'ECAPINSURE.NS', 'EVINDIA.NS', 'FINIETF.NS', 'FMCGIETF.NS',
        'HEALTHIETF.NS', 'INFRAIETF.NS', 'ITIETF.NS', 'MAKEINDIA.NS',
        'METALIETF.NS', 'MNC.NS', 'MODEFENCE.NS', 'MOREALTY.NS', 'OILIETF.NS',
        'PSUBNKIETF.NS', 'PVTBANIETF.NS', 'TNIDETF.NS', 'GROWWPOWER.NS',
        'CHEMICAL.NS',
    ],
    'metals': ['GOLDIETF.NS', 'SILVERIETF.NS'],
    'global_equity': ['MON100.NS', 'MASPTOP50.NS'],
}


def block_of(symbol: str, blocks: Dict[str, List[str]] = BLOCKS) -> Optional[str]:
    for name, members in blocks.items():
        if symbol in members:
            return name
    return None


def unclassified(symbols: Sequence[str],
                 blocks: Dict[str, List[str]] = BLOCKS) -> List[str]:
    """Symbols the block map does not cover. Should be empty; checked by tests."""
    known = {s for ms in blocks.values() for s in ms}
    return [s for s in symbols if s not in known]


class TwoLayer:
    """
    Layer 1 allocates across blocks; layer 2 holds every available name inside one.

    Point-in-time contract: every input is a trailing window ending at `asof`.

    Parameters
    ----------
    vol_lookback   : window for volatility and the risk-parity weights.
    trend_lookback : moving-average length for the breadth gate.
    target_vol     : annualised portfolio volatility to scale toward. 10% is
                     deliberately below the ~14% an all-equity book here runs at,
                     so the model spends time partly in cash.
    max_block      : cap on any single block, so risk parity cannot put the book
                     in two gold ETFs.
    within         : 'inverse_vol' or 'equal' sizing inside a block.
    """

    def __init__(self, bars: Dict[str, pd.DataFrame],
                 blocks: Dict[str, List[str]] = BLOCKS,
                 vol_lookback: int = 60, trend_lookback: int = 200,
                 target_vol: float = 0.10, max_block: float = 0.50,
                 within: str = 'inverse_vol', use_trend: bool = True,
                 use_vol_target: bool = True, min_obs: int = 40,
                 name: str = 'TwoLayer'):
        # This model holds cash on purpose: a gated block's share and anything the
        # vol target gives up must NOT be pushed back into the remaining names.
        self.renormalise = False
        self.blocks = blocks
        self.vol_lookback = int(vol_lookback)
        self.trend_lookback = int(trend_lookback)
        self.target_vol = float(target_vol)
        self.max_block = float(max_block)
        self.within = within
        self.use_trend = bool(use_trend)
        self.use_vol_target = bool(use_vol_target)
        self.min_obs = int(min_obs)
        self.name = name

        closes = {s: df.sort_index()['close'].astype(float)
                  for s, df in bars.items() if df is not None and not df.empty}
        self.close = pd.DataFrame(closes).sort_index()
        self.rets = self.close.pct_change()

    # ---- helpers -------------------------------------------------------------
    def _available(self, asof) -> Dict[str, List[str]]:
        """Block members with enough trailing history to size at all."""
        hist = self.rets.loc[self.rets.index <= asof].tail(self.vol_lookback)
        counts = hist.notna().sum()
        out = {}
        for b, members in self.blocks.items():
            live = [s for s in members
                    if s in counts.index and counts[s] >= self.min_obs]
            if live:
                out[b] = live
        return out

    def _vols(self, asof, symbols: Sequence[str]) -> pd.Series:
        hist = self.rets.loc[self.rets.index <= asof].tail(self.vol_lookback)
        cols = [s for s in symbols if s in hist.columns]
        v = hist[cols].std(ddof=1) * np.sqrt(252)
        return v[v > 0]

    def _breadth(self, asof, symbols: Sequence[str]) -> float:
        """Fraction of members trading above their own long moving average."""
        px = self.close.loc[self.close.index <= asof]
        if px.empty:
            return 0.0
        hits, total = 0, 0
        for s in symbols:
            if s not in px.columns:
                continue
            ser = px[s].dropna()
            if len(ser) < max(self.min_obs, 20):
                continue
            ma = ser.tail(self.trend_lookback).mean()
            total += 1
            if float(ser.iloc[-1]) > float(ma):
                hits += 1
        return (hits / total) if total else 0.0

    def _portfolio_vol(self, asof, weights: Dict[str, float]) -> float:
        """Annualised vol of the weighted book, using the trailing covariance."""
        syms = [s for s in weights if s in self.rets.columns]
        if not syms:
            return 0.0
        hist = self.rets.loc[self.rets.index <= asof].tail(self.vol_lookback)[syms]
        hist = hist.dropna(how='all')
        if len(hist) < self.min_obs:
            return 0.0
        cov = hist.cov().fillna(0.0).to_numpy() * 252
        w = np.array([weights[s] for s in syms], dtype=float)
        var = float(w @ cov @ w)
        return float(np.sqrt(max(var, 0.0)))

    # ---- TargetModel ---------------------------------------------------------
    def target_weights(self, asof) -> Dict[str, float]:
        asof = pd.Timestamp(asof)
        avail = self._available(asof)
        if not avail:
            return {}

        # Layer 1: risk parity across blocks, on each block's equal-weighted vol.
        block_vol, block_gate = {}, {}
        for b, members in avail.items():
            v = self._vols(asof, members)
            if v.empty:
                continue
            # Vol of the block held equal-weighted, not the average member vol:
            # a two-name block is not as diversified as a twenty-name one and
            # should not be credited as if it were.
            eq = {s: 1.0 / len(v) for s in v.index}
            bv = self._portfolio_vol(asof, eq)
            if bv <= 0:
                continue
            block_vol[b] = bv
            block_gate[b] = self._breadth(asof, members) if self.use_trend else 1.0
        if not block_vol:
            return {}

        inv = pd.Series({b: 1.0 / v for b, v in block_vol.items()})
        bw = inv / inv.sum()
        # Cap and water-fill, rather than clip-and-renormalise which would push
        # capped blocks back over the cap.
        for _ in range(50):
            over = bw > self.max_block
            if not over.any():
                break
            excess = float((bw[over] - self.max_block).sum())
            bw[over] = self.max_block
            free = ~over
            if not free.any() or bw[free].sum() <= 0:
                break
            bw[free] = bw[free] + excess * bw[free] / bw[free].sum()

        # The gate is a de-risking multiplier, so the book is not forced back to
        # fully invested: what a gated block gives up goes to cash, not to the
        # block that happens to be trending.
        bw = pd.Series({b: float(bw[b]) * float(block_gate.get(b, 1.0))
                        for b in bw.index})

        # Layer 2: full breadth inside each block.
        weights: Dict[str, float] = {}
        for b, w_block in bw.items():
            if w_block <= 0:
                continue
            members = avail[b]
            if self.within == 'equal':
                inner = pd.Series({s: 1.0 / len(members) for s in members})
            else:
                v = self._vols(asof, members)
                if v.empty:
                    continue
                iv = 1.0 / v
                inner = iv / iv.sum()
            for s, iw in inner.items():
                weights[s] = weights.get(s, 0.0) + w_block * float(iw)

        if not weights:
            return {}

        # Volatility target. Scale down only -- no leverage.
        if self.use_vol_target:
            gross = sum(weights.values())
            if gross > 0:
                unit = {s: w / gross for s, w in weights.items()}
                pv = self._portfolio_vol(asof, unit)
                if pv > 0:
                    scale = min(self.target_vol / pv, 1.0)
                    weights = {s: w * scale for s, w in weights.items()}
        return {s: float(w) for s, w in weights.items() if w > 1e-6}
