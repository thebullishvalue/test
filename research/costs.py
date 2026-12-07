"""
Transaction costs for Indian ETFs.

Costs are the reason this package exists. The old evaluation re-curated the whole
portfolio every trading day and measured a one-day forward return with zero
friction -- annual turnover in the thousands of percent. Any edge in the selection
model was being spent many times over on costs nobody counted.

Three components, in rising order of how much they matter.

1. Statutory charges. Small, exactly known, asymmetric between buy and sell.
   Note that exchange-traded funds are treated as units of an equity-oriented
   mutual fund for STT -- 0.001% on the sell side only -- NOT as equity delivery
   at 0.1% both sides. That distinction is worth ~20bps a round trip and is large
   enough to change conclusions.

2. Brokerage. Zero at discount brokers for delivery, so zero by default.

3. Spread, and impact when the order is large against the day's turnover. This
   dominates, and it is the one with no published number.

On estimating the spread, a negative result worth recording. We have OHLCV and no
quote data, so the obvious move is an OHLC spread estimator. Two were tried on this
universe and both failed:

  - Corwin-Schultz (2012) returned a negative implied spread on 100% of days for
    every one of the 30 symbols. Indian ETFs gap overnight to track NAV, which
    inflates the two-day range relative to the one-day range and breaks the
    estimator's identifying assumption outright.
  - Abdi-Ranaldo (2017) behaved like unbiased noise -- ~50% positive days -- but
    its 60-day estimates bore no relationship to liquidity: 0bps for NIFTYIETF.NS
    at Rs22cr ADV against 108bps for ITIETF.NS at Rs2cr. The true spread is small
    relative to daily volatility, so it cannot be resolved at any useful window.

So this module does not pretend to estimate the spread. It applies an explicit,
documented assumption by liquidity tier and expects the caller to sweep
`spread_multiple` to see whether a conclusion survives costs being worse than
assumed. A transparent assumption you can stress is worth more than a fabricated
measurement you cannot. `abdi_ranaldo_spread_bps` is kept as a diagnostic only.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ETF_STT_SELL_BPS = 0.1  # 0.001%, sell side only

# Assumed half-spread-inclusive quoted spread by median daily turnover, in bps.
# Indian ETFs trade materially wider of NAV than developed-market equivalents;
# thin ones can sit 50bps+ away. Thresholds are in rupees of median daily turnover.
SPREAD_TIERS: List[Tuple[float, float]] = [
    (100e7, 10.0),   # > Rs100cr/day
    (10e7,  15.0),   # Rs10-100cr
    (2e7,   25.0),   # Rs2-10cr
    (0.5e7, 45.0),   # Rs0.5-2cr
    (0.0,   90.0),   # < Rs0.5cr: assume it is genuinely expensive
]


def tiered_spread_bps(adv_notional: float, tiers=SPREAD_TIERS,
                      unknown_bps: float = 120.0) -> float:
    """Assumed quoted spread in bps for a given median daily turnover."""
    if adv_notional is None or not np.isfinite(adv_notional) or adv_notional <= 0:
        return unknown_bps
    for threshold, bps in tiers:
        if adv_notional >= threshold:
            return bps
    return unknown_bps


@dataclass
class CostModel:
    brokerage_bps: float = 0.0        # discount broker delivery: nil
    exchange_bps: float = 0.297       # NSE transaction charge, 0.00297%
    sebi_bps: float = 0.01            # SEBI turnover fee
    stamp_bps: float = 1.5            # 0.015%, buy side only
    gst_rate: float = 0.18            # on brokerage + exchange + SEBI
    stt_sell_bps: float = ETF_STT_SELL_BPS
    impact_coef: float = 0.5          # bps = impact_coef*100*sqrt(participation)
    spread_multiple: float = 1.0      # stress knob: 2.0 doubles every assumed spread
    unknown_spread_bps: float = 120.0

    def statutory_bps(self, side: str) -> float:
        buy = side.lower().startswith('b')
        taxable = self.brokerage_bps + self.exchange_bps + self.sebi_bps
        return (taxable * (1.0 + self.gst_rate)
                + (self.stamp_bps if buy else 0.0)
                + (0.0 if buy else self.stt_sell_bps))

    def impact_bps(self, notional: float, adv_notional: float) -> float:
        """
        Square-root impact on participation in the day's turnover.

        At 1% of ADV this is 5bps with the default coefficient; at 10%, ~16bps.
        Thin names punish size, which is exactly the behaviour a 30-ETF Indian
        universe needs represented.
        """
        if adv_notional is None or not np.isfinite(adv_notional) or adv_notional <= 0:
            return self.unknown_spread_bps
        return float(self.impact_coef * 100.0
                     * np.sqrt(max(abs(notional) / adv_notional, 0.0)))

    def cost(self, side: str, notional: float, adv_notional: float) -> float:
        """Total cost in currency for one trade."""
        notional = abs(float(notional))
        if notional <= 0:
            return 0.0
        spread = tiered_spread_bps(adv_notional, unknown_bps=self.unknown_spread_bps)
        bps = (self.statutory_bps(side)
               + (spread * self.spread_multiple) / 2.0
               + self.impact_bps(notional, adv_notional))
        return notional * bps / 10_000.0

    def round_trip_bps(self, notional: float, adv_notional: float) -> float:
        """Convenience: round-trip cost in bps, for reporting."""
        if notional <= 0:
            return 0.0
        return (self.cost('buy', notional, adv_notional)
                + self.cost('sell', notional, adv_notional)) / notional * 10_000.0


def build_liquidity(bars: Dict[str, pd.DataFrame], adv_window: int = 20
                    ) -> Dict[str, pd.Series]:
    """
    Per-symbol trailing median daily turnover, shifted so it is knowable at the date.

    Median rather than mean: a single block trade should not make a thin ETF look
    liquid for the next month.
    """
    out = {}
    for sym, df in bars.items():
        if df is None or df.empty:
            continue
        d = df.sort_index()
        turnover = (d['close'].astype(float) * d['volume'].astype(float))
        out[sym] = turnover.rolling(adv_window, min_periods=5).median().shift(1)
    return out


def abdi_ranaldo_spread_bps(high, low, close, window: int = 60) -> pd.Series:
    """
    Abdi-Ranaldo (2017) implied spread. DIAGNOSTIC ONLY -- see the module docstring:
    on this universe its estimates do not correlate with liquidity. Kept so the
    finding can be re-checked rather than taken on trust.
    """
    h, l, c = (np.log(pd.Series(x).astype(float)) for x in (high, low, close))
    eta = (h + l) / 2.0
    s2 = 4.0 * (c - eta) * (c - eta.shift(-1))
    m = s2.rolling(window, min_periods=max(5, window // 3)).mean()
    return np.sqrt(m.clip(lower=0.0)) * 10_000.0
