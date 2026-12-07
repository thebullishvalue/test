"""
The committed strategy.

These values are deliberately NOT exposed as sidebar controls. Every slider is an
invitation to overfit, and worse, it means the portfolio you see depends on where
you last left a widget -- so two people reading the same screen on the same day can
be looking at different books. The strategy is a decision, recorded here, changed by
a commit with a reason attached. The UI displays it read-only.

The parameters themselves come from the research layer (see research/README.md), and
the reasoning for each is in CHANGELOG below rather than in a docstring, so that the
history of why the strategy is what it is survives.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple

from research.blocks import BLOCKS


@dataclass(frozen=True)
class Strategy:
    name: str

    # --- allocation -------------------------------------------------------------
    blocks: Dict[str, Tuple[str, ...]]
    vol_lookback: int          # trailing window for volatility and risk parity
    trend_lookback: int        # moving average length for the breadth gate
    target_vol: float          # annualised volatility to scale toward
    max_block: float           # cap on any one block
    within: str                # sizing inside a block
    use_trend: bool            # breadth gate on/off
    use_vol_target: bool       # volatility scaling on/off

    # --- implementation ---------------------------------------------------------
    rebalance: str             # pandas offset alias; 'ME' = month end
    band_abs: float            # ignore drift below this, in weight terms
    band_rel: float            # ...or below this fraction of the target
    min_open_weight: float     # smallest new position worth opening

    # --- data and accounting ----------------------------------------------------
    history_days: int          # trailing bars loaded for the allocator
    rf_annual: float           # short rate, for excess-return metrics and cash

    def as_dict(self) -> dict:
        d = asdict(self)
        d['blocks'] = {k: list(v) for k, v in self.blocks.items()}
        return d

    def block_params(self) -> dict:
        """Keyword arguments for research.blocks.TwoLayer."""
        return {'blocks': {k: list(v) for k, v in self.blocks.items()},
                'vol_lookback': self.vol_lookback,
                'trend_lookback': self.trend_lookback,
                'target_vol': self.target_vol,
                'max_block': self.max_block,
                'within': self.within,
                'use_trend': self.use_trend,
                'use_vol_target': self.use_vol_target,
                'name': self.name}


LIVE = Strategy(
    name='BlockRP + VolTarget',
    blocks={k: tuple(v) for k, v in BLOCKS.items()},
    vol_lookback=60,
    trend_lookback=200,
    target_vol=0.10,
    max_block=0.50,
    within='inverse_vol',
    use_trend=False,       # see CHANGELOG 2026-12-07
    use_vol_target=True,
    rebalance='ME',
    band_abs=0.005,
    band_rel=0.20,
    min_open_weight=0.002,
    history_days=400,
    rf_annual=0.065,
)


# Newest first. Every entry says what changed and what evidence moved it, so that a
# future change has to argue with a measurement rather than a preference.
CHANGELOG: List[Tuple[str, str, str]] = [
    (
        '2026-12-07', 'trend gate OFF',
        "The breadth gate nearly doubles turnover (13.5% -> 23.7%) and cost drag "
        "(0.33% -> 0.66%) to buy drawdown protection that cannot be validated on "
        "this history: the 2.4-year window contains no sustained decline, and "
        "equal weight's worst drawdown in it was only -16.7%. Breadth gates are "
        "also known to whipsaw. It goes on after it has been watched through a "
        "real decline, not before.",
    ),
    (
        '2026-12-07', 'vol target ON at 10%',
        "Volatility scaling is cheap insurance: 14.5% turnover for a 0.39%/yr "
        "drag, against equal weight's 7.1% and 0.39%. It cost return in the "
        "measured window (19.8% -> 15.7% CAGR) and cut drawdown (-11.6% -> "
        "-11.0%) and volatility (13.0% -> 11.5%). Bare risk parity runs fully "
        "invested through everything, which is the exposure this window cannot "
        "price. 10% sits below the ~14% an all-equity book here runs at, so the "
        "model spends real time partly in cash.",
    ),
    (
        '2026-12-07', 'no selection layer; full breadth within a block',
        "Random 15-name portfolios returned a median 5.1% CAGR against "
        "equal-weight-30's 9.3%, so concentration costs ~4pp a year with no "
        "forecasting involved. The previous 15-name curation engine scored 4.0% "
        "net and 7.1% gross -- value-destroying even for free -- and sat at the "
        "30th percentile of random portfolios. So nothing here selects.",
    ),
    (
        '2026-12-07', 'risk parity across exposure blocks',
        "24 of the 30 tickers are slices of the same Indian market, correlated "
        "0.7-0.9; the only genuine diversification is metals and US equity. "
        "Restricting the model to the two India blocks returns 3.8% with a "
        "negative Sharpe, so all of the gain is cross-asset. Against 500 random "
        "groupings of identical shape the real classification sits at the 99.6th "
        "percentile.",
    ),
    (
        '2026-12-07', 'monthly rebalance with no-trade bands',
        "The previous evaluation re-curated daily with no ledger. A full "
        "rebalance of a 15-name book here costs ~57bps round trip, which at daily "
        "frequency is ~143% a year.",
    ),
]
