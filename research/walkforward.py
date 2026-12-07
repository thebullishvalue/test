"""
Walk-forward backtest engine with a positions ledger.

The engine this replaces was stateless: it curated a fresh portfolio from every
snapshot and measured a one-day forward return. With no memory of what was held it
could not compute turnover, so it could not compute cost, so it could not tell you
whether an edge survived being traded. On this universe a full rebalance of a
15-name book costs ~57bps round trip, which at daily frequency is ~143% a year.
Any evaluation without a ledger is measuring a portfolio nobody could own.

So this engine holds units, not weights. It marks to market daily, rebalances on a
schedule, charges cost on executed trades only, and refuses to trade inside a
no-trade band. Everything it reports is net.

A model is anything with `target_weights(asof) -> Dict[str, float]`. It is handed a
date and must answer using only information available on or before it; the engine
does not police that, so each model documents its own point-in-time contract.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol

import numpy as np
import pandas as pd

from .costs import CostModel
from .metrics import Summary, summarise, DEFAULT_RF_ANNUAL, TRADING_DAYS


class TargetModel(Protocol):
    name: str
    def target_weights(self, asof: pd.Timestamp) -> Dict[str, float]: ...


@dataclass
class BacktestConfig:
    capital: float = 2_500_000.0
    rebalance: str = 'ME'        # pandas offset alias; 'ME' = month end
    band_abs: float = 0.005      # ignore drift below 0.5 percentage points
    band_rel: float = 0.20       # ...or below 20% of the target weight
    min_open_weight: float = 0.002  # smallest new position worth opening at all
    rf_annual: float = DEFAULT_RF_ANNUAL
    start: Optional[str] = None
    end: Optional[str] = None


@dataclass
class BacktestResult:
    name: str
    equity: pd.Series
    returns: pd.Series
    turnover: pd.Series          # traded notional / equity, per rebalance
    trades: pd.DataFrame
    total_cost: float
    summary: Summary
    target_weights: pd.DataFrame

    @property
    def cost_drag_annual(self) -> float:
        """Cost as an annualised fraction of average equity -- the honest headline."""
        if self.equity.empty:
            return 0.0
        yrs = len(self.equity) / TRADING_DAYS
        return (self.total_cost / float(self.equity.mean()) / yrs) if yrs > 0 else 0.0


def build_panel(bars: Dict[str, pd.DataFrame], field_name: str = 'close'
                ) -> pd.DataFrame:
    """Close-price panel, dates x symbols. NaN means 'no bar that day'."""
    cols = {s: df.sort_index()[field_name].astype(float)
            for s, df in bars.items() if df is not None and not df.empty}
    return pd.DataFrame(cols).sort_index()


def rebalance_dates(dates: pd.DatetimeIndex, rule: str) -> List[pd.Timestamp]:
    """
    Trading dates on which to rebalance: the last available date in each period,
    plus the first date overall so the book gets invested.
    """
    if len(dates) == 0:
        return []
    s = pd.Series(range(len(dates)), index=dates)
    picks = list(s.groupby(pd.Grouper(freq=rule)).tail(1).index)
    if dates[0] not in picks:
        picks = [dates[0]] + picks
    return sorted(set(picks))


def run_backtest(model: TargetModel, bars: Dict[str, pd.DataFrame],
                 liquidity: Dict[str, pd.Series], config: BacktestConfig,
                 costs: Optional[CostModel] = None,
                 progress: Optional[Callable[[float, str], None]] = None
                 ) -> BacktestResult:
    costs = costs or CostModel()
    panel = build_panel(bars)
    tradeable = panel.notna()
    prices = panel.ffill()

    idx = prices.index
    if config.start:
        idx = idx[idx >= pd.Timestamp(config.start)]
    if config.end:
        idx = idx[idx <= pd.Timestamp(config.end)]
    if len(idx) < 2:
        raise ValueError("backtest window has fewer than two trading days")

    rebals = set(rebalance_dates(idx, config.rebalance))

    units: Dict[str, float] = {}
    cash = float(config.capital)
    # Idle cash earns the short rate. Without this, de-risking is penalised for
    # something no real book suffers -- uninvested money sits in a liquid fund.
    cash_daily = (1.0 + config.rf_annual) ** (1.0 / TRADING_DAYS) - 1.0
    equity_hist, turnover_hist, trade_rows, weight_rows = [], [], [], []

    for n, d in enumerate(idx):
        px = prices.loc[d]
        if n > 0:
            cash *= (1.0 + cash_daily)

        def mark() -> float:
            held = sum(u * float(px.get(s, np.nan))
                       for s, u in units.items()
                       if u and np.isfinite(px.get(s, np.nan)))
            return cash + held

        if d in rebals:
            equity = mark()
            raw = model.target_weights(d) or {}
            # Only names with a real bar today can be traded; renormalise onto them.
            live = {s: max(float(w), 0.0) for s, w in raw.items()
                    if s in prices.columns and bool(tradeable.loc[d].get(s, False))
                    and np.isfinite(px.get(s, np.nan)) and float(px.get(s)) > 0}
            # Normalisation is the MODEL's decision, not the engine's, because the
            # engine cannot tell "I want equal weight across whatever is listed"
            # from "I want 70% invested and 30% in cash". A model that deliberately
            # de-risks sets `renormalise = False`; everything else is scaled to
            # fully invested over the tradeable names, which is what EqualWeight and
            # the rest mean. Getting this wrong is not a rounding error: leaving
            # EqualWeight un-normalised quietly parked 13% of it in cash and
            # improved its Sharpe, flattering the benchmark it is meant to be.
            tot = sum(live.values())
            renormalise = getattr(model, 'renormalise', True)
            if tot > 1.0 or (renormalise and tot > 0):
                targets = {s: w / tot for s, w in live.items()}
            else:
                targets = dict(live)
            weight_rows.append({'date': d, **targets})

            traded_notional = 0.0
            universe = set(targets) | {s for s, u in units.items() if u}
            for s in sorted(universe):
                p = float(px.get(s, np.nan))
                if not np.isfinite(p) or p <= 0:
                    continue
                cur_notional = units.get(s, 0.0) * p
                cur_w = cur_notional / equity if equity > 0 else 0.0
                tgt_w = targets.get(s, 0.0)
                drift = tgt_w - cur_w

                # The band governs REBALANCING, not INITIATION. Applying it to a
                # position that does not exist yet means a wide band leaves the
                # whole book in cash forever and the backtest silently reports a
                # cash return -- which is what the first version of this did.
                if not units.get(s, 0.0):
                    # Opening is governed by its own threshold, not by the band.
                    # Reusing band_abs here meant a wide band blocked initiation
                    # too, leaving the book in cash and reporting a cash return.
                    if tgt_w <= config.min_open_weight:
                        continue          # do not open a dust position
                elif tgt_w == 0.0:
                    if cur_w <= config.band_abs:
                        continue          # do not pay to clear dust
                elif abs(drift) <= max(config.band_abs, config.band_rel * tgt_w):
                    continue

                delta_notional = tgt_w * equity - cur_notional
                if abs(delta_notional) < 1.0:
                    continue
                adv = float(liquidity.get(s, pd.Series(dtype=float)).get(d, np.nan)) \
                    if s in liquidity else np.nan
                side = 'buy' if delta_notional > 0 else 'sell'
                fee = costs.cost(side, delta_notional, adv)
                units[s] = units.get(s, 0.0) + delta_notional / p
                cash -= delta_notional + fee
                traded_notional += abs(delta_notional)
                trade_rows.append({'date': d, 'symbol': s, 'side': side,
                                   'notional': abs(delta_notional), 'cost': fee,
                                   'adv_notional': adv})
            turnover_hist.append({'date': d,
                                  'turnover': traded_notional / equity if equity > 0 else 0.0})

        equity_hist.append({'date': d, 'equity': mark()})
        if progress and (n % 50 == 0 or n == len(idx) - 1):
            progress((n + 1) / len(idx), f"{model.name}: {d.date()}")

    eq = pd.Series({r['date']: r['equity'] for r in equity_hist}).sort_index()
    rets = eq.pct_change().dropna()
    trades = pd.DataFrame(trade_rows)
    return BacktestResult(
        name=getattr(model, 'name', model.__class__.__name__),
        equity=eq, returns=rets,
        turnover=pd.Series({r['date']: r['turnover'] for r in turnover_hist}).sort_index()
        if turnover_hist else pd.Series(dtype=float),
        trades=trades,
        total_cost=float(trades['cost'].sum()) if not trades.empty else 0.0,
        summary=summarise(rets, rf_annual=config.rf_annual),
        target_weights=pd.DataFrame(weight_rows).set_index('date').fillna(0.0)
        if weight_rows else pd.DataFrame(),
    )
