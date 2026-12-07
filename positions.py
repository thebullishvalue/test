"""
The positions ledger, and the one place the no-trade rule lives.

The old system was stateless: it produced a target portfolio with no idea what you
already held, so it could not compute turnover, cost or tax. Measured against the
research harness that cost 3.15% a year in friction. A system you would actually
invest with has to know what it owns.

The rule in `should_trade` is deliberately shared with the backtest engine
(`research.walkforward` imports it). If the live trade list and the backtest applied
their own copies of the band logic, the system you run would quietly stop being the
system that was measured, and nothing would tell you. One implementation, one
behaviour, and a test that asserts the import.
"""

from __future__ import annotations
import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

HOLDINGS_FILE = 'portfolio.json'


def holdings_path(path: Optional[str] = None) -> str:
    """
    Where the ledger lives. `PORTFOLIO_FILE` overrides it.

    Resolved at call time, not bound as a default argument, so a test can redirect
    it without any risk of writing over a real book -- and so a user can keep more
    than one.
    """
    return path or os.environ.get('PORTFOLIO_FILE') or HOLDINGS_FILE


# ---- the no-trade rule ---------------------------------------------------------
def should_trade(current_weight: float, target_weight: float, held: bool,
                 band_abs: float, band_rel: float,
                 min_open_weight: float) -> bool:
    """
    Whether a drift is worth paying to correct.

    Three cases, and the distinction between the first two is load-bearing:

    - Not held yet. The band governs REBALANCING, not INITIATION. Applying it here
      is how an earlier version of the backtest left the whole book in cash and
      reported the cash return as a result. A new position opens if its target
      clears `min_open_weight`, which exists only to avoid dust.
    - Held, target zero. Exit, unless what remains is already dust.
    - Held, target positive. Trade only if the drift exceeds the band.
    """
    if not held:
        return target_weight > min_open_weight
    if target_weight == 0.0:
        return current_weight > band_abs
    return abs(target_weight - current_weight) > max(band_abs,
                                                     band_rel * target_weight)


# ---- persistence ---------------------------------------------------------------
def load_holdings(path: Optional[str] = None) -> Dict[str, float]:
    """Units held per symbol. Absent file means an empty book, not an error."""
    path = holdings_path(path)
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as fh:
            raw = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return {}
    holdings = raw.get('holdings', raw) if isinstance(raw, dict) else {}
    out = {}
    for sym, units in (holdings or {}).items():
        try:
            u = float(units)
        except (TypeError, ValueError):
            continue
        if u > 0:
            out[str(sym)] = u
    return out


def save_holdings(holdings: Dict[str, float], cash: float = 0.0,
                  path: Optional[str] = None) -> None:
    path = holdings_path(path)
    payload = {'holdings': {s: float(u) for s, u in holdings.items() if u > 0},
               'cash': float(cash),
               'updated_at': pd.Timestamp.now().isoformat()}
    with open(path, 'w') as fh:
        json.dump(payload, fh, indent=2)


def load_cash(path: Optional[str] = None) -> float:
    path = holdings_path(path)
    if not os.path.exists(path):
        return 0.0
    try:
        with open(path) as fh:
            raw = json.load(fh)
        return float(raw.get('cash', 0.0)) if isinstance(raw, dict) else 0.0
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        return 0.0


# ---- valuation and the trade list ----------------------------------------------
def value_book(holdings: Dict[str, float], prices: Dict[str, float],
               cash: float = 0.0) -> Tuple[pd.DataFrame, float]:
    """Current book as a frame, plus total equity including cash."""
    rows = []
    for sym, units in sorted(holdings.items()):
        px = prices.get(sym)
        if px is None or not np.isfinite(px):
            rows.append({'symbol': sym, 'units': units, 'price': np.nan,
                         'value': np.nan, 'weight': np.nan})
            continue
        rows.append({'symbol': sym, 'units': units, 'price': float(px),
                     'value': units * float(px)})
    df = pd.DataFrame(rows)
    invested = float(df['value'].sum()) if not df.empty else 0.0
    equity = invested + float(cash)
    if not df.empty and equity > 0:
        df['weight'] = df['value'] / equity
    return df, equity


def plan_trades(holdings: Dict[str, float], prices: Dict[str, float],
                targets: Dict[str, float], equity: float,
                liquidity: Optional[Dict[str, float]] = None,
                costs=None, band_abs: float = 0.005, band_rel: float = 0.20,
                min_open_weight: float = 0.002,
                reserve_cost: bool = True) -> pd.DataFrame:
    """
    The trade list: what to do today, and what it costs.

    Returns every name considered, with `trade` saying whether the band was
    cleared, so the UI can show what was deliberately left alone. That matters --
    a list that silently omits the holds looks like it is asking for more churn
    than it is.

    `reserve_cost` holds back the brokerage. Without it the plan deploys 100% of
    equity and then charges cost on top, which overdraws the account: a first
    version of this put the ledger ~Rs780 short on a Rs25L book, and in a real
    account that is a failed settlement rather than a rounding note. Cost depends
    on notional and notional on cost, so it is solved by one pass at full equity to
    price the trades, then a second against equity net of that cost. One iteration
    converges to well under a basis point.
    """
    from research.costs import CostModel
    costs = costs or CostModel()
    liquidity = liquidity or {}

    if reserve_cost and equity > 0:
        dry = plan_trades(holdings, prices, targets, equity, liquidity, costs,
                          band_abs, band_rel, min_open_weight,
                          reserve_cost=False)
        reserve = float(dry['est_cost'].sum()) if not dry.empty else 0.0
        if reserve > 0:
            equity = max(equity - reserve, 0.0)

    universe = sorted(set(targets) | {s for s, u in holdings.items() if u > 0})
    rows = []
    for sym in universe:
        px = prices.get(sym)
        if px is None or not np.isfinite(px) or px <= 0:
            continue
        units = float(holdings.get(sym, 0.0))
        cur_val = units * float(px)
        cur_w = cur_val / equity if equity > 0 else 0.0
        tgt_w = float(targets.get(sym, 0.0))
        act = should_trade(cur_w, tgt_w, bool(units), band_abs, band_rel,
                           min_open_weight)
        delta_val = (tgt_w * equity - cur_val) if act else 0.0
        adv = liquidity.get(sym, np.nan)
        fee = costs.cost('buy' if delta_val > 0 else 'sell', delta_val, adv) \
            if act and abs(delta_val) >= 1.0 else 0.0
        rows.append({
            'symbol': sym, 'price': float(px), 'units_held': units,
            'weight_now': cur_w, 'weight_target': tgt_w, 'drift': tgt_w - cur_w,
            'trade': bool(act and abs(delta_val) >= 1.0),
            'side': ('BUY' if delta_val > 0 else 'SELL') if act and abs(delta_val) >= 1.0 else 'HOLD',
            'units_delta': (delta_val / float(px)) if act else 0.0,
            'value_delta': delta_val, 'est_cost': fee,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(['trade', 'value_delta'],
                            ascending=[False, False]).reset_index(drop=True)
    return df


def apply_trades(holdings: Dict[str, float], plan: pd.DataFrame,
                 cash: float = 0.0, whole_units: bool = True
                 ) -> Tuple[Dict[str, float], float]:
    """
    Apply a plan to the ledger. ETFs trade in whole units, so round by default and
    let the residual fall to cash rather than pretending fractions were filled.
    """
    out = dict(holdings)
    new_cash = float(cash)
    if plan is None or plan.empty:
        return out, new_cash
    for _, r in plan[plan['trade']].iterrows():
        delta = float(r['units_delta'])
        if whole_units:
            delta = float(np.floor(delta)) if delta > 0 else float(np.ceil(delta))
        if delta == 0:
            continue
        held = out.get(r['symbol'], 0.0) + delta
        if held <= 1e-9:
            out.pop(r['symbol'], None)
            held = 0.0
        else:
            out[r['symbol']] = held
        new_cash -= delta * float(r['price']) + float(r['est_cost'])
    return out, new_cash
