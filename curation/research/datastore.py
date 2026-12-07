"""
Local bar store.

Two jobs. First, speed: a walk-forward run over several years touches the bars
hundreds of times, and re-fetching from Yahoo each time is both slow and rude.
Second, reproducibility: a result you cannot re-derive tomorrow is not a result, so
every sync writes a manifest recording what was fetched and when.

An honest caveat, because it limits what this store can claim. Yahoo serves
*currently* adjusted history, not the prices as they were quoted at the time. Split
and dividend adjustments are applied retroactively across the whole series, so a
backtest reading this store sees adjusted prices that no one could have seen then.
For broad ETFs with no splits the effect is small, but it is not nil and it is not
point-in-time. Genuine point-in-time would need vintage snapshots accumulated
going forward -- which is exactly what this store starts doing from today.
"""

from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from typing import Dict, Iterable, Optional

import pandas as pd

import market_data

STORE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'data', 'bars')
BENCHMARK_SYMBOL = '^NSEI'   # NIFTY 50


def _path(symbol: str) -> str:
    return os.path.join(STORE_DIR, symbol.replace('/', '_') + '.parquet')


def sync(symbols: Optional[Iterable[str]] = None,
         include_benchmark: bool = True,
         period: str = market_data.DEFAULT_FETCH_PERIOD) -> Dict[str, pd.DataFrame]:
    """Fetch and persist daily bars. Returns what was written."""
    syms = list(symbols) if symbols is not None else list(market_data.load_symbols())
    if include_benchmark and BENCHMARK_SYMBOL not in syms:
        syms.append(BENCHMARK_SYMBOL)
    os.makedirs(STORE_DIR, exist_ok=True)

    frames = market_data.fetch_ohlcv(tuple(syms), period)
    manifest = {'fetched_at': datetime.now(timezone.utc).isoformat(),
                'period': period, 'symbols': {}}
    for sym, df in frames.items():
        d = df.sort_index()
        d.to_parquet(_path(sym))
        manifest['symbols'][sym] = {
            'bars': int(len(d)),
            'first': str(d.index[0].date()) if len(d) else None,
            'last': str(d.index[-1].date()) if len(d) else None,
        }
    manifest['missing'] = [s for s in syms if s not in frames]
    with open(os.path.join(STORE_DIR, 'manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=2)
    return frames


def load(symbols: Optional[Iterable[str]] = None) -> Dict[str, pd.DataFrame]:
    """Load persisted bars. Falls back to a live sync if the store is empty."""
    syms = list(symbols) if symbols is not None else list(market_data.load_symbols())
    out = {}
    for sym in syms:
        p = _path(sym)
        if os.path.exists(p):
            out[sym] = pd.read_parquet(p)
    if not out:
        return {s: f for s, f in sync(syms).items() if s in set(syms)}
    return out


def load_benchmark() -> Optional[pd.DataFrame]:
    p = _path(BENCHMARK_SYMBOL)
    if os.path.exists(p):
        return pd.read_parquet(p)
    frames = market_data.fetch_ohlcv((BENCHMARK_SYMBOL,), market_data.DEFAULT_FETCH_PERIOD)
    return frames.get(BENCHMARK_SYMBOL)


def manifest() -> Optional[dict]:
    p = os.path.join(STORE_DIR, 'manifest.json')
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)
