"""
Live market data layer.

Fetches OHLCV from Yahoo Finance and computes the indicator snapshots the rest of the
system consumes, entirely in memory. This replaces the previous CSV pipeline, where
`backdata.py` wrote one file per date into `data/historical/` and the apps read them back.

The snapshot schema is unchanged, so the strategies, curation engine and backtests
consume exactly what they did before.

Indicators are computed *as of* each snapshot date, from that date's trailing history
only. They are deliberately not precomputed once over the full series and sliced: a
weekly bar is partial mid-week, so an as-of view and a full-series view disagree on the
most recent bar. Per-date computation is the costlier but faithful choice, and it is
what keeps the snapshots free of lookahead.
"""

import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger("market_data")

# Column order of a snapshot. The strategies require every one of these to be present.
SNAPSHOT_COLUMNS = [
    'date', 'symbol', 'price', 'rsi latest', 'rsi weekly',
    '% change', 'osc latest', 'osc weekly',
    '9ema osc latest', '9ema osc weekly',
    '21ema osc latest', '21ema osc weekly',
    'zscore latest', 'zscore weekly',
    'ma20 latest', 'ma90 latest', 'ma200 latest',
    'ma20 weekly', 'ma90 weekly', 'ma200 weekly',
    'dev20 latest', 'dev20 weekly',
]

DEFAULT_SYMBOLS_FILE = "symbols.txt"
DEFAULT_HISTORY_DAYS = 60      # snapshot dates built by default
DEFAULT_FETCH_PERIOD = "max"   # yfinance period; MA200-weekly wants years of history
MAX_STALE_TRADING_DAYS = 10    # drop a symbol whose last bar predates the snapshot by more

# Daily bars retained per as-of computation. The longest indicator is a 200-period
# weekly MA, i.e. ~1000 trading days; this leaves headroom while bounding the work for
# symbols with a decade of history.
_TRAILING_BARS = 1500


class LiquidityOscillator:
    """The 'Liquidity Oscillator': a 20-period normalised liquidity-adjusted price."""

    def __init__(self, length: int = 20, impact_window: int = 3):
        if length <= 0 or impact_window <= 0:
            raise ValueError("Length and impact_window must be positive integers.")
        self.length = length
        self.impact_window = impact_window

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        required = {'open', 'high', 'low', 'close', 'volume'}
        if not required.issubset(data.columns) or data.empty:
            return pd.Series(dtype=float)

        df = data.copy()
        df['spread'] = (df['high'] + df['low']) / 2 - df['open']
        df['vol_ma'] = df['volume'].rolling(window=self.length).mean()
        # np.nan, not pd.NA: pd.NA turns the series to object dtype and the rolling mean
        # below then raises DataError, which the old CSV generator caught by skipping the
        # symbol outright. Thinly traded ETFs hit this whenever a 20-day volume window is
        # all zeros, so real symbols were being dropped.
        safe_vol_ma = df['vol_ma'].replace(0, np.nan)
        df['vwap_spread'] = (df['spread'] * df['volume'] / safe_vol_ma).rolling(window=self.length).mean()
        close_shifted = df['close'].shift(self.impact_window)
        df['price_impact'] = ((df['close'] - close_shifted) * df['volume'] / safe_vol_ma).rolling(window=self.length).mean()
        df['liquidity_score'] = df['vwap_spread'] - df['price_impact']
        df['source_value'] = df['close'] + df['liquidity_score']
        lowest = df['source_value'].rolling(window=self.length).min()
        highest = df['source_value'].rolling(window=self.length).max()
        span = (highest - lowest).replace(0, np.nan)
        return (200 * (df['source_value'] - lowest) / span - 100).rename('liquidity_oscillator')


def resample_data(df: pd.DataFrame, rule: str = 'W-FRI') -> pd.DataFrame:
    """Resample daily OHLCV to a coarser timeframe."""
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return pd.DataFrame()
    logic = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
    return df.resample(rule).apply(logic).dropna()


def calculate_rsi(data: pd.DataFrame, period: int = 14) -> Optional[pd.Series]:
    """Wilder-style RSI. Returns None when there is not enough history."""
    if data.empty or 'close' not in data.columns or len(data) < period:
        return None
    delta = data['close'].diff(1)
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    # A flat or purely rising window leaves avg_loss at 0; RSI is 100 if there were
    # gains and neutral if nothing moved at all.
    return rsi.where(avg_loss != 0, np.where(avg_gain > 0, 100.0, 50.0))


def get_snapshot_indicators(symbol_data: pd.DataFrame, symbol: str, snapshot_date: pd.Timestamp,
                            oscillator: LiquidityOscillator) -> Optional[Dict]:
    """Every indicator for one symbol, computed from history up to `snapshot_date`."""
    daily = symbol_data[symbol_data.index <= snapshot_date]
    if daily.empty:
        return None
    daily = daily.iloc[-_TRAILING_BARS:]
    weekly = resample_data(daily, 'W-FRI')

    results: Dict[str, object] = {'symbol': symbol}
    for tf, df in (('latest', daily), ('weekly', weekly)):
        if len(df) < 2:
            continue

        osc = oscillator.calculate(df)
        osc_clean = osc.dropna()
        if not osc_clean.empty:
            results[f'osc {tf}'] = osc.iloc[-1]
            results[f'9ema osc {tf}'] = osc.ewm(span=9).mean().iloc[-1]
            results[f'21ema osc {tf}'] = osc.ewm(span=21).mean().iloc[-1]
            if len(osc_clean) >= 20:
                sma20 = osc.rolling(window=20).mean()
                std20 = osc.rolling(window=20).std()
                if pd.notna(std20.iloc[-1]) and std20.iloc[-1] > 0:
                    results[f'zscore {tf}'] = (osc.iloc[-1] - sma20.iloc[-1]) / std20.iloc[-1]

        rsi = calculate_rsi(df)
        if rsi is not None and not rsi.dropna().empty:
            results[f'rsi {tf}'] = rsi.iloc[-1]

        for period in (20, 90, 200):
            if len(df) >= period:
                results[f'ma{period} {tf}'] = df['close'].rolling(window=period).mean().iloc[-1]
                if period == 20:
                    results[f'dev{period} {tf}'] = df['close'].rolling(window=period).std().iloc[-1]

    results['price'] = daily['close'].iloc[-1]
    if len(daily['close']) > 1:
        results['% change'] = daily['close'].pct_change().iloc[-1] * 100
    # ISO, not the old '%dth %b' which was wrong for 1st/2nd/3rd and dropped the year.
    results['date'] = pd.Timestamp(snapshot_date).strftime('%Y-%m-%d')
    return results


def load_symbols(path: str = DEFAULT_SYMBOLS_FILE) -> List[str]:
    """Universe from a newline-delimited file; '#' comments and blanks ignored."""
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [line.strip().upper() for line in fh
                if line.strip() and not line.strip().startswith('#')]


def fetch_ohlcv(symbols: Sequence[str], period: str = DEFAULT_FETCH_PERIOD) -> Dict[str, pd.DataFrame]:
    """
    Download daily OHLCV and return one lower-cased frame per symbol.

    Symbols Yahoo returns nothing usable for are omitted rather than carried as empties.
    """
    symbols = [s for s in dict.fromkeys(symbols) if s]
    if not symbols:
        return {}

    raw = yf.download(symbols, period=period, progress=False,
                      auto_adjust=True, group_by='column', threads=True)
    if raw is None or raw.empty:
        return {}

    frames: Dict[str, pd.DataFrame] = {}
    fields = ('Open', 'High', 'Low', 'Close', 'Volume')
    for symbol in symbols:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                data = {f.lower(): raw[(f, symbol)] for f in fields}
            else:  # a single symbol comes back with flat columns
                data = {f.lower(): raw[f] for f in fields}
        except KeyError:
            logger.warning("No data returned for %s; skipping.", symbol)
            continue
        frame = pd.DataFrame(data).apply(pd.to_numeric, errors='coerce')
        frame = frame.dropna(subset=['close'])
        if frame.empty:
            logger.warning("No usable closes for %s; skipping.", symbol)
            continue
        frame['volume'] = frame['volume'].fillna(0)
        frames[symbol] = frame.sort_index()
    return frames


def build_snapshots(symbols: Optional[Sequence[str]] = None,
                    history_days: int = DEFAULT_HISTORY_DAYS,
                    period: str = DEFAULT_FETCH_PERIOD,
                    frames: Optional[Dict[str, pd.DataFrame]] = None,
                    progress=None) -> List[Tuple[datetime, pd.DataFrame]]:
    """
    Build `history_days` indicator snapshots, newest last.

    Returns the same shape the CSV loader did: [(date, snapshot_df), ...] sorted by date.
    Pass `frames` to supply OHLCV directly and skip the network. `progress` is called
    with (fraction, text) if given.
    """
    if frames is None:
        frames = fetch_ohlcv(symbols or load_symbols(), period)
    if not frames:
        return []

    # Trading calendar: the union of every symbol's dates, so a symbol that did not
    # trade on a given day simply carries its prior bar into that day's snapshot.
    all_dates = pd.DatetimeIndex(sorted(set().union(*(f.index for f in frames.values()))))
    if all_dates.empty:
        return []
    snapshot_dates = all_dates[-max(1, int(history_days)):]

    oscillator = LiquidityOscillator(length=20, impact_window=3)
    snapshots: List[Tuple[datetime, pd.DataFrame]] = []
    total = len(snapshot_dates)

    for i, snapshot_date in enumerate(snapshot_dates):
        if progress is not None:
            progress((i + 1) / total, f"Building snapshot {i + 1}/{total} ({snapshot_date.date()})")
        rows = []
        for symbol, frame in frames.items():
            upto = frame.index[frame.index <= snapshot_date]
            if upto.empty:
                continue
            # A delisted or halted symbol would otherwise carry its last traded price
            # forward for ever and look like a live holding.
            staleness = all_dates[(all_dates > upto[-1]) & (all_dates <= snapshot_date)]
            if len(staleness) > MAX_STALE_TRADING_DAYS:
                continue
            row = get_snapshot_indicators(frame, symbol, snapshot_date, oscillator)
            if row is not None:
                rows.append(row)
        if not rows:
            continue
        snap = pd.DataFrame(rows)
        for col in SNAPSHOT_COLUMNS:
            if col not in snap.columns:
                snap[col] = np.nan
        snap = snap[SNAPSHOT_COLUMNS]
        snap = snap[snap['price'].notna() & (snap['price'] > 0)]
        if not snap.empty:
            snapshots.append((snapshot_date.to_pydatetime(), snap.reset_index(drop=True)))

    return snapshots


def coverage_report(frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Per-symbol history depth, so missing long-horizon indicators are visible.

    A 200-period weekly MA needs roughly 1000 daily bars; symbols below that get a
    fallback value from the strategies' data cleaning rather than a real reading.
    """
    rows = []
    for symbol, frame in sorted(frames.items()):
        bars = len(frame)
        rows.append({
            'symbol': symbol,
            'daily bars': bars,
            'first': frame.index[0].date() if bars else None,
            'last': frame.index[-1].date() if bars else None,
            'ma200 daily': 'yes' if bars >= 200 else 'no',
            'ma200 weekly': 'yes' if bars >= 1000 else 'no',
        })
    return pd.DataFrame(rows)
