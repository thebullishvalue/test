# Pragati — Quantitative Portfolio Curation System

A Streamlit suite for building, backtesting and tuning rule-based equity/ETF
portfolios from live market data. Indicator snapshots are fetched from Yahoo Finance
and computed in memory on every run — there is no data file to generate or maintain.

## Contents

| File | Purpose |
| --- | --- |
| `app.py` | Core application and strategy library, and the single source of truth for shared configuration. Defines the `BaseStrategy` subclasses (PR, CL1–CL3, MomentumMasters, VolatilitySurfer, MOM1, MOM2), the `STRATEGY_REGISTRY` and `PORTFOLIO_STYLES` the other apps import, market-regime detection, performance evaluation and final portfolio curation. |
| `backtest.py` | Backtest engine. Two modes: *Backtest Simulation* (full Pragati system or individual strategies, SIP or lumpsum) and *Lookback Sensitivity Analysis* (A/D-ratio threshold or a target date). |
| `lookback.py` | Standalone lookback-period optimizer — sweeps training-window lengths and plots performance sensitivity to find a robust region. |
| `market_data.py` | Live data layer. Fetches daily OHLCV from Yahoo Finance and builds the indicator snapshots the rest of the system consumes. |
| `symbols.txt` | Default ticker universe (30 Indian ETFs, `.NS` suffix). Mirrors the holdings in Samhita's `Summary Report.xlsx`, which stores symbols bare; the `.NS` suffix is added here. |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py         # main curation dashboard
streamlit run backtest.py    # backtesting + sensitivity analysis
streamlit run lookback.py    # lookback optimizer
```

Nothing to set up first: each app fetches live data on load. Run them from the
repository root — `backtest.py` and `lookback.py` resolve `app.py` and `symbols.txt`
relative to the working directory.

Edit the universe in `app.py`'s sidebar, or in `symbols.txt` for all three apps. Any
Yahoo Finance ticker works; Indian listings need the `.NS` suffix.

`backtest.py` and `lookback.py` also accept an uploaded A/D-ratio file
(`.xlsx`/`.csv`) with `DATE` (`DD-MM-YYYY`) and `AD_RATIO` columns to select
trigger dates.

## Architecture

`app.py` owns the configuration the whole system shares:

- `STRATEGY_REGISTRY` — maps the canonical strategy name (`PR_v1`, `CL_v1`, `CL2`,
  `CL3`, `MomentumMasters`, `VolatilitySurfer`, `MOM_v1`, `MOM_v2`) to its class.
- `PORTFOLIO_STYLES` — the three investment styles, their market mixes and the
  rationale for each mix's membership.
- `build_strategies(names)` — instantiates strategies by name, raising on unknown names.
- `resolve_mix(style, mix_name)` — returns a mix's strategies, accepting mix labels
  with or without their emoji prefix (`get_market_mix_suggestion_v3` returns them with).

`backtest.py` and `lookback.py` load `app.py` as a module (bound to `core`) and use
these instead of defining their own copies. They
previously each carried a divergent copy with different strategy keys and different mix
membership, so the three apps were not describing the same system. Add a strategy or
change a mix in `app.py` only.

`get_market_mix_suggestion_v3(historical_data)` returns
`(mix_name, explanation, confidence, details)` — mix name **first**.

`market_data.py` owns data acquisition. `app.load_historical_data(symbols, history_days)`
returns `[(date, snapshot_df), ...]` and is what `backtest.py` and `lookback.py` call;
results are cached for 15 minutes, so one fetch serves a whole session.

Indicators are computed **as of** each snapshot date, from that date's trailing history
only. They are deliberately not precomputed once over the full series and sliced: a
weekly bar is partial mid-week, so an as-of view and a full-series view disagree on the
most recent bar. Per-date computation costs more but keeps the snapshots free of
lookahead.

## Notes

- `system.log` is written at runtime and is not tracked. No data files are produced.
- **History depth drives load time**: roughly 0.4s per snapshot date for 30 symbols, so
  the 60-date default takes about 20s on a cold cache. Training is the slower half —
  `evaluate_historical_performance` walks expanding windows, so a 25-date lookback over
  5 strategies costs around 40s. Both are cached.
- **Long-horizon indicators need long histories.** A 200-period *weekly* MA wants about
  four years of daily bars. Most of the default ETF universe listed more recently than
  that, so those readings fall back to a median proxy via the strategies' data cleaning.
  `app.py`'s sidebar reports per-symbol coverage; treat `ma200 weekly` signals as thin
  for young symbols.
- A symbol whose most recent bar is more than ten trading days before a snapshot date is
  excluded from it, so a delisted or halted instrument cannot carry a stale price forward
  and look like a live holding.
- Indicators are computed on daily and weekly timeframes: RSI, a liquidity
  oscillator with 9/21 EMAs and a 20-period z-score, 20/90/200 moving averages
  and 20-period standard deviation.
- Position sizing is bounded to 1%–10% per holding. With fewer than 10 holdings the
  10% cap cannot sum to 100%, so it relaxes to equal weight — the nearest feasible
  allocation.
- Strategy blend weights come from a softmax over each strategy's training Sharpe,
  standardised first so the result depends on the spread between strategies rather than
  the absolute level. `SHARPE_SOFTMAX_BETA` (default 1.0) sets the temperature in units
  of cross-sectional standard deviations: raise it to concentrate on the leaders, lower
  it to flatten toward equal weight. Annualising a short window lifts every Sharpe into
  the high single digits, which is why the level itself must not matter.
