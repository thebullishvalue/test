# Pragati — Quantitative Portfolio Curation System

A Streamlit suite for building, backtesting and tuning rule-based equity/ETF
portfolios from daily indicator snapshots.

## Contents

| File | Purpose |
| --- | --- |
| `app.py` | Core application and strategy library, and the single source of truth for shared configuration. Defines the `BaseStrategy` subclasses (PR, CL1–CL3, MomentumMasters, VolatilitySurfer, MOM1, MOM2), the `STRATEGY_REGISTRY` and `PORTFOLIO_STYLES` the other apps import, market-regime detection, performance evaluation and final portfolio curation. |
| `backtest.py` | Backtest engine. Two modes: *Backtest Simulation* (full Pragati system or individual strategies, SIP or lumpsum) and *Lookback Sensitivity Analysis* (A/D-ratio threshold or a target date). |
| `lookback.py` | Standalone lookback-period optimizer — sweeps training-window lengths and plots performance sensitivity to find a robust region. |
| `backdata.py` | Snapshot generator. Downloads OHLCV from Yahoo Finance and writes one indicator CSV per trading day into `data/historical/`, plus a zip bundle. |
| `symbols.txt` | Default ticker universe (30 Indian ETFs, `.NS` suffix). |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Generate the historical data first — the other apps read `data/historical/*.csv`,
one file per date named `YYYY-MM-DD.csv`:

```bash
streamlit run backdata.py
```

Paste the contents of `symbols.txt` into the ticker box, pick a date range, and
click **Generate Snapshots**.

Then run any of the apps from the repository root (`backtest.py` and `lookback.py`
load `app.py` from the current directory):

```bash
streamlit run app.py         # main curation dashboard
streamlit run backtest.py    # backtesting + sensitivity analysis
streamlit run lookback.py    # lookback optimizer
```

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

## Notes

- `data/` and `system.log` are generated at runtime and are not tracked.
- Indicators are computed on daily and weekly timeframes: RSI, a liquidity
  oscillator with 9/21 EMAs and a 20-period z-score, 20/90/200 moving averages
  and 20-period standard deviation.
- `backdata.py` writes snapshots incrementally and only overwrites files for dates it
  regenerates, so an existing `data/historical/` is preserved across runs.
- Position sizing is bounded to 1%–10% per holding. With fewer than 10 holdings the
  10% cap cannot sum to 100%, so it relaxes to equal weight — the nearest feasible
  allocation.
- Strategy blend weights come from a softmax over each strategy's training Sharpe,
  with the inputs bounded by `SHARPE_SOFTMAX_CLIP` (default 3.0). Unbounded, a wide
  Sharpe spread collapses the blend onto a single strategy; raise it to allow more
  concentration.
