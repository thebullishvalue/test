# Pragati — Quantitative Portfolio Curation System

A Streamlit suite for building, backtesting and tuning rule-based equity/ETF
portfolios from daily indicator snapshots.

## Contents

| File | Purpose |
| --- | --- |
| `pragati.py` | Core application and strategy library. Defines the `BaseStrategy` subclasses (PR, CL1–CL3, MomentumMasters, VolatilitySurfer, MOM1, MOM2), market-regime detection, performance evaluation and final portfolio curation. The other apps import it as a module. |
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

Then run any of the apps from the repository root (they load `pragati.py` from
the current directory):

```bash
streamlit run pragati.py     # main curation dashboard
streamlit run backtest.py    # backtesting + sensitivity analysis
streamlit run lookback.py    # lookback optimizer
```

`backtest.py` and `lookback.py` also accept an uploaded A/D-ratio file
(`.xlsx`/`.csv`) with `DATE` (`DD-MM-YYYY`) and `AD_RATIO` columns to select
trigger dates.

## Notes

- `data/` and `system.log` are generated at runtime and are not tracked.
- Indicators are computed on daily and weekly timeframes: RSI, a liquidity
  oscillator with 9/21 EMAs and a 20-period z-score, 20/90/200 moving averages
  and 20-period standard deviation.
