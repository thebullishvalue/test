# Portfolio

A portfolio system for a 30-ETF Indian universe, with live Yahoo Finance data and
the measurement layer that decides what it does.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Nothing to set up first — no files to generate, no data directory to populate.

---

## What this is

`app.py` allocates across **exposure blocks** at equal risk, holds every available
name inside a block it is allocated to, and scales the whole book toward a
volatility target. It does not try to pick which sector or which name will win.

That is not a preference, it is what the measurement said. The research layer
(`research/`, with full findings in [research/README.md](research/README.md)) built a
walk-forward harness with a positions ledger, real transaction costs and
random-portfolio nulls, then put the previous 15-name curation engine through it:

| | CAGR | Sharpe ±SE | max DD | turnover | cost/yr | vs random-15 |
|---|---|---|---|---|---|---|
| **This system** (BlockRP + vol target) | **15.7%** | **0.78** ±0.65 | −11.0% | 14.5% | 0.39% | — |
| Equal weight, all 30 | 9.2% | 0.25 ±0.65 | −16.7% | 7.1% | 0.39% | 96th pct |
| Previous 15-name engine | 4.0% | −0.10 ±0.65 | −19.5% | 84.0% | 3.15% | **30th pct** |
| NIFTY 50 | 3.0% | −0.18 ±0.65 | −15.8% | 3.2% | 0.03% | 17th pct |

2024-07-01 → 2026-12-07, monthly, net of modelled cost. Three findings drove the
rebuild:

- **Selection was value-destroying.** The old engine returned 7.1% *gross of all
  cost* against equal weight's 9.5%, and sat at the 30th percentile of 2,000 random
  15-name portfolios — slightly worse than the median hat-pick.
- **Breadth is worth ~4pp a year, free.** Random 15-name portfolios returned a
  median 5.1% against equal-weight-30's 9.3%. Concentrating into 15 positions cost
  ~4pp before any skill was in question. So nothing here concentrates.
- **The only real diversification is metals and global equity.** Restrict the
  allocator to the two India blocks and it returns 3.8% with a negative Sharpe. All
  of the measured gain is cross-asset, none of it sector selection.

**Read the CAGR as a structure, not an expectation.** The margin comes largely from
one fact about this window: gold and US equity returned ~30% a year while Indian
equity returned 3%. Risk parity was *positioned* for that structurally, not
predictively. A window where India leads would invert the ranking. And 2.4 years is
all the history that exists — only 8 of these 30 ETFs traded in early 2023 — so the
standard error on a Sharpe of 1.0 here is 0.65. The app says so on its own Proof tab
rather than making you find out.

---

## Contents

| file | role |
|---|---|
| `app.py` | **The system.** Three surfaces: `Today` (the trade list), `Why` (where every weight came from), `Proof` (the record against three benchmarks, with error bars). |
| `config.py` | The committed strategy, plus a changelog in which every value cites the measurement that set it. Read-only in the UI on purpose. |
| `positions.py` | The positions ledger, and the single implementation of the no-trade rule — shared with the backtest so the system you run cannot diverge from the system that was measured. |
| `market_data.py` | Live data layer: fetches daily OHLCV from Yahoo Finance and builds indicator snapshots in memory. |
| `research/` | The measuring instrument: walk-forward engine, cost model, benchmarks, nulls, CLI. See its [README](research/README.md). |
| `symbols.txt` | Ticker universe (30 Indian ETFs, `.NS` suffix). Mirrors the holdings in Samhita's `Summary Report.xlsx`. |
| `engine.py` | The previous 15-name curation engine (8 strategies, softmax blending, regime detection). Kept because `backtest.py` and `lookback.py` run against it and because it is the thing the research layer measures against. Not the system any more. |
| `backtest.py`, `lookback.py` | Legacy tooling for `engine.py`: simulation modes and training-window sensitivity. |
| `tests/` | Four suites. See [tests/README.md](tests/README.md). |

### Legacy apps

```bash
streamlit run engine.py      # previous curation engine
streamlit run backtest.py    # its backtester
streamlit run lookback.py    # its lookback-period optimiser
```

Run these from the repository root — they resolve `engine.py` and `symbols.txt`
relative to the working directory. `engine.py` remains the single source of truth for
`STRATEGY_REGISTRY` and `PORTFOLIO_STYLES`, which the other two import rather than
copying.

---

## How it works

**Layer 1 — allocation across blocks.** The 30 ETFs are grouped by *exposure*, not by
issuer: `india_broad` (4), `india_sector` (22), `metals` (2), `global_equity` (2 —
MON100 and MASPTOP50 are US equity and belong together, not with the Indian sleeves
they sit beside in the sheet). Each block's weight is inverse to its own
equal-weighted portfolio volatility — not to the average volatility of its members,
because a two-name block is not as diversified as a twenty-name one — capped at 50%
and water-filled rather than clipped.

**Layer 2 — full breadth within a block.** Every member with enough trailing history
is held, sized inverse to its own volatility. There is no selection step.

**Volatility target.** The book is scaled toward 10% annualised vol using the
trailing covariance of the target weights, scaled **down only** — never levered.
Currently that means roughly two-thirds invested and one-third in cash, which earns
the short rate.

**The trend gate is off.** A breadth gate (the fraction of a block's members above
their own 200-day average) is implemented and shown on the `Why` tab for information,
but disabled. It nearly doubles turnover and cost drag to buy drawdown protection
that cannot be validated on a window containing no sustained decline. It goes on
after it has been watched through a real one — see `config.CHANGELOG`.

**Implementation.** Monthly rebalance with a no-trade band (the greater of 0.5
percentage points and 20% of the target weight), because turnover is what killed the
previous system. The ledger lives in `portfolio.json`; `PORTFOLIO_FILE` redirects it.

---

## Notes and limits

- **Load time.** The first run fetches ~30 series (a few seconds) and is cached for
  the session. `research/` persists bars under `data/bars`, which the app prefers
  when present.
- **Coverage.** Young listings cannot be sized and are listed as not held on the
  `Why` tab rather than silently dropped: `NIFTYIETF.NS` has 32 bars, `CHEMICAL.NS`
  88. Only 8 of 30 have the ~1,000 bars a 200-period weekly average needs.
- **Not truly point-in-time.** Yahoo serves *currently* adjusted history, so split
  and dividend adjustments are applied retroactively and the backtest sees prices
  nobody could have seen then. Small for broad ETFs, not nil. `research/datastore.py`
  starts accumulating real vintages from today.
- **Spreads are assumed, not measured.** Two published OHLC spread estimators were
  tried and both failed on this universe — Corwin-Schultz returned a negative spread
  on 100% of days for all 30 symbols. Costs use an explicit liquidity-tiered
  assumption that `research.run --sensitivity` stresses from 0× to 4×. Details in
  [research/README.md](research/README.md).
- **Costs assume the ETF STT schedule** — 0.001% on the sell side only, not equity
  delivery's 0.1% both sides. Worth ~20bps a round trip, so worth stating.
