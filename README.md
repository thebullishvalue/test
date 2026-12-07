<div align="center">

# PRAGYAM

**प्रज्ञम्**

Portfolio Curation · Equal Weight · ERC · HRP · Block Risk Parity · Live NSE Data

[![Version](https://img.shields.io/badge/version-13.1.1-2B5FD9)](CHANGELOG.md) [![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](requirements.txt) [![Streamlit](https://img.shields.io/badge/streamlit-1.52.2-FF4B4B)](requirements.txt) [![License](https://img.shields.io/badge/license-proprietary-6B7280)](LICENSE) [![Pragyam Family](https://img.shields.io/badge/pragyam-family-0F1217)](#the-pragyam-family)

</div>

> The system curates a book by measuring how its holdings move together, then shows what each
> one contributes to risk against what it costs in capital.

## Overview

Portfolio curation over a chosen universe — the ETF book by default, or an index,
commodity, crypto or custom list, in seven styles: Equal Weight, Equal Risk
Contribution, Hierarchical Risk Parity, and four **block** allocators that work
across exposure blocks rather than individual names. None of them forecasts a
return; they are built to **spread risk**, not to predict returns.

## What It Does

**Styles**

| Style | Family | Behaviour |
|---|---|---|
| **Equal Weight** *(default)* | baseline | Identical `1/N` per holding. The default because nothing beat it reproducibly; see below. Lowest turnover of any style. |
| **Equal Risk Contribution** | preservation | Solves so every holding contributes the same share of portfolio variance. The preferred risk-reduction style on return: beats HRP on the any-date hit rate in 6 of 6 cells across two stock universes, at about 0.6x its turnover. In-repo (every name held, net, 2007-26): −0.49 %/yr against Equal Weight on Nifty 50 and −1.27 on Dow 30, at volatility 20.1 / 15.3 against 22.2 / 16.5. |
| **Risk Parity (HRP)** | preservation | Clusters by correlation distance, then splits capital by recursive bisection on cluster variance. Inverts no matrix. Averaged over three staggered estimation windows (v12.2). The deepest volatility and drawdown cut of the styles (volatility 18.8 / 14.2, max drawdown −49.3% / −36.4% on Nifty 50 / Dow 30), at −0.54 / −2.47 %/yr against Equal Weight and about 1.7× ERC's turnover. Measured holding every name: at 30 of 50 positions it is the 30 lowest-variance names (19.11 %/yr against 19.56). |
| **Block Risk Parity** | preservation | *ETF universe only.* Risk parity across four **exposure blocks** — Indian broad, Indian sector, precious metals, global equity — then inverse-volatility within each, holding every mapped name. A block's weight is inverse to the volatility of that block held equal-weighted, not to its members' average volatility, so a two-name block is not credited as though it were diversified. **Measured over 15 years** (the 21-sleeve index panel, 176 months to 2026-09, net of 10 bp): 14.70 %/yr at Sharpe 0.65 and max drawdown −23.0%, the best of the six styles on both return and Sharpe, and the cheapest to run at 1.8%/month turnover against ERC's 2.2 and HRP's 4.4 — but **+0.46 %/yr over ERC at t 1.03, which is not significant.** Its whole margin is the cross-asset split: over the 17 Indian sleeves alone it is −0.28 %/yr against ERC at t −0.22. See [research/block_edge.py](research/block_edge.py). |
| **Block Risk Parity (HRP inner)** | preservation | *ETF universe only.* Risk parity across the same four blocks, but the names inside a block are split by **recursive bisection on that block's own sub-covariance** rather than inverse to their own volatility — so four near-identical bank funds and one unrelated one split by correlation structure, not by volatility alone. **The best book of every style measured** over 176 months: 14.92 %/yr, volatility 12.57, max drawdown −22.6%, Sharpe 0.67, and ahead of the best incumbent in **all three eras** (+0.34 / +0.68 / +0.50) — the only one of 1,767 configurations searched to manage that. Against ERC +0.68 %/yr at t 1.86: clears the uncorrected bar, **not** the correction for 1,767 configurations, and **not distinguishable from plain Block Risk Parity** (t 0.67). Its case is consistency, not significance — the inner-layer swap won in 24 of 24 structures tried, and it adds no new parameter. Costs 2.6% turnover a rebalance against 1.8%. See [research/block_evolve.py](research/block_evolve.py). |
| **Block Risk Parity + Vol Target** | preservation | *ETF universe only.* Block risk parity scaled toward 10% annualised volatility, down only — it holds cash and never levers. **Measured over 15 years: significantly worse than ERC** — 12.10 %/yr against 14.24, −2.15 at t −2.52. Volatility does fall (11.1 against 12.8) but Sharpe falls with it (0.52 against 0.62), and it loses to the trivial alternative of holding less of a fully-invested style: 88% Block Risk Parity + 12% cash returns 13.75 at the same volatility and a shallower drawdown (t 2.39). Its figures also move by points on the assumed cash rate. See [research/block_edge.py](research/block_edge.py). |
| **Block Two-Layer** | preservation | *ETF universe only.* Adds a breadth gate: a block's weight scales by the fraction of its members trading above their own 200-day average, and what the gate releases is held as cash rather than pushed into the blocks that remain. **Measured over 15 years: significantly worse again** — 9.71 %/yr against ERC's 14.24, −4.53 at t −2.47, at 13.0%/month turnover, six times Equal Weight's. The gate buys what it was built to buy — the drawdown halves, −12.2 against −23.5 — and the price is 4.5 points of CAGR a year and the worst Sharpe of the six, 0.44. A static 59% Block Risk Parity + 41% cash beats it by 1.80 %/yr at the same volatility. **Defensible only if drawdown is the sole objective.** See [research/block_edge.py](research/block_edge.py). |

Every style travels the identical pipeline — same eligibility filter, same
clustering diagnostics, same risk decomposition — so any difference on screen is
the allocator and nothing else.

The four **Block** styles are confined to the ETF universe, the same way ERC and
HRP are confined to names that have a covariance: they allocate across a hand-made
economic grouping, and there is no equivalent split on a stock index, a currency or
a crypto list. That is the evidence rather than a limitation waiting to be lifted —
holding the mechanism fixed and randomising block membership over 500 draws puts the
real map at the 99.6th percentile, so a block allocation over an *unmapped* universe
would be the shuffled null, which scored at the median. Selecting one on another
universe says so and declines to build. They also rest on 2.4 years of the ETF book
rather than the 2007–26 panel the other three were measured over, which is why they
sit last in the selector and Equal Weight remains the default and the bar.

**Result tabs**

| Tab | Contents |
|---|---|
| **Portfolio** | Holdings with weight, risk share, volatility, independence · risk-profile heatmap · **risk-contribution chart** · cluster correlation matrix |
| **Analytics** | Head-to-head table (book / EW Shadow / benchmark), a **Style Comparison** of the book each of the other two styles builds from the same run, a **Style Attribution** of what each of those books held and what each name added to its return, and benchmark-relationship statistics, over an indexed performance chart |
| **Regime** | 8-factor composite + history. Context only — nothing is conditioned on it |
| **Broker Sync** | Writes curated units into broker order-template JSONs |
| **System** | Configuration, methodology, execution metrics |

## Quick Start

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

**Sidebar:** Analysis Date · Portfolio Style · Universe · Capital · Positions.

## Project Structure

```
app.py          Streamlit UI + 2-phase pipeline
nco.py          Equal Weight / ERC / HRP / Block curation
regime.py       8-factor regime detection (context only)
backdata.py     yfinance fetch + indicator panel
analytics.py    portfolio-vs-benchmark metrics
charts.py       Plotly builders
universe.py     universe resolution
research/       offline evidence harness (not imported by the app)
curation/       the separate 15-name curation engine and its walk-forward
                harness, kept whole (not imported by the app)
```

**Pipeline:** Phase 1 data + regime → Phase 2 curation. About 2s once the panel
is cached.

## Documentation

| Document | What it covers |
|---|---|
| [Guide](docs/GUIDE.md) | Why Equal Weight is the default, reading the Portfolio and Analytics tabs, known limits |
| [Release notes](docs/RELEASE_NOTES.md) | What changed in v11 through v13, and why |
| [Research](research/) | The offline evidence harness behind the ERC and HRP figures (not imported by the app) |
| [Changelog](CHANGELOG.md) | Every release, newest first |
| [Block-style evolution](research/block_evolve.py) | 1,767 configurations searched to make a block style beat the incumbents, on a pre-registered discovery/holdout split. One survivor, and what the search rules out: the trend gate, volatility overlays, quarterly rebalancing. |
| [Block-style edge test](research/block_edge.py) | Whether the three Block styles beat Equal Weight, ERC and HRP, measured over 176 months on the index panel rather than the fund book's 2.4 years, with four controls and the gate check on every other universe. Read this before choosing one. |
| [Curation engine](curation/) | A separate 15-name curation engine with a positions-ledger walk-forward backtester, the harness the three Block styles were measured on, and the negative results that retired it. Independent of this app. |

## The Pragyam Family

Eleven Streamlit applications built on one design system and one set of components, so a
panel, a table, a chart or a number reads the same in each.

| Product | What it is |
|---|---|
| [**Tattva**](https://github.com/thebullishvalue/Tattva) | Cross-asset fair value, with a call only where its own record supports one |
| [**Nishkarsh**](https://github.com/thebullishvalue/Nishkarsh) | Nifty 50 inference: a top-down forecast and bottom-up breadth, read as one |
| [**Arthagati**](https://github.com/thebullishvalue/Arthagati) | Valuation-anchored market sentiment, tested on data it never saw |
| [**Vyapti**](https://github.com/thebullishvalue/Vyapti) | Market breadth: where participation stands, which way it moves, and what that has meant |
| **Pragyam** · *this repository* | Portfolio curation that spreads risk rather than predicting returns |
| [**Sanket**](https://github.com/thebullishvalue/Sanket) | A momentum book to run, and two tested signals to read |
| [**Vaaydo**](https://github.com/thebullishvalue/Vaaydo) | An F&O trade screener on option positioning, with futures tickets |
| [**Anumaan**](https://github.com/thebullishvalue/Indicator) | A chart terminal: calibrated risk, stops and exposure, audited on the chart it is on |
| [**Nivesa**](https://github.com/thebullishvalue/Nivesa) | A bond portfolio ledger: cost, yield, duration and cashflows across accounts |
| [**Samhita**](https://github.com/thebullishvalue/Samhita) | A portfolio tracker: live prices, performance and risk against the benchmark |
| [**Swing**](https://github.com/thebullishvalue/Swing) | A portfolio tracker for the swing book, on the same engine as Samhita |

## License

Proprietary. © 2024–2026 @thebullishvalue. All rights reserved. The source is visible here
for reference only: viewing it grants no right to use, copy, modify or distribute it.
See [LICENSE](LICENSE).

## Disclaimer

Pragyam is a research and decision-support tool, not investment advice. Nothing it shows is
a recommendation to buy or sell any security, and past or measured results do not guarantee
future ones. Every decision made with it is your own. None of its styles forecasts a
return.

---

<div align="center"><sub>© 2024–2026 @thebullishvalue · Part of the Pragyam product family</sub></div>
