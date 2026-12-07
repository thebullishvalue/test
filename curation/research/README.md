# Research layer — the measuring instrument

The engine in `app.py` answers *what should I hold?*. This package answers the
question that has to come first: **is that any good?** — net of cost, against
benchmarks that are hard to beat, with error bars wide enough to be believed.

Run it:

```bash
python -m research.run --sync                        # refresh the bar store
python -m research.run --start 2024-07-01            # benchmarks only
python -m research.run --engine --bootstrap 2000     # include the curation engine
python -m research.run --engine --sensitivity        # does it survive worse costs?
python -m research.run --block-shuffle 500           # is the block map arbitrary?
python tests/test_research.py                        # validate the instrument
```

First run builds ~900 snapshots (~4 min) and the engine's per-date cache (~3 min),
both persisted under `data/cache`. Subsequent runs are seconds plus the bootstrap.

---

## Findings

### 1. The old Sharpe ratios of 7.8–13.9 were arithmetic, not a bug

The walk-forward loop in `evaluate_historical_performance` is correctly structured —
it trains on `[:i]`, curates at `i`, and measures at `i+1`, with no lookahead. The
problem is what it measures. With 37 daily observations, a ~6% cumulative return is
compounded up by `(1+r)^(260/37)` to ~50% "annual", then divided by a volatility
estimated from those same 37 days. A Sharpe of 13.9 falls straight out. The number
is real; the setup it describes is not.

Two consequences. First, the standard error at that sample size is ~3.1, so the
figure carries no information. Second, and worse: the strategy blend is chosen *by*
those Sharpes through the softmax, so the allocation was being driven by a ruler
with no markings on it.

`metrics.py` now reports `sharpe_se` beside every Sharpe and subtracts the
risk-free rate, because Sharpe is an excess-return ratio and India's short rate is
a large fraction of what an equity book earns.

### 2. The old evaluation assumed a portfolio nobody could own

It re-curated the whole book from every snapshot and measured a one-day forward
return, with no ledger and therefore no turnover and no cost. A full rebalance of a
15-name book in this universe costs ~57bps round trip. **At daily frequency that is
~143% a year.**

### 3. Spreads cannot be estimated from daily bars here — a negative result

Two OHLC spread estimators were tried and both failed on this universe:

| estimator | outcome |
|---|---|
| Corwin–Schultz (2012) | negative implied spread on **100% of days for all 30 symbols**. Indian ETFs gap overnight to track NAV, inflating the two-day range and breaking the identifying assumption outright. |
| Abdi–Ranaldo (2017) | unbiased-looking (~50% positive days) but uninformative: 0bps for NIFTYIETF.NS at ₹22cr ADV against 108bps for ITIETF.NS at ₹2cr. No relationship to liquidity at any window. |

So `costs.py` does not pretend to measure the spread. It applies an explicit
assumption by liquidity tier and expects `--sensitivity` to sweep it. A transparent
assumption you can stress is worth more than a fabricated measurement you cannot.

### 4. The universe barely exists before 2024

| date | symbols with a bar |
|---|---|
| 2020-01 | 3 |
| 2022-01 | 6 |
| 2023-01 | 8 |
| 2024-01 | 15 |
| 2025-01 | 23 |
| 2026-07 | 28 |

This is the binding constraint on the whole project, and no amount of modelling
gets around it. A backtest with a usable cross-section starts around mid-2024,
which is **~2.4 years**. At a true Sharpe of 1.0 the standard error over that window
is 0.65 — a 95% interval from −0.27 to +2.27. Any ranking of strategies here is
mostly noise, and should be reported as such rather than displayed to two decimals.

### 5. The engine loses to equal weight, and would even for free

Monthly rebalance, 2024-07-01 → 2026-12-07, net of modelled cost:

| model | CAGR | vol | Sharpe ±SE | maxDD | turnover | cost/yr | pctile vs random-15 |
|---|---|---|---|---|---|---|---|
| **EqualWeight (all 30)** | **9.3%** | 14.2% | **0.25** ±0.65 | −16.6% | 7.0% | 0.39% | 96 |
| InverseVol | 8.4% | 13.2% | 0.20 ±0.65 | −15.0% | 9.9% | 0.35% | 93 |
| **Engine (15 names)** | **4.0%** | 13.8% | **−0.10** ±0.65 | −19.5% | **84.0%** | **3.15%** | **30** |
| NIFTY 50 buy & hold | 3.0% | 13.3% | −0.18 ±0.65 | −15.8% | 3.2% | 0.03% | 17 |

Gross/net decomposition separates bad selection from bad implementation:

| scenario | CAGR | Sharpe | turnover | cost/yr |
|---|---|---|---|---|
| Engine, monthly, **gross (zero cost)** | 7.1% | 0.11 | 83.8% | — |
| Engine, monthly, net | 4.0% | −0.10 | 84.0% | 3.15% |
| Engine, quarterly, net | 8.5% | 0.21 | 105.9% | 1.29% |
| EqualWeight, monthly, gross | 9.5% | 0.26 | 7.0% | — |
| EqualWeight, monthly, net | 9.3% | 0.25 | 7.0% | 0.39% |

And across assumed spreads, the gap never closes:

| assumed spread | Engine | EqualWeight | gap |
|---|---|---|---|
| 0× (free) | 6.3% | 9.4% | −3.1pp |
| 1× | 4.0% | 9.3% | −5.3pp |
| 2× | 1.8% | 9.1% | −7.4pp |
| 4× | −2.6% | 8.8% | −11.5pp |

**Two independent problems, and it matters which is which.**

- **Selection is value-destroying.** At zero cost the engine still returns 7.1%
  against equal weight's 9.5%. The strategies are not picking better-than-average
  names, so no amount of cost engineering rescues this.
- **Implementation is ruinous.** 84% turnover *per monthly rebalance* — it replaces
  most of the book every month — for a 3.15%/yr drag against equal weight's 0.39%.

The engine sits at the **30th percentile** of 2,000 random 15-name portfolios: not
merely indistinguishable from picking names out of a hat, but slightly worse than
the median hat-pick.

### 6. Breadth is the biggest free lever in this universe

Bootstrap of 2,000 random 15-name portfolios, net: CAGR p5 1.0%, **median 5.1%**,
p95 9.0%. Equal-weight across all 30 returns 9.3%.

**Holding 30 names instead of 15 is worth ~4pp of CAGR, and it requires no
forecasting at all.** Equal weight's 96th-percentile ranking is not skill — it is
breadth. Which means the system's core design decision, concentrating into 15
positions, costs ~4pp a year before any selection skill is even in question.

### 7. The two-layer allocator: structure beats selection

Built from the three facts above — hold full breadth, do not try to select, allocate
across genuinely different blocks. `blocks.py` groups the 30 ETFs by **exposure**,
not issuer: `india_broad` (4), `india_sector` (22), `metals` (2), `global_equity` (2;
MON100 and MASPTOP50 are US equity and belong together, not with the Indian sleeves
they sit beside in the sheet). Risk parity across blocks, each block's exposure
gated by the *fraction of its members above their own long moving average*, the whole
book scaled toward a volatility target, and every available name held inside a block
it is allocated to. Three parameters, no cross-sectional bet, nothing forecast.

Same window, same costs, monthly:

| model | CAGR | vol | Sharpe ±SE | maxDD | turnover | cost/yr | IR vs EW | avg invested |
|---|---|---|---|---|---|---|---|---|
| **BlockRP** | **19.8%** | 13.0% | **0.97** ±0.65 | −11.6% | 13.5% | 0.33% | **1.56** | 100% |
| BlockRP + vol target | 15.7% | 11.5% | 0.78 ±0.65 | −11.0% | 14.5% | 0.39% | 0.83 | 85% |
| TwoLayer (trend + vol target) | 14.4% | 9.5% | 0.80 ±0.65 | **−7.8%** | 23.1% | 0.64% | 0.43 | 67% |
| EqualWeight30 | 9.2% | 14.2% | 0.25 ±0.65 | −16.7% | 7.1% | 0.39% | 0.00 | 100% |
| InverseVol30 (flat) | 8.5% | 13.2% | 0.21 ±0.65 | −15.0% | 9.9% | 0.35% | −0.36 | 100% |
| NIFTY 50 | 3.0% | 13.3% | −0.18 ±0.65 | −15.8% | 3.2% | 0.03% | −0.75 | 100% |

**Where the return comes from — and it is not sector picking.** Equal-weighted
member CAGR over the window, by block:

| block | CAGR |
|---|---|
| metals | **+29.9%** |
| global_equity | **+33.1%** |
| india_sector | +5.3% |
| india_broad | +3.1% |
| NIFTY 50 | +3.0% |

Dropping blocks is decisive:

| blocks used | CAGR | Sharpe | maxDD |
|---|---|---|---|
| all four | 19.8% | 0.97 | −11.6% |
| no metals | 14.4% | 0.56 | −16.4% |
| India only (broad + sector) | **3.8%** | **−0.11** | −20.7% |

**Inside India the block structure is worth nothing** — India-only returns 3.8% and
a negative Sharpe, the same as everything else India-only. Every bit of the gain is
the cross-asset allocation. That is the thesis confirmed, and confirmed narrowly:
the win is diversification, not insight about sectors.

**The classification is not arbitrary.** The obvious objection is that these blocks
were drawn knowing gold and US equity did well. So the null holds the mechanism
fixed and destroys only the economic grouping: keep the block *sizes* (4/22/2/2),
randomise membership, 500 draws. Shuffled Sharpe lands at p5 −0.06, median 0.18,
p95 0.64. The real map scores 0.97 — the **99.6th percentile**. The grouping carries
information beyond its shape.

Split-half, as a stability check rather than a proof:

| period | BlockRP | EqualWeight30 | IR | t |
|---|---|---|---|---|
| 2024-07 → 2025-09 | 23.1% / 1.33 | 6.8% / 0.09 | 2.12 | 2.4 |
| 2025-10 → 2026-12 | 15.9% / 0.65 | 10.9% / 0.36 | 0.88 | 0.9 |

Consistent in sign, not in magnitude. The second half is not significant on its own.

### What is and is not established

**Established.** Diversifying across genuinely different blocks at equal risk, with
full breadth inside each, beat equal-weight-30 by ~10pp of CAGR and NIFTY by ~17pp
in this window, with a shallower drawdown, at the 99.6th percentile of random
groupings of the same shape. It forecasts nothing; it is structure.

**Not established — do not read 19.8% as an expectation.** It is a draw from a
window in which gold ran +29.9% and US equity +33.1% a year while Indian equity did
+3%. Risk parity was *positioned* for that structurally, not because it predicted
it. A window where India leads would invert the ranking against NIFTY. The defensible
claim is the structure, not the number.

**Not evaluable here.** The trend gate and the vol target both *cost* return in this
window (19.8% → 14.4%) while cutting drawdown (−11.6% → −7.8%) and volatility
(13.0% → 9.5%). They exist to protect against a sustained decline, and this window
contains none — equal weight's worst drawdown was only −16.7%. Their value cannot
be measured on 2.4 years of a rising market, in either direction.

### What I would actually invest with

**BlockRP + vol target**, not the full TwoLayer and not bare BlockRP.

Bare BlockRP has the best backtest numbers and runs fully invested through
everything, which is precisely the exposure this window cannot price. Vol targeting
is cheap insurance — 14.5% turnover for a 0.39%/yr drag, versus 7.1% and 0.39% for
equal weight — and it is the one construction choice that has kept working after
publication.

The trend gate I would leave off for now. It nearly doubles turnover (13.5% → 23.7%)
and the drag (0.33% → 0.66%) to buy drawdown protection that cannot be validated
without a bear market, and breadth-based gates are known to whipsaw. It goes in
after it has been watched through a real decline, not before.

---

## Modules

| file | role |
|---|---|
| `metrics.py` | Annualised metrics with Sharpe standard errors; information ratio vs a benchmark. |
| `costs.py` | Indian ETF costs: statutory charges (ETF STT is 0.001% sell-side, *not* 0.1% both sides), liquidity-tiered spread assumption, square-root impact. |
| `datastore.py` | Local parquet bar store plus `^NSEI`, with a fetch manifest. |
| `walkforward.py` | Backtest engine holding **units, not weights**: daily mark-to-market, scheduled rebalancing, no-trade bands, cost on executed trades only. |
| `models.py` | `EqualWeight`, `InverseVolatility`, `BuyAndHold`, and `RandomK` — the null. |
| `blocks.py` | The two-layer allocator: risk parity across exposure blocks, breadth-gated, vol-targeted, full breadth within a block. |
| `engine_adapter.py` | Puts `app.py` behind the model interface, with a per-date cache that turns the engine's O(n²) evaluation into O(n). |
| `evaluate.py` | Runs the comparisons, the bootstrap, and prints the verdict. |
| `run.py` | CLI. |

### Two caveats on what this can claim

**Not truly point-in-time.** Yahoo serves *currently* adjusted history. Split and
dividend adjustments are applied retroactively, so the backtest sees prices nobody
could have seen. For broad ETFs with no splits the effect is small, but it is not
nil. `datastore.py` starts accumulating genuine vintages from today.

**The engine adapter uses a rolling training window** (250 days) where the engine
uses an expanding one. That is a deliberate change — an expanding window weights
2024 as heavily as last month forever — and it keeps the evaluation linear. The
portfolios handed to `curate_final_portfolio` are otherwise exactly what the engine
would have produced.
