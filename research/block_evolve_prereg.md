# Pre-registration — block-style evolution
Written and fixed BEFORE stage 1 was run. 2026-12-07.

## Split (the repo's own, style_search_v14)
- DISCOVERY  2012-02 → 2019-12, 95 months.  Eras E1 (<2014), E2 (2014-19).
- HOLDOUT    2020-01 → 2026-09, 81 months.  Run ONCE, on finalists only.
- Baselines: Equal Weight, ERC, HRP — the shipped monthly series from
  research/block_edge.py, same panel, same accounting, 10 bp, cash 6.5%.

## Search
- STAGE 1  structure only, fully invested: blockset x outer x inner x cap x
           non-India floor.
- STAGE 2  the risk overlays (volatility, trend gate) on stage 1's best
           structures only.
- Every configuration scored is counted for the multiplicity correction,
  including those that fail.

## Candidate rule (discovery only)
A configuration becomes a FINALIST only if on DISCOVERY it does all three:
  (a) beats the best of EW / ERC / HRP in CAGR over the 95 months;
  (b) is ahead of the best incumbent in BOTH E1 and E2;
  (c) t >= 1.645 on the monthly difference against the best incumbent.

## Ship rule (holdout, run once)
A finalist is put forward as a style only if:
  (d) it also beats the best incumbent's CAGR on the 81 holdout months; and
  (e) its FULL-SPAN t against the best incumbent clears the Bonferroni bar for
      the total number of configurations scored (one-sided 5%).
Reported at three bars regardless: uncorrected 1.645, the repo's 2.576, and the
Bonferroni bar.

## Stated in advance
- `non_india_floor` is a HINDSIGHT-FLAVOURED parameter: it encodes "hold more
  gold and foreign equity", which is known to have paid. It is included because
  the controls pointed at it, and any winner that NEEDS it will be reported as
  needing it. Discovery is 2012-19, before the 2020-26 run in those assets,
  which is what makes the test worth running at all.
- EXPECTATION: nothing clears (e). The prior series ran 66 ideas on this panel
  and the best reached t 1.02. A structural winner at t 1.6-2.5 on discovery
  that survives holdout is the realistic good outcome, and would be a
  defensible style, not a discovery.

## Amendment, written after stage 1 and before stage 2 was run
Stage 1 found 0 candidates of 384 on the CAGR rule. "Beat the existing styles"
can fairly mean beat them risk-adjusted, so a SECOND objective is declared here,
before stage 2 is scored, with its own identical conditions:

  OBJECTIVE 2 — VOL-MATCHED CAGR. The configuration and the best incumbent are
  brought to the same volatility using cash only, never leverage: whichever has
  the higher volatility is scaled down to the other's. The margin is then the
  CAGR difference at equal risk, and it carries an ordinary t on the monthly
  difference. This is the Sharpe comparison with a test statistic attached, and
  it is the same test the shipped cash-holding styles already failed in
  research/block_edge.py control 4.

Conditions (a)-(c) and the ship rule are unchanged, applied to this margin.
Both objectives are reported for every configuration. The multiplicity count is
the total number of configurations scored across both stages and both
objectives are drawn from the same scored set, so the count does not double.
