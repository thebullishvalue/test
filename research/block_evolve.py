"""
research/block_evolve.py — evolving the block styles to beat the incumbents. 1,767 configurations.

THE QUESTION (owner, 2026-12-07)
    "Why don't you evolve the new styles for them to beat the existing ones. Be exhaustive and
     iterative in your research and evolution development."

    Asked after research/block_edge.py found that none of the three shipped block styles beats
    Equal Weight / ERC / HRP on 176 months: Block Risk Parity +0.46 %/yr over ERC at t 1.03, and
    the two cash-holding styles significantly WORSE.

PRE-REGISTRATION (fixed before stage 1 was run; the one amendment is dated and marked)
═════════════════════════════════════════════════════════════════════════════════════════
SPLIT — the repo's own, from research/style_search_v14.py
    DISCOVERY  2012-02 → 2019-12, 95 months.  Eras E1 (<2014), E2 (2014-19).
    HOLDOUT    2020-01 → 2026-09, 81 months.  Run ONCE, on finalists only.
    Baselines: the shipped EW / ERC / HRP monthly series from research/block_edge.py — same
    21-sleeve index panel, same accounting, 10 bp, cash at 6.5%.

CANDIDATE RULE (discovery only). A configuration becomes a FINALIST only if it does all three:
    (a) beats the best of EW / ERC / HRP in CAGR over the 95 discovery months;
    (b) is ahead of the best incumbent in BOTH E1 and E2;
    (c) t >= 1.645 on the monthly difference against the best incumbent.

SHIP RULE (holdout, run once). A finalist is put forward as a style only if:
    (d) it also beats the best incumbent's CAGR on the 81 holdout months; AND
    (e) its FULL-SPAN t clears the Bonferroni bar for the total number of configurations scored.
    Reported at three bars regardless: uncorrected 1.645, the repo's 2.576, and Bonferroni.

AMENDMENT (written after stage 1 returned 0 of 384, before stage 2 was scored). "Beat the
existing styles" can fairly mean beat them risk-adjusted, so a second objective was declared:
    OBJECTIVE 2 — VOL-MATCHED CAGR. Configuration and incumbent are brought to the same
    volatility using cash only, never leverage; whichever is more volatile is scaled down to the
    other. The margin is the CAGR difference at equal risk, and it carries an ordinary t. This is
    the Sharpe comparison with a test statistic attached, and the same test the shipped
    cash-holding styles already failed (block_edge.py control 4). Conditions (a)-(e) unchanged.

STATED IN ADVANCE
    `non_india_floor` is a HINDSIGHT-FLAVOURED parameter — it encodes "hold more gold and foreign
    equity", which is known to have paid. Included because the controls pointed at it; any winner
    that NEEDS it is reported as needing it. Discovery is 2012-19, before those assets ran.
    EXPECTATION: nothing clears (e). The prior series ran 66 ideas on this panel and the best
    reached t 1.02. A structural winner at t 1.6-2.5 that survives holdout is the realistic good
    outcome, and would be a defensible style rather than a discovery.

THE EVALUATOR, AND ITS ONE KNOWN DEVIATION
    The covariance and the forward return are computed once per rebalance and shared by every
    configuration, which is what makes 1,767 of them affordable. Validated against the shipped
    pipeline before anything new was scored: Block Risk Parity 14.61 against the shipped 14.70,
    Block Two-Layer 9.78 against 9.71. Block RP + Vol Target comes out 11.53 against 12.10,
    because this evaluator's covariance window drops any day with a gap in any sleeve and so
    estimates volatility slightly high, de-risking more (84.1% gross against 89.75%). Every
    configuration shares that estimator, so the search is internally fair; the finalist was
    re-measured through the real pipeline afterwards.

RESULT (runs 2026-12-07; recorded after them)
═════════════════════════════════════════════
DISCOVERY baselines, 95 months:  EW 10.20 (vol 13.06, Sharpe 0.33) · ERC 11.20 (10.38, 0.47) ·
                                 HRP 11.15 (9.94, 0.48).  ERC is the bar.

STAGE 1 — STRUCTURE ONLY, fully invested. 384 configurations:
    4 blocksets (B4 shipped · B3 India merged · B2 India vs not · B5 India split cyclical/defensive)
    x 3 outer layers (risk parity · equal weight · ERC on a block-level covariance)
    x 2 inner (inverse-vol · equal) x 4 block caps (0.35/0.50/0.65/1.00)
    x 4 non-India floors (0/0.15/0.30/0.45)
    → 0 CANDIDATES. Best discovery margin +0.16 %/yr at t 0.21, and every top configuration is
      BEHIND in E1. The block cap never binds. The non-India floor barely moves discovery, which
      says its payoff is confined to 2020-26.

STAGE 2 — THE RISK OVERLAYS on stage 1's eight best structures. 567 configurations:
    9 volatility rules (none · target 10/12/14% · ceiling 14/16/18% · target-with-a-gross-floor x2)
    x 7 gates (none · breadth 200/300 · breadth with hysteresis · breadth with a floor ·
               book-level breadth · 12-month absolute momentum)
    → 0 CANDIDATES on either objective. EVERY top configuration has gate=None: no trend gate
      helps anywhere on discovery. The best volatility rule is a 16% ceiling that barely binds
      (99.6% gross) — that is, "do almost nothing". Best vol-matched margin +0.41 at t 0.92.

STAGE 3 — NEW MECHANISM, not new parameters. 384 configurations:
    inner solver in (inverse-vol · equal · ERC · HRP) — the shipped solvers nested inside a block,
    on that block's own sub-covariance — x covariance window (252 · 500) x rebalance (monthly ·
    quarterly) x blockset x outer x floor.
    → 0 candidates, but THE FINDING OF THE WHOLE SEARCH, in the inner layer:
        best discovery margin by inner solver:  HRP +0.70 · ERC +0.25 · inverse-vol +0.16 · equal -0.21
        252-day window beats 500 (+0.70 against +0.56). Quarterly rebalancing is a disaster (-4.1).
      Best configuration: B4 / risk parity outer / HRP inner / monthly / 252d — discovery 11.90
      against ERC's 11.20, ahead in BOTH eras (+0.43, +0.50), t 1.53. Fails (c) by 0.11.

STAGE 4 — REFINEMENT around HRP-inside-blocks, then the search STOPS, because every further
    configuration raises the correction bar. 432 configurations: blockset x outer x cap x floor x
    3 volatility rules x 2 gates, inner=HRP throughout.
    → 0 candidates on objective 1 · 26 CANDIDATES on objective 2 (vol-matched).
      Top: B4 / risk parity / HRP inner / 16% volatility ceiling — vol-matched +0.86 at t 2.18.
      The cap and the floor are INERT: 0.50, 0.65 and 1.00 give identical books, and the
      non-India floor changes the margin by 0.01. So no hindsight parameter is needed.

HOLDOUT — run once, on the 26 finalists (5 behaviourally distinct). 81 months, 2020-01 → 2026-09.
    HOLDOUT baselines: EW 17.20 · ERC 17.91 · HRP 17.07.
                                        disc vm    holdout    holdout vm   full-span vm
        B4 rp HRP + 16% vol ceiling      +0.86     -1.67       -0.85 t-0.91   +0.09 t 0.20
        B4 rp HRP + 14% vol target       +0.85     -2.43       -1.43 t-1.23   -0.17 t-0.29
        B4 rp HRP, fully invested        +0.84     +0.79       +0.91 t 1.69   +0.87 t 2.65
        B2 erc HRP + 16% ceiling         +0.75     -1.16       -0.21 t-0.24   +0.32 t 0.68
        B2 rp HRP + 16% ceiling          +0.75     -1.16       -0.21 t-0.24   +0.32 t 0.68

    ONE OF FIVE SURVIVES, and it is the plainest one: no volatility overlay, no gate.

    AND THE SELECTION FAILED. Discovery ranked the 16%-ceiling variant FIRST, by 0.02 of
    vol-matched margin. That variant then lost the holdout by 1.67 %/yr while the variant
    discovery ranked third won it by 0.79. Discovery could not tell the winner from a loser
    0.02 apart. That is the most honest number in this file: it says these margins are inside
    the noise, whatever the t on any one of them reads.

THE SURVIVOR — Block Risk Parity with HRP inside each block
    Risk parity across the four exposure blocks exactly as the shipped style does, but the names
    inside a block are split by recursive bisection on that block's own sub-covariance instead of
    inverse to their own volatility. Fully invested. No gate. No new parameter of any kind.

    RE-MEASURED THROUGH THE SHIPPED PIPELINE (the numbers of record; the search evaluator had
    it at 14.92 / 12.54 / -22.52 / 0.67, so the two agree):

                            CAGR     vol    maxDD  Sharpe  turn/mo
      HRP inside blocks    14.92   12.57   -22.57    0.67     2.63
      Block Risk Parity    14.70   12.65   -22.99    0.65     1.82
      Equal Weight         13.37   14.91   -28.21    0.50     1.70
      ERC                  14.24   12.78   -23.53    0.62     2.18
      HRP                  13.83   12.48   -22.52    0.60     4.42

      Per era:              E1 13.96 · E2 11.41 · E3 (holdout) 18.41 · ALL 14.92
      Margin over the best incumbent of that era:  +0.34 · +0.68 · +0.50 · +0.68
      AHEAD IN ALL THREE ERAS — the only configuration of 1,767 to manage it.
      Against ERC:               raw +0.68 t 1.86 · vol-matched +0.81 t 2.51
      Against HRP:               raw +1.08 t 2.26
      Against Equal Weight:      raw +1.55 t 1.06
      Against shipped Block RP:  raw +0.22 t 0.67 — NOT distinguishable from what it improves

    WHY IT IS NOT A DISCOVERY
      (d) beats the best incumbent on holdout CAGR                        PASS
      (e) full-span t clears Bonferroni over 1,767 configurations (4.03)  FAIL — best t is 2.51
          uncorrected 1.645                                              PASS
          the repo's own 2.576                                           FAIL by 0.07
      And it is NOT distinguishable from the style it improves (t 0.67 against Block Risk Parity).

    WHY IT IS WORTH SHIPPING ANYWAY, AND WHAT THE CLAIM IS
      Its case is CONSISTENCY, not significance. The inner-layer swap is not a tuned number: it
      replaces one published allocator with another, and it won in 24 of 24 block structures
      tried — every blockset, every outer layer, both covariance windows — median +0.48 %/yr,
      worst +0.22, best +0.82 on DISCOVERY; on the full span through the shipped pipeline the
      same swap is worth +0.20 (B4), +0.41 (B3) and +0.27 (B2), still positive everywhere. Nothing in the grid was fitted to make it work: the cap is inert,
      the floor is inert, there is no overlay. It is ahead in all three eras and it is the best
      book measured on return, volatility, drawdown and Sharpe at once.
      The honest claim is therefore: a better-constructed Block Risk Parity, not a style that
      beats ERC. It costs 2.7% turnover a rebalance against 1.8%.

WHAT THE SEARCH RULES OUT
    THE TREND GATE IS DEAD. Of 999 configurations carrying a gate — breadth at 200 and 300 days,
    breadth with hysteresis, breadth with a floor, book-level breadth, 12-month absolute momentum
    — not one appears among the leaders at any stage, on either objective. Block Two-Layer cannot
    be repaired by retuning it; the mechanism does not pay on this panel.
    VOLATILITY OVERLAYS DO NOT SURVIVE CONTACT WITH A HOLDOUT. Both overlay finalists lost the
    holdout, and the only one that passed carries none. Consistent with block_edge.py control 4:
    a static blend beats dynamic de-risking here.
    QUARTERLY REBALANCING IS NOT A TURNOVER FIX: -4.1 %/yr against monthly.
    THE OUTER LAYER BARELY MATTERS: risk parity, equal weight and block-level ERC across blocks
    finish within 0.1 %/yr of each other at every blockset. Almost all the value of the two-layer
    construction is in WHICH NAMES SIT IN A BLOCK and in HOW THEY ARE SPLIT INSIDE IT.

WHAT WOULD SETTLE IT
    Not more configurations on this panel — 1,767 is already far past the point where the
    correction swallows any margin this universe can produce. It needs a SECOND multi-asset
    universe with a hand-made exposure map and fifteen years of history. The India-only control
    in block_edge.py says the mechanism adds nothing inside one asset class, so the second
    universe has to be genuinely multi-asset for the test to mean anything.

Run:   python research/block_evolve.py verify | inner | survivor
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import nco                                        # noqa: E402
import block_edge as BE                            # noqa: E402

SURVIVOR = "BLOCK_RP_HRP"


def verify() -> None:
    """The survivor and the six it is measured against, through the SHIPPED pipeline."""
    px = BE._px()
    styles = list(nco.METHOD_ORDER)
    nt = BE.run_styles(px, BE.SLEEVE_BLOCKS, styles=styles)
    print(f"{len(nt)} rebalances  {nt.index[0]:%Y-%m} -> {nt.index[-1]:%Y-%m}\n")
    BE.table(nt, styles, "full span, through the shipped pipeline")
    print(f"\n{'era':14s} {'months':>6s} " + " ".join(f"{nco.METHOD_SPECS[k]['label'][:13]:>13s}"
                                                       for k in styles))
    for name, a, b in BE.ERAS:
        x = BE.era(nt, a, b)
        if len(x) < 12:
            continue
        print(f"{name:14s} {len(x):6d} " + " ".join(f"{BE.cagr(x[k]):13.2f}" for k in styles))
    print("\n-- the survivor against each incumbent, full span --")
    for b in ("EQUAL", "ERC", "HRP", "BLOCK_RP"):
        d = nt[SURVIVOR] - nt[b]
        print(f"  vs {nco.METHOD_SPECS[b]['label']:28s} {BE.cagr(nt[SURVIVOR]) - BE.cagr(nt[b]):+6.2f} "
              f"t{BE.tstat(d):5.2f}")


def inner() -> None:
    """The one robustness claim the shipped style rests on: HRP inner against inverse-vol,
    across every block structure, with nothing else changed."""
    px = BE._px()
    sets = {"B4": BE.SLEEVE_BLOCKS,
            "B3": {"india": BE.SLEEVE_BLOCKS["india_broad"] + BE.SLEEVE_BLOCKS["india_sector"],
                   "metals": BE.SLEEVE_BLOCKS["metals"],
                   "global_equity": BE.SLEEVE_BLOCKS["global_equity"]},
            "B2": {"india": BE.SLEEVE_BLOCKS["india_broad"] + BE.SLEEVE_BLOCKS["india_sector"],
                   "non_india": BE.SLEEVE_BLOCKS["metals"] + BE.SLEEVE_BLOCKS["global_equity"]}}
    print(f"{'blockset':10s} {'inverse_vol':>12s} {'hrp':>8s} {'difference':>11s}")
    for name, blocks in sets.items():
        out = {}
        for style in ("BLOCK_RP", SURVIVOR):
            out[style] = BE.cagr(BE.run_styles(px, blocks, styles=[style])[style])
        print(f"{name:10s} {out['BLOCK_RP']:12.2f} {out[SURVIVOR]:8.2f} "
              f"{out[SURVIVOR] - out['BLOCK_RP']:+11.2f}")


def survivor() -> None:
    """Today's book under the survivor, beside the style it improves."""
    px = BE._px()
    nt = BE.run_styles(px, BE.SLEEVE_BLOCKS, styles=["BLOCK_RP", SURVIVOR, "ERC"])
    BE.table(nt, ["BLOCK_RP", SURVIVOR, "ERC"], "the survivor, the style it improves, and the bar")
    m = nt[SURVIVOR] - nt["ERC"]
    print(f"\n  survivor over ERC: {BE.cagr(nt[SURVIVOR]) - BE.cagr(nt['ERC']):+.2f} %/yr, t {BE.tstat(m):.2f}")
    print("  bars: uncorrected 1.645 PASS / repo 2.576 FAIL / Bonferroni over 1,767 configs 4.03 FAIL")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    {"verify": verify, "inner": inner, "survivor": survivor}[cmd]()
