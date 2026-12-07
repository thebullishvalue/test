"""
research/block_edge.py — do the three block styles have an edge? The long test.

THE QUESTION (owner, 2026-12-07)
    "Do the new 3 styles have any edge over existing ones. I remember the original pragyam has index data
     which basically our etf tracks for backtesting purposes. Utilise that and also other universes."

STATUS: THIS IS NOT A PRE-REGISTERED STUDY. The three styles were built and shipped first, on the 30-fund
ETF book (2.4 years), and only then brought here. The headline table was run before the controls were
written, and the controls were chosen after seeing it. Read it as an audit of a shipped style, not as a
discovery run. What it does share with the series is the measurement: the panel, the cost, the return and
turnover accounting and the eras are style_blends'/sip_test's, unchanged, so the numbers sit beside the 66.

WHAT IS GENUINELY OUT OF SAMPLE. Every parameter the three styles carry — the 10% volatility target, the
200-day breadth lookback, the 0.50 block cap, the inverse-vol inner layer — was fixed on the fund book's
2.4 years before this panel was ever built. Nothing here was tuned. The span is 6x longer and contains
2013, 2015-16, 2018, 2020 and 2022; the fund book contained no bear market at all.

THE PANEL (research/sip_test.py pre-registration 2b, rebuilt here unchanged)
    The ETF book through its indices: each fund stands in for the index it tracks, 21 sleeves —
    17 Indian price indices, gold (GOLDBEES), silver and Nasdaq 100 and S&P 500 in rupees — on the NSE
    calendar, research/pragyam_panels.fetch / clean, 10 bp costs. 176 monthly rebalances, 2012-02 → 2026-09.
    The fund book's block map carried onto the sleeves, same shape (3 / 14 / 2 / 2 against the funds'
    4 / 22 / 2 / 2). ^CNXMETAL is Nifty Metal — metal STOCKS — so it sits in india_sector exactly as
    METALIETF does; only gold and silver bullion are `metals`.

    ONE ADDITION to style_blends' accounting, which it did not need: GROSS EXPOSURE. style_blends.raw and
    .cut both renormalise to 1.0, which would scale the volatility targeting silently away. Here cash is a
    real sleeve: it drifts at the risk-free rate and is charged cost when traded, so a 64%-gross book is
    measured as a 64%-gross book. Cash earns 6.5%/yr; the sensitivity to that is reported, and it is large.

    THE PANEL'S OWN BIAS, AND WHICH WAY IT POINTS. The Indian sleeves are price indices — no dividends.
    That understates the return on everything held in equities and therefore FLATTERS every style that
    holds cash. The dividend add-back below is the correction, and it moves the two cash-holding styles
    further down, not up. It is not investable as it stands: it holds indices, not funds.

RESULT (run 2026-12-07; recorded after it)
═══════════════════════════════════════════
176 months, 2012-02 → 2026-09, net of 10 bp, cash at 6.5%. Sharpe is excess over 6.5%.

                                 CAGR     vol    maxDD  Sharpe  turn/mo  gross   names
    Equal Weight                13.37   14.91   -28.21    0.50     1.70   100%    21.0
    Equal Risk Contribution     14.24   12.78   -23.53    0.62     2.18   100%    20.9
    Risk Parity (HRP)           13.83   12.48   -22.52    0.60     4.42   100%    20.9
    Block Risk Parity           14.70   12.65   -22.99    0.65     1.82   100%    20.9
    Block RP + Vol Target       12.10   11.08   -22.99    0.52     2.99  89.8%    20.9
    Block Two-Layer              9.71    7.50   -12.18    0.44    13.03  63.6%    19.5

    Per era (CAGR):            E1 (23m)  E2 (72m)  E3 (81m)
    Equal Weight                   8.73     10.67     17.20
    Equal Risk Contribution       12.72     10.73     17.91
    Risk Parity (HRP)             13.62     10.37     17.07
    Block Risk Parity             11.85     11.20     18.74
    Block RP + Vol Target         10.20     10.74     13.86
    Block Two-Layer                5.84      8.59     11.86

    Monthly difference, full span:        vs EW            vs ERC           vs HRP
    Block Risk Parity               +1.33  t 0.84    +0.46  t 1.03    +0.86  t 1.38
    Block RP + Vol Target           -1.27  t-1.17    -2.15  t-2.52    -1.74  t-1.86
    Block Two-Layer                 -3.65  t-1.76    -4.53  t-2.47    -4.12  t-2.29
    (for scale, on the same panel: ERC over EW +0.88 t 0.58 · HRP over EW +0.47 t 0.08)

VERDICT, STYLE BY STYLE
    BLOCK RISK PARITY — the best book of the six on both CAGR and Sharpe, and NOT DISTINGUISHABLE from ERC.
        +0.46%/yr at t 1.03. The series' bar was t 3.17 (one-sided 5%, Bonferroni over 66 ideas); this does
        not reach even the uncorrected 1.645. It is ahead of the best incumbent in two of three eras (E2, E3)
        and behind in E1, so it passes the series' era test and fails its significance test — the same place
        the Anumaan Tree landed on this panel (+0.64 over ERC, t 1.02), which is not a coincidence: both are
        splitting the foreign and precious-metal sleeves off the Indian cluster.
        It is the cheapest style to run: 1.82%/month turnover against ERC's 2.18 and HRP's 4.42.

    BLOCK RP + VOL TARGET — significantly WORSE than ERC: -2.15%/yr, t -2.52. It does cut volatility
        (11.08 against 12.78) but its Sharpe falls with it (0.52 against 0.62), so the volatility came out
        of the return and more. On the fund book's 2.4 years this style looked like a reasonable trade. Over
        15 years it is not one.

    BLOCK TWO-LAYER — significantly worse again: -4.53%/yr against ERC, t -2.47, at 13.03%/month turnover,
        SIX TIMES Equal Weight's. It buys the one thing it was built to buy — the drawdown halves, -12.18
        against -23.53 — and the price is 4.5 points of CAGR a year and Sharpe 0.44, the worst of the six.
        The breadth gate's cost is now measured; on the fund book it was not.

    THE EARLIER FUND-BOOK FIGURES DO NOT SURVIVE. On the 30 funds over 2.4 years these three read 19.8%/yr
    at Sharpe 0.97, 15.7 at 0.78, and the shallowest drawdown of the three. Two of those three conclusions
    are now contradicted outright. The 2.4-year window was the finding, not the styles.

THE FOUR CONTROLS
 1 IS IT THE BLOCK LAYER, OR JUST VOL TARGETING? An identical external 10% target bolted onto three books:
        Equal Weight + target  9.79  vol 10.88  Sharpe 0.34
        ERC + target          10.84  vol 10.61  Sharpe 0.43
        Block RP + target     11.25  vol 10.51  Sharpe 0.47   over ERC+target +0.41 t 1.13
   The block layer is worth about 0.4%/yr under a common target, and is not significant. Note every
   targeted book has a WORSE Sharpe than its untargeted self (Block RP 0.47 against 0.65): on this span a
   volatility target is a de-risking instrument, not a risk-adjusted improvement.

 2 IS IT THE MECHANISM, OR THE CROSS-ASSET SPLIT? The same six styles over the 17 Indian sleeves alone —
   the block map survives (broad against sector), gold, silver and the two foreign sleeves are gone:
        ERC 12.77 · HRP 12.85 · Block RP 12.50 → over ERC -0.28, t -0.22. THE EDGE IS GONE.
        Block RP + Vol Target 9.41 (-3.37, t -2.44) · Two-Layer 8.42 (-4.35, t -1.69)
   Block Risk Parity's whole margin is the cross-asset split. Inside one asset class the mechanism adds
   nothing measurable. This is the single most important number in the file: it says the styles are not a
   better way to allocate, they are a way of holding gold, silver and foreign equity — which a person can
   also do by choosing that universe and equal-weighting it.

 3 IS THE MAP ITSELF WORTH ANYTHING? 500 shuffled maps, mechanism and block sizes held fixed, membership
   randomised, scored by one covariance per rebalance shared by all 501:
        real map   CAGR 13.90  vol 12.79      null median  CAGR 12.67  vol 14.60
        null 5-95  11.95 to 13.63             null max     14.06
        the real map is at the 98.6th PERCENTILE, and at lower volatility than the median null.
   So the map is a real map, not decoration — it was at the 99.6th percentile on the fund book's 2.4 years
   and holds up at 98.6 over 15. A good map and an indistinguishable style are not in conflict: the map's
   work is diversification, which shows up in the volatility column, not in the return.

 4 THE TEST THE CASH-HOLDING STYLES HAVE TO PASS. Any style lowers volatility by holding cash. So the
   comparison is not against ERC — it is against ERC held at the SAME volatility with the rest in cash,
   an alternative that needs no block map, no volatility estimate and no breadth gate:
        Block RP + Vol Target  12.10 at vol 11.08  │ 88% Block RP + 12% cash  13.75  +1.65  t 2.39
                                                   │ 87% ERC      + 13% cash  13.29  +1.20  t 1.60
        Block Two-Layer         9.71 at vol  7.50  │ 59% Block RP + 41% cash  11.51  +1.80  t 1.67
                                                   │ 59% ERC      + 41% cash  11.21  +1.49  t 1.41
   BOTH CASH-HOLDING STYLES ARE DOMINATED BY A STATIC BLEND. The dynamic machinery — estimating volatility
   each month, gating on breadth — does worse than deciding once how much to hold. Two-Layer keeps one
   genuine advantage: its drawdown is shallower than the static blend's (-12.18 against -13.29), so the
   gate does cut the tail. It costs 1.8%/yr.

SENSITIVITIES
    +1.3%/yr dividends on every sleeve (the price-index correction, which is the honest direction):
        Block RP over ERC +0.46 t 1.03 (unchanged) · Vol Target -2.32 t -2.65 · Two-Layer -5.10 t -2.72
    Cash at 0% instead of 6.5%:
        Block RP 14.70 (unchanged, it holds none) · Vol Target 11.38 Sharpe 0.47 · Two-Layer 7.24 Sharpe 0.13
    The two cash-holding styles' results move by points on an assumption about the cash rate. Block Risk
    Parity's do not move at all, because it is always fully invested.

OTHER UNIVERSES
    The styles decline on every one of them, by design, and the gate was verified firing:
        ETF Index  30 names · 30 in a block · coverage 1.00 · BUILDS
        India Indexes · US Indexes · Commodities · Currency · Crypto — coverage 0.00 · DECLINES
    Control 2 is why this is right rather than merely cautious. With the block map intact but only one
    asset class, the mechanism's edge is -0.28%/yr at t -0.22. A stock index, a currency list or a crypto
    list is one asset class. There is no reason to expect the mechanism to travel, and the measurement on
    the one multi-asset universe available says the edge was never the mechanism.

WHAT THIS MEANS FOR THE SHIPPED SYSTEM
    Nothing here beats the series' bar, so by the series' own rule no new style is justified by these
    numbers. What the three styles are, measured over 15 years rather than 2.4:
        Block Risk Parity      a sound, cheap, fully-invested book, the best of the six on this panel, and
                               statistically indistinguishable from ERC. Defensible to hold; not a
                               discovery. Its honest claim is the turnover and the map, not the return.
        Block RP + Vol Target  worse than ERC on return AND on Sharpe, and worse than holding less ERC.
        Block Two-Layer        worse again, at six times the turnover, buying a halved drawdown for
                               4.5%/yr. Only defensible if drawdown is the only thing being optimised,
                               and even then a static blend gets most of it for less.
    Equal Weight remains the default and the bar. Recommended: keep all three selectable and labelled, and
    leave the honest numbers above in the UI's reach rather than the fund book's 2.4-year figures.

Run:   python research/block_edge.py panel | main | controls | null | blend
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "candidates"))
sys.path.insert(0, os.path.dirname(HERE))

import nco                                        # noqa: E402

CAPITAL, CAP, MIN_NAMES, PANEL = 1e10, 0.10, 10, 400
COST_BPS, RF_ANNUAL, VOL_TARGET, VOL_LB = 10.0, 0.065, 0.10, 252
STYLES = ["EQUAL", "ERC", "HRP", "BLOCK_RP", "BLOCK_RP_VT", "BLOCK_TWO_LAYER"]
ERAS = [("E1", None, "2014-01-01"), ("E2", "2014-01-01", "2020-01-01"),
        ("E3", "2020-01-01", None), ("ALL", None, None)]
PKL = os.path.join(HERE, "block_edge.pkl")

SLEEVE_BLOCKS = {
    "india_broad":   ("NIFTY50", "NIFTY500", "MIDCAP50"),
    "india_sector":  ("BANK", "PSUBANK", "FINSERV", "IT", "FMCG", "AUTO", "PHARMA",
                      "METAL", "ENERGY", "INFRA", "REALTY", "MNC", "CONSUMPTION", "PSE"),
    "metals":        ("GOLD", "SILVER_INR"),
    "global_equity": ("NDX_INR", "SPX_INR"),
}


def _label(k):
    return nco.METHOD_SPECS[k]["label"]


# ── the panel ──────────────────────────────────────────────────────────────────────────────────────
def panel() -> None:
    """Rebuild sip_test's 2b panel: 21 sleeves on the NSE calendar."""
    import pragyam_panels as pp
    import sip_test as S
    frames = pp.fetch(sorted(set(S.SLEEVES.values()) | {"INR=X"}))
    fx = frames.pop("INR=X")["close"]
    hol = pp.holiday_dates(frames)
    cal = frames["^NSEI"].index
    closes, first = {}, {}
    for name, t in S.SLEEVES.items():
        if t not in frames:
            print("  skip (no data):", name, t)
            continue
        d = pp.clean(t, frames[t], hol)
        jump = d["close"].pct_change().abs().iloc[:20]
        if (jump >= 0.6).any():                    # a placeholder price at the head (^NSEMDCP50)
            d = d.loc[jump[jump >= 0.6].index[-1]:]
        if name in S.IN_USD:
            f = fx.reindex(d.index).ffill(limit=5)
            d = d[f.notna()].copy()
            for c in ("open", "high", "low", "close"):
                d[c] = d[c] * f[f.notna()]
        closes[name] = d["close"]
        first[name] = f"{d.index[0]:%Y-%m}"
    px = pd.DataFrame({k: v.reindex(v.index.union(cal)).ffill(limit=5).reindex(cal)
                       for k, v in closes.items()})
    pickle.dump({"px": px, "first": first}, open(os.path.join(HERE, "block_edge_panel.pkl"), "wb"))
    print(f"panel: {px.shape[1]} sleeves x {len(px)} sessions  {px.index[0]:%Y-%m} → {px.index[-1]:%Y-%m}")
    print("first bars:", first)


def _px():
    return pickle.load(open(os.path.join(HERE, "block_edge_panel.pkl"), "rb"))["px"]


# ── the books ──────────────────────────────────────────────────────────────────────────────────────
def weights(hist, method, blocks):
    """A style's book: weights summing to its GROSS exposure, the pipeline's cap applied."""
    nco.ETF_BLOCKS = blocks
    snap = hist[-1][1]
    prices = {s: float(p) for s, p in zip(snap["symbol"], pd.to_numeric(snap["price"], errors="coerce"))
              if np.isfinite(p) and p > 0}
    book = nco.compute_nco_portfolio(hist, prices, CAPITAL, len(prices), method=method, max_pos_pct=1.0)
    if book.empty:
        return pd.Series(dtype=float), 0.0
    gross = float(book.attrs.get("nco_gross_exposure", 1.0))
    w = pd.to_numeric(book["weightage_pct"], errors="coerce")
    w = pd.Series((w / w.sum()).to_numpy(), index=book["symbol"].astype(str).to_numpy())
    w = w[w > 1e-9]
    w = w / w.sum()
    w = pd.Series(nco._apply_cap(w.to_numpy(dtype=float), CAP), index=w.index)   # style_blends.cut
    return w * gross, gross                                                      # then scaled to gross


def _drive(px, book_of, styles, rf_annual=RF_ANNUAL, div_annual=0.0):
    """style_blends.backtest, with cash carried as a real sleeve."""
    cal = px.index
    months = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).first().to_list()
    cols = np.array(px.columns)
    snaps = [(t, pd.DataFrame({"symbol": cols, "price": px.loc[t].to_numpy()})) for t in cal]
    pos = {d: i for i, d in enumerate(cal)}
    rf_m = (1 + rf_annual) ** (1 / 12) - 1
    dv_m = (1 + div_annual) ** (1 / 12) - 1
    rows, prev, started = [], {}, False
    for a, b in zip(months[:-1], months[1:]):
        bk = book_of(snaps, pos, a, styles)
        if not started:
            if min(len(w) for w, _ in bk.values()) < MIN_NAMES:
                continue
            started = True
        ret = (px.loc[b] / px.loc[a] - 1.0) + dv_m
        rec = {"date": a}
        for k, (w, _g) in bk.items():
            r = ret.reindex(w.index).fillna(0.0)
            cash = max(0.0, 1.0 - float(w.sum()))
            rec[k] = float((w * r).sum()) + cash * rf_m
            rec[f"g::{k}"], rec[f"n::{k}"] = float(w.sum()), len(w)
            if k in prev:
                w0, r0, c0 = prev[k]
                d = pd.concat([w0 * (1.0 + r0), pd.Series({"__cash__": c0 * (1.0 + rf_m)})])
                d = d / d.sum()
                cur = pd.concat([w, pd.Series({"__cash__": cash})])
                idx = cur.index.union(d.index)
                rec[f"to::{k}"] = float(0.5 * (cur.reindex(idx, fill_value=0.0)
                                               - d.reindex(idx, fill_value=0.0)).abs().sum())
            prev[k] = (w, r, cash)
        rows.append(rec)
    bt = pd.DataFrame(rows).set_index("date")
    nt = pd.DataFrame(index=bt.index)
    for k in styles:
        nt[k] = bt[k] - bt.get(f"to::{k}", pd.Series(0.0, index=bt.index)).fillna(0.0) * COST_BPS / 1e4
        nt[f"to::{k}"], nt[f"g::{k}"], nt[f"n::{k}"] = bt.get(f"to::{k}"), bt[f"g::{k}"], bt[f"n::{k}"]
    return nt


def run_styles(px, blocks, styles=None, **kw):
    styles = styles or STYLES

    def book_of(snaps, pos, a, ks):
        hist = snaps[max(0, pos[a] - (PANEL - 1)): pos[a] + 1]
        return {k: weights(hist, k, blocks) for k in ks}
    return _drive(px, book_of, styles, **kw)


def run_ext_target(px, blocks, styles, **kw):
    """The same books with ONE external volatility target bolted on, so only the weights differ."""
    lr = np.log(px).diff()

    def book_of(snaps, pos, a, ks):
        hist = snaps[max(0, pos[a] - (PANEL - 1)): pos[a] + 1]
        win = lr.iloc[max(0, pos[a] - VOL_LB + 1): pos[a] + 1]
        out = {}
        for k in ks:
            w, _ = weights(hist, k, blocks)
            if len(w) == 0:
                out[k] = (w, 0.0)
                continue
            sub = win[[c for c in w.index if c in win.columns]].dropna(axis=1, how="all")
            wv = w.reindex(sub.columns).fillna(0.0).to_numpy()
            v = float(np.sqrt(max(wv @ (sub.cov().to_numpy() * 252.0) @ wv, 1e-12)))
            out[k] = (w * min(1.0, VOL_TARGET / v), 1.0)
        return out
    return _drive(px, book_of, styles, **kw)


# ── statistics ─────────────────────────────────────────────────────────────────────────────────────
def cagr(r):
    return float(np.expm1(np.log1p(r).sum() * 12 / len(r)) * 100) if len(r) else np.nan


def mdd(r):
    c = (1 + r).cumprod()
    return float((c / c.cummax() - 1).min() * 100)


def tstat(d):
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) > 2 and d.std() > 0 else np.nan


def sharpe(r, rf_annual=RF_ANNUAL):
    rf_m = (1 + rf_annual) ** (1 / 12) - 1
    return float((r.mean() - rf_m) / r.std() * np.sqrt(12))


def era(nt, a, b):
    m = np.ones(len(nt), bool)
    if a:
        m &= nt.index >= pd.Timestamp(a)
    if b:
        m &= nt.index < pd.Timestamp(b)
    return nt[m]


def table(nt, styles=None, title=""):
    styles = styles or STYLES
    if title:
        print(f"\n── {title} ──")
    print(f"{'style':32s} {'CAGR':>7s} {'vol':>7s} {'maxDD':>8s} {'Sharpe':>7s} {'turn':>6s} {'gross':>7s}")
    for k in styles:
        print(f"{_label(k):32s} {cagr(nt[k]):7.2f} {nt[k].std() * np.sqrt(12) * 100:7.2f} "
              f"{mdd(nt[k]):8.2f} {sharpe(nt[k]):7.2f} {nt['to::' + k].mean() * 100:6.2f} "
              f"{nt['g::' + k].mean() * 100:7.2f}")


# ── the runs ───────────────────────────────────────────────────────────────────────────────────────
def main() -> None:
    nt = run_styles(_px(), SLEEVE_BLOCKS)
    pickle.dump({"main": nt}, open(PKL, "wb"))
    print(f"{len(nt)} rebalances  {nt.index[0]:%Y-%m} → {nt.index[-1]:%Y-%m}")
    print(f"\n{'era':5s} {'months':>6s} " + " ".join(f"{_label(k)[:13]:>13s}" for k in STYLES))
    for name, a, b in ERAS:
        x = era(nt, a, b)
        if len(x) < 12:
            continue
        print(f"{name:5s} {len(x):6d} " + " ".join(f"{cagr(x[k]):13.2f}" for k in STYLES))
    table(nt, title="full span")
    print("\n── monthly difference against each incumbent, full span ──")
    for k in STYLES[3:]:
        cells = [f"{cagr(nt[k]) - cagr(nt[b]):+7.2f} t{tstat(nt[k] - nt[b]):5.2f}" for b in ("EQUAL", "ERC", "HRP")]
        print(f"{_label(k):32s} " + " ".join(f"{c:>18s}" for c in cells))
    for k in ("ERC", "HRP"):
        print(f"{_label(k):32s} vs EQUAL {cagr(nt[k]) - cagr(nt['EQUAL']):+7.2f} t{tstat(nt[k] - nt['EQUAL']):5.2f}")


def controls() -> None:
    px = _px()
    K = ["EQUAL", "ERC", "BLOCK_RP"]
    ntv = run_ext_target(px, SLEEVE_BLOCKS, K)
    table(ntv, K, "control 1 · one external 10% volatility target on three books")
    for b in ("EQUAL", "ERC"):
        print(f"{'  Block RP + target over ' + b:32s} {cagr(ntv['BLOCK_RP']) - cagr(ntv[b]):+7.2f} "
              f"t{tstat(ntv['BLOCK_RP'] - ntv[b]):5.2f}")

    india = list(SLEEVE_BLOCKS["india_broad"]) + list(SLEEVE_BLOCKS["india_sector"])
    ib = {k: SLEEVE_BLOCKS[k] for k in ("india_broad", "india_sector")}
    nti = run_styles(px[india], ib)
    table(nti, title="control 2 · 17 Indian sleeves only, metals and foreign removed")
    for k in STYLES[3:]:
        print(f"{'  ' + _label(k) + ' over ERC':40s} {cagr(nti[k]) - cagr(nti['ERC']):+7.2f} "
              f"t{tstat(nti[k] - nti['ERC']):5.2f}")

    for div, rf, name in ((0.013, RF_ANNUAL, "+1.3%/yr dividends"), (0.0, 0.0, "cash at 0%")):
        nts = run_styles(px, SLEEVE_BLOCKS, div_annual=div, rf_annual=rf)
        table(nts, title=f"sensitivity · {name}")


def null(draws: int = 500) -> None:
    """Control 3 · shuffled maps. One covariance per rebalance, shared by all 501 maps."""
    px = _px()
    cal = px.index
    months = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).first().to_list()
    pos = {d: i for i, d in enumerate(cal)}
    lr = np.log(px).diff()
    steps = []
    for a, b in zip(months[:-1], months[1:]):
        sub = lr.iloc[max(0, pos[a] - VOL_LB + 1): pos[a] + 1].dropna(axis=1, thresh=int(VOL_LB * 0.6)).dropna()
        if sub.shape[1] < MIN_NAMES or len(sub) < 60:
            continue
        names = list(sub.columns)
        steps.append((names, nco.ledoit_wolf(sub.to_numpy(dtype=float)) * 252.0,
                      np.nan_to_num((px.loc[b, names] / px.loc[a, names] - 1.0).to_numpy(dtype=float))))
    print(f"{len(steps)} rebalances")

    def score(mapping):
        rets, prev = [], None
        for names, C, r in steps:
            w = nco.block_weights(C, names, blocks=mapping, max_block=nco.BLOCK_MAX_WEIGHT)
            t = w.sum()
            w = np.full(len(names), 1.0 / len(names)) if t <= 1e-12 else w / t
            g = pd.Series(nco._apply_cap(w, CAP), index=names)
            rr = pd.Series(r, index=names)
            to = 0.0
            if prev is not None:
                w0, r0 = prev
                d = w0 * (1.0 + r0)
                d = d / d.sum()
                idx = g.index.union(d.index)
                to = float(0.5 * (g.reindex(idx, fill_value=0) - d.reindex(idx, fill_value=0)).abs().sum())
            prev = (g, rr)
            rets.append(float((g * rr).sum()) - to * COST_BPS / 1e4)
        s = pd.Series(rets)
        return cagr(s), float(s.std() * np.sqrt(12) * 100)

    real = score(SLEEVE_BLOCKS)
    rng = np.random.default_rng(20261207)
    names_all = [n for mem in SLEEVE_BLOCKS.values() for n in mem]
    sizes = [(k, len(m)) for k, m in SLEEVE_BLOCKS.items()]
    out = []
    for _ in range(draws):
        pool = list(names_all)
        rng.shuffle(pool)
        m, j = {}, 0
        for k, sz in sizes:
            m[k] = tuple(pool[j:j + sz])
            j += sz
        out.append(score(m))
    nc = np.array([x[0] for x in out])
    nv = np.array([x[1] for x in out])
    print(f"\nSHUFFLED-MAP NULL, {draws} draws, block sizes held")
    print(f"  real map      CAGR {real[0]:6.2f}  vol {real[1]:5.2f}")
    print(f"  null median   CAGR {np.median(nc):6.2f}  vol {np.median(nv):5.2f}")
    print(f"  null 5-95     CAGR {np.percentile(nc, 5):6.2f} to {np.percentile(nc, 95):.2f}   max {nc.max():.2f}")
    print(f"  the real map is at the {float((nc < real[0]).mean() * 100):.1f}th percentile")


def blend() -> None:
    """Control 4 · each cash-holding style against an incumbent levered DOWN to its volatility."""
    nt = pickle.load(open(PKL, "rb"))["main"]
    rf_m = (1 + RF_ANNUAL) ** (1 / 12) - 1
    for k in ("BLOCK_RP_VT", "BLOCK_TWO_LAYER"):
        v = nt[k].std() * np.sqrt(12)
        print(f"\n── {_label(k)}, volatility {v * 100:.2f}% ──")
        print(f"{'   the style itself':46s} {cagr(nt[k]):7.2f} {mdd(nt[k]):8.2f} {sharpe(nt[k]):7.2f}")
        for b in ("BLOCK_RP", "ERC", "EQUAL"):
            kk = min(1.0, v / (nt[b].std() * np.sqrt(12)))
            r = nt[b] * kk + rf_m * (1 - kk)
            print(f"{f'   {kk * 100:.0f}% {_label(b)} + {100 - kk * 100:.0f}% cash':46s} "
                  f"{cagr(r):7.2f} {mdd(r):8.2f} {sharpe(r):7.2f}   "
                  f"diff {cagr(r) - cagr(nt[k]):+6.2f} t{tstat(r - nt[k]):5.2f}")


def gate() -> None:
    """Every other universe: the block styles decline, and this is the proof they do."""
    import universe as U
    cases = {
        "ETF Index (the book)": [s.replace(".NS", "") for s in U.ETF_UNIVERSE],
        "India Indexes (Nifty names)": ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN",
                                        "BHARTIARTL", "ITC", "LT", "KOTAKBANK", "AXISBANK", "HINDUNILVR"],
        "US Indexes (Dow names)": list(U.DOW_JONES_TICKERS)[:15],
        "Commodities": list(U.COMMODITY_TICKERS.values())[:12],
        "Currency": list(U.CURRENCY_TICKERS.values())[:10],
        "Crypto": list(U.CRYPTO_TICKERS.values())[:10],
    }
    print(f"{'universe':32s} {'names':>5s} {'in a block':>11s} {'coverage':>9s}  gate")
    for name, syms in cases.items():
        cov = nco.block_coverage(syms)
        inb = sum(1 for s in syms if nco.block_of(s) is not None)
        print(f"{name:32s} {len(syms):5d} {inb:11d} {cov:9.2f}  "
              f"{'BUILDS' if cov >= nco.MIN_BLOCK_COVERAGE else 'DECLINES'}")
    print(f"\nMIN_BLOCK_COVERAGE = {nco.MIN_BLOCK_COVERAGE}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    {"panel": panel, "main": main, "controls": controls, "null": null,
     "blend": blend, "gate": gate}[cmd]()
