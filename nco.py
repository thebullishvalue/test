"""
PRAGYAM — portfolio curation: Equal Weight · ERC · HRP
══════════════════════════════════════════════════════════════════════════════

The system's only curation stack. Three selectable styles (METHOD_ORDER), and every
one travels the same pipeline — eligibility, weights over the allocation universe,
top-N by weight, the per-position cap, integer units, the same risk diagnostics —
so any difference on screen is the weight formula and nothing else:

    EQUAL   1/N. Reads nothing; the default and the bar.
    ERC     equal risk contribution on a shrunk (Ledoit-Wolf) covariance.
    HRP     hierarchical risk parity: recursive bisection on cluster variance.

None of them makes a return forecast of any kind: ERC and HRP select and weight
from the return covariance structure, Equal Weight from nothing. Each is measured
against Equal Weight and the others (METHOD_SPECS[...]["evidence"]; README).

Why covariance rather than forecasts (the risk styles)
──────────────────────────────────────────────────────
Grinold's Fundamental Law bounds excess return from FORECASTING skill at
IR = IC x sqrt(BR) x TC. Measured on the ETF universe that ceiling is ~1%/yr:
average pairwise correlation 0.517 leaves only ~1.9 effective independent bets,
so no amount of signal engineering buys much.

That bound applies to alpha from prediction. It does not apply to the risk styles,
because they predict nothing. They exploit the covariance structure, which is
estimable from a few hundred observations in a way expected returns never are
(López de Prado, "Building Diversified Portfolios that Outperform Out of Sample",
2016; "A Robust Estimator of the Efficient Frontier", 2019). That is why they can
reduce RISK reliably where forecast-driven approaches cannot — but see the
measured results below: they do not deliver excess return either.

Measured on the shipped module across two GENUINELY DISJOINT periods
(2023-12..2024-12 and 2025-01..2026-07, zero overlap):

    HRP vs equal weight:  return -0.96% / -1.23%      (loses in BOTH)
                          volatility 13.81->11.28%, 12.97->10.38%
                          max drawdown -6.89->-4.50%, -7.07->-6.15%
                          Sharpe 1.83->2.14, 0.96->1.07

This is a VOLATILITY-REDUCTION overlay, not an alpha source. It costs about
1%/yr of return and buys roughly a 20% cut in volatility and drawdown; Sharpe
improves because the risk saving outweighs the return cost. Do not size it
expecting excess return.

An earlier nested-window test (2024+ was fully contained in 2023+) reported a
small POSITIVE excess return. That did not survive a disjoint split — a caution
about the window design, not about the method.

HRP beat full Nested Clustered Optimization (NCO) on return, Sharpe and drawdown
in both disjoint windows, and inverts no matrix; NCO is not carried.

Corroboration that the correlation structure carries information beyond
variance alone: plain inverse-VOLATILITY weighting, which ignores correlation
entirely, also lost to equal weight when tested. (That test used the older
nested windows, so treat it as directional only, not as a like-for-like
comparison with the disjoint figures above.)

Why hierarchical
────────────────
Markowitz inverts the covariance matrix, and its condition number explodes when
assets are correlated — small estimation errors become wild weights. HRP inverts
nothing: it orders the matrix by cluster, then splits capital by recursive
bisection using only cluster variances. Ward clustering finds K ~= 3 here at
silhouette ~0.24, independently matching the eigenvalue participation ratio of
2.95 — three real risk clusters inside 30 tickers.

Equal Risk Contribution (ERC) and NCO were both implemented and measured
alongside HRP. In those two windows ERC achieved perfect risk balance (1.00x
against HRP's 1.5-1.7x) and matched HRP on return and Sharpe to within noise;
NCO trailed HRP on return, Sharpe and drawdown in both. ERC has since shipped as
the preferred risk-reduction style on return — it beats HRP on the any-date hit
rate in 6 of 6 cells across two stock universes, at about 0.6x its turnover on
the in-repo harness (METHOD_SPECS["ERC"]); HRP is the deeper volatility and
drawdown cut — and neither beats Equal Weight reproducibly on return.
See CHANGELOG for the figures.

Author: @thebullishvalue
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Minimum return observations before a covariance estimate is trusted: MIN_OBS
# outright, and at least one observation per asset (T >= n). One per asset is a
# floor, not a comfort level: HRP inverts nothing and ERC solves on the
# Ledoit-Wolf-shrunk matrix, so both can run at T/n near 1, but a book estimated
# there is mostly sample noise. compute_nco_portfolio records T/n in
# `nco_obs_per_asset` so the run log can say so.
MIN_OBS = 60
MIN_OBS_PER_ASSET = 1.0

# Cluster-count search range for the silhouette selection.
MAX_CLUSTERS = 8

# Fraction of the lookback a symbol must have data for to be eligible. A symbol
# present for only part of the window would otherwise force a choice between
# dropping every date it is missing (which collapses the sample) or imputing
# returns it never had. Every admitted name's gaps are then dropped for ALL names
# (dropna(how="any")), so this is also the most one late listing can cost the
# whole estimation window: at 0.8 a name listed 50 sessions ago cut every name's
# sample by 20% and left NIFTY SMLCAP 250 with T < n (no HRP or ERC book).
MIN_COVERAGE = 0.95

# A close repeating the one before it in a run of at least this many sessions is
# a dead quote, not a market: yfinance carries NESTLEIND.NS flat from the start of
# its history to Jan 2010 (986 repeats from Jan 2006) and BAJAJ-AUTO.NS flat for 45
# around its 2008 relisting. research/style_blends.py found them; the same rule
# (style_blends.unstale) repairs the research panels.
_DEAD_QUOTE_RUN = 10

# A return column is degenerate, and left out of the estimation universe, when its variance
# is non-finite or zero, when at least half its returns are exactly zero (a frozen series the
# dead-quote rule did not catch: J&KBANK 2016-17, 99.6%), or when its variance is under 1% of
# the universe's median. The last also leaves out a genuinely near-riskless asset — a cash-like
# ETF among equities (~1e-4x), possibly a pegged currency among FX pairs — on purpose: an
# inverse-variance allocator gives it ~99.8% of raw weight, the cap holds it at 10%, and the
# rest of the book comes out flat (HRP becomes equal weight). Clean research universes sit far
# above the line (lowest ratio 0.18 over 494 month-starts); the run log names every name left out.
_DEGENERATE_ZERO_SHARE = 0.5
_DEGENERATE_VAR_RATIO = 0.01


def correlation_distance(corr: np.ndarray) -> np.ndarray:
    """López de Prado's correlation distance: d_ij = sqrt(0.5 * (1 - rho_ij)).

    A proper metric on the correlation matrix — perfectly correlated assets sit
    at distance 0, uncorrelated at 0.707, perfectly anti-correlated at 1 — which
    is what makes hierarchical clustering meaningful here.
    """
    d = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
    np.fill_diagonal(d, 0.0)
    # Enforce exact symmetry; float error in corrcoef can otherwise trip
    # scipy's squareform validity check.
    return (d + d.T) / 2.0


def inverse_variance(cov: np.ndarray) -> np.ndarray:
    """Inverse-variance weights — the diagonal (correlation-blind) allocator."""
    v = np.diag(cov).astype(float).copy()
    good = v > 1e-16
    if not good.any():
        return np.full(len(v), 1.0 / max(len(v), 1))
    v[~good] = float(np.median(v[good]))
    iv = 1.0 / v
    return iv / iv.sum()


def risk_contributions(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Each holding's share of portfolio VARIANCE, normalised to sum to 1."""
    pv = float(w @ cov @ w)
    n = len(w)
    if pv <= 1e-18:
        return np.full(n, 1.0 / n)
    rc = w * (cov @ w)
    tot = rc.sum()
    return rc / tot if abs(tot) > 1e-18 else np.full(n, 1.0 / n)


def cluster_assets(corr: np.ndarray, max_clusters: int = MAX_CLUSTERS
                   ) -> Tuple[np.ndarray, int, float]:
    """Ward-cluster the correlation distance; pick K by silhouette score.

    Returns (labels, k, silhouette). Degrades to a single cluster (which makes
    NCO collapse to a flat optimization) rather than raising, so a pathological
    correlation matrix cannot break a run.
    """
    n = corr.shape[0]
    if n < 3:
        return np.ones(n, dtype=int), 1, 0.0
    try:
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import squareform
        from sklearn.metrics import silhouette_score
    except Exception:
        return np.ones(n, dtype=int), 1, 0.0

    d = correlation_distance(corr)
    try:
        Z = linkage(squareform(d, checks=False), method="ward")
    except Exception:
        return np.ones(n, dtype=int), 1, 0.0

    best_k, best_s, best_lab = 1, -2.0, np.ones(n, dtype=int)
    for k in range(2, min(max_clusters, n - 1) + 1):
        lab = fcluster(Z, k, criterion="maxclust")
        if len(np.unique(lab)) < 2:
            continue
        try:
            s = float(silhouette_score(d, lab, metric="precomputed"))
        except Exception:
            continue
        if s > best_s:
            best_k, best_s, best_lab = k, s, lab
    return best_lab, best_k, (best_s if best_s > -2.0 else 0.0)


def ledoit_wolf(R: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf shrinkage toward a constant-correlation target.

    A sample covariance over ~30 assets from ~250 observations is badly
    conditioned, and every allocator that inverts it amplifies that error into
    wild weights. Shrinkage is the standard fix and is applied to the allocators
    below that need a well-conditioned matrix, so none is handicapped by
    estimator noise it did not have to carry.
    """
    T, N = R.shape
    # Ledoit & Wolf (2004), constant-correlation target, as their covCor.m: the
    # 1/T sample matrix, and shrinkage (phi - rho) / (T gamma). The rho term was
    # missing, which over-shrank (median intensity 0.43 vs 0.31 on Nifty 50, and
    # fully shrunk in 12 Nifty / 39 Dow month-starts).
    X = R - R.mean(axis=0) if T > 0 else R
    S = (X.T @ X) / T if T > 0 else np.zeros((N, N))
    var = np.diag(S)
    sd = np.sqrt(np.clip(var, 1e-20, None))
    C = S / np.outer(sd, sd)
    rbar = (C.sum() - N) / (N * (N - 1)) if N > 1 else 0.0
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, var)
    # φ = (1/T) Σ_t ‖x_t x_tᵀ − S‖², expanded so it needs two matrix products
    # rather than T outer products:
    #     Σ_t Σ_ij (x_ti x_tj − s_ij)²
    #       = Σ_ij [(X∘X)ᵀ(X∘X)]_ij − 2 Σ_ij s_ij [XᵀX]_ij + T Σ_ij s_ij²
    # It was a Python sum() over a generator of outer products — typed as int,
    # since sum() starts from 0, and genuinely an int that crashed on `.sum()`
    # when T = 0. Identical to the loop to 2e-16 relative.
    X2 = X * X
    phi = (float((X2.T @ X2).sum() - 2.0 * (S * (X.T @ X)).sum() + T * (S * S).sum()) / T
           if T > 0 else 0.0)
    gamma = ((F - S) ** 2).sum()
    # ρ = Σ_i π_ii + r̄ Σ_{i≠j} (σ_j/σ_i) ϑ_ij,  ϑ_ij = (1/T) Σ_t (x_ti² − s_ii)(x_ti x_tj − s_ij)
    if T > 0 and N > 1:
        pi_diag = (X2 * X2).sum(axis=0) / T - 2.0 * var * var + var * var
        theta = ((X ** 3).T @ X) / T - var[:, None] * S
        np.fill_diagonal(theta, 0.0)
        rho = float(pi_diag.sum() + rbar * (np.outer(1.0 / sd, sd) * theta).sum())
    else:
        rho = 0.0
    shrink = float(np.clip((phi - rho) / (T * gamma), 0.0, 1.0)) if gamma > 1e-20 else 0.0
    return shrink * F + (1.0 - shrink) * S


def erc_weights(cov: np.ndarray) -> np.ndarray:
    """Equal Risk Contribution — every holding contributes the SAME share of
    portfolio variance.

    Solved by cyclical coordinate descent (Spinu 2013), which converges without
    inverting the covariance matrix. That is why it stays stable where minimum
    variance produces corner solutions.

    MEASURED: ERC beats HRP on the any-date hit rate in 6 of 6 cells across Nifty
    50 and Dow 30 (the 36-candidate search). On the in-repo harness (research/
    style_search.py, every name held, net, 2007-26) it trails equal weight by
    0.49 %/yr (Nifty 50) and 1.27 (Dow 30) at lower volatility, trading 0.42x/yr
    against HRP's 0.72x. (The SIP-stream wins once quoted here came from a solver
    defect; see the README's v11.1 correction.)
    """
    n = cov.shape[0]
    if n == 0:
        return np.zeros(0)
    if n == 1:
        return np.ones(1)
    d = np.clip(np.diag(cov), 1e-20, None)
    x = 1.0 / np.sqrt(d)                       # inverse-vol seed

    # The descent runs on an UNNORMALISED vector and is normalised exactly once,
    # at the end. Rescaling x inside the loop breaks the fixed point: the target
    # risk contribution 1/n is defined relative to x's own scale, so dividing by
    # the sum each sweep moves the target the iteration is chasing and the
    # solver stalls at whatever it happened to reach. Measured before this fix:
    # risk-contribution dispersion 0.55 against a target of 0.00 — i.e. it was
    # not producing equal risk contributions at all, only inverse-vol-ish ones.
    for _ in range(1000):
        x_prev = x.copy()
        for i in range(n):
            # Solve a*x_i^2 + b*x_i - 1/n = 0 holding the rest fixed; the
            # positive root is the risk-balancing weight for asset i.
            a = float(cov[i, i])
            b = float(cov[i] @ x) - x[i] * a
            x[i] = ((-b + np.sqrt(max(b * b + 4.0 * a / n, 0.0))) / (2.0 * a)
                    if a > 1e-20 else 0.0)
        x = np.clip(x, 0.0, None)
        if np.abs(x - x_prev).max() <= 1e-12 * max(1.0, float(np.abs(x).max())):
            break
    s = x.sum()
    return x / s if s > 1e-12 else np.full(n, 1.0 / n)


def momentum_scores(prices: pd.DataFrame, lookback: int = 252,
                    skip: int = 21) -> pd.Series:
    """Cross-sectional 12-1 momentum: total return over `lookback` bars ending
    `skip` bars ago.

    The skip is the standard short-term-reversal guard (Jegadeesh & Titman):
    the most recent month reverses, so including it contaminates the signal.

    Returns NaN for names without enough history; callers rank what they have.
    """
    if prices is None or prices.empty or len(prices) < lookback + skip + 1:
        return pd.Series(np.nan, index=prices.columns if prices is not None else [])
    end = prices.iloc[-1 - skip]
    start = prices.iloc[-1 - skip - lookback]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = end / start - 1.0
    return m.replace([np.inf, -np.inf], np.nan)


def rank_z(scores: pd.Series) -> pd.Series:
    """Cross-sectional rank score, centred at 0 with unit spread.

    Rank rather than raw z: momentum is heavy-tailed, and one runaway holding
    would otherwise dominate the tilt. Names with no score sit at the median.
    """
    s = pd.to_numeric(scores, errors="coerce")
    if s.notna().sum() < 2:
        return pd.Series(0.0, index=s.index)
    r = s.rank(method="average", na_option="keep")
    u = (r - 0.5) / s.notna().sum()
    z = (u - 0.5) * np.sqrt(12.0)
    return z.fillna(0.0)


def apply_momentum_tilt(base: np.ndarray, scores: pd.Series,
                        lam: float = 0.5) -> np.ndarray:
    """Tilt a risk-based base by cross-sectional momentum, MULTIPLICATIVELY.

        w_i  proportional to  base_i * max(0, 1 + lam * z_i)

    Multiplicative, never additive: an additive tilt lets a high momentum score
    override the risk model entirely, which destroys the risk balance the base
    exists to provide. Multiplying preserves the base's risk ordering and only
    re-weights within it. At lam = 0 this returns the base exactly.

    MEASURED at lam = 0.5 on ERC: beat equal weight in 98.2% of 60-month SIP
    streams started 2012-2016 and 100.0% of those started 2017-2021 (Nifty 50,
    115 start months, two disjoint halves). Honest caveat: the tilt's INCREMENTAL
    t-statistic over plain ERC is below 1 on every universe tested, and it is
    negative on Dow 30. It wins often and by little — which is what a SIP needs
    — but it is not a large or independently proven effect.
    """
    z = rank_z(scores).to_numpy(dtype=float)
    w = np.asarray(base, dtype=float) * np.clip(1.0 + lam * z, 0.0, None)
    s = w.sum()
    return w / s if s > 1e-12 else np.asarray(base, dtype=float)


def hrp_weights(cov: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """Hierarchical Risk Parity (López de Prado 2016), as commonly implemented.

    Single linkage on the condensed correlation distance d = sqrt(0.5(1 - rho))
    itself (the PyPortfolioOpt convention), not the paper's d~ (the distance
    between columns of D): d~ was measured and is not better (Nifty -0.24%/yr
    t -0.83, Dow +0.19 t 1.10, ETF -1.75 t -1.56; research/audit_hrp.py). The
    leaf order is split in halves recursively, and capital goes between the
    halves in inverse proportion to their cluster variance. Inverts nothing.
    Measured performance: METHOD_SPECS["HRP"]["evidence"].
    """
    n = cov.shape[0]
    if n == 1:
        return np.ones(1)
    # Non-finite input used to change the method without a trace: a NaN variance
    # turned every split on that name's path into 50/50, a NaN correlation made
    # linkage raise and the bare except return plain inverse variance.
    # build_returns_matrix now drops such columns; reaching here with one is a bug.
    if not (np.isfinite(cov).all() and np.isfinite(corr).all()):
        raise ValueError("hrp_weights: non-finite covariance or correlation")
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    d = correlation_distance(corr)
    Z = linkage(squareform(d, checks=False), method="single").astype(int)

    # Quasi-diagonal ordering: unwind the linkage tree into leaf order.
    srt = pd.Series([Z[-1, 0], Z[-1, 1]])
    num = Z[-1, 3]
    while srt.max() >= num:
        srt.index = range(0, srt.shape[0] * 2, 2)
        df0 = srt[srt >= num]
        i, j = df0.index, df0.values - num
        srt[i] = Z[j, 0]
        srt = pd.concat([srt, pd.Series(Z[j, 1], index=i + 1)]).sort_index()
    order = [int(x) for x in srt.tolist()]

    def cluster_var(idx: List[int]) -> float:
        sub = cov[np.ix_(idx, idx)]
        w = inverse_variance(sub)
        return float(w @ sub @ w)

    w = np.ones(n)
    clusters = [order]
    while clusters:
        clusters = [c[a:b] for c in clusters
                    for a, b in ((0, len(c) // 2), (len(c) // 2, len(c)))
                    if len(c) > 1]
        for i in range(0, len(clusters) - 1, 2):
            c0, c1 = clusters[i], clusters[i + 1]
            v0, v1 = cluster_var(c0), cluster_var(c1)
            alpha = 1.0 - v0 / (v0 + v1) if (v0 + v1) > 1e-18 else 0.5
            w[c0] *= alpha
            w[c1] *= 1.0 - alpha
    total = w.sum()
    return w / total if total > 1e-12 else np.full(n, 1.0 / n)


# ── Method registry ───────────────────────────────────────────────────────────
#
# One record per shipped weighting method. Everything the UI needs to describe,
# label, chart and log a method lives HERE — the app branches on registry fields
# rather than on `method == "EQUAL"`, so adding a style never again means
# hunting down scattered if/else.
#
# `family`      accumulation | balanced | preservation | baseline
# `uses_clusters`  whether the cluster diagnostic explains this method's weights
# `rc_target`   the risk-contribution pattern the method AIMS for, which is what
#               the risk charts must be scored against. "equal" means the method
#               targets identical risk shares; "cluster" balances between the
#               halves of a correlation-ordered list (HRP's bisection); "none"
#               means it does not manage risk contribution at
#               all.
# `needs_covariance`  whether the WEIGHTS are computed from the covariance. This
#               is an eligibility rule, not a description: a style that reads the
#               covariance can only hold names that have one, so it is confined
#               to the estimation universe (>= MIN_COVERAGE of the window). Equal
#               weight reads nothing, so it allocates over every priced symbol —
#               excluding a recently listed name from a 1/N book would be a rule
#               with no statistic behind it. See compute_nco_portfolio.
# `evidence`    one measured sentence, shown in the UI. No claim without a number.

# ── Exposure blocks, for the block-allocation styles ──────────────────────────
# A hand-made ECONOMIC grouping of the ETF universe. 24 of its 30 names are
# slices of the same Indian market, correlated 0.7-0.9, and the only genuine
# diversification in the list is precious metals and US equity. MON100 (NASDAQ
# 100) and MASPTOP50 (S&P 500 top 50) are therefore grouped with each other, not
# with the Indian sector sleeves they sit beside in an issuer-ordered list.
#
# The grouping is not arbitrary, and that was tested rather than asserted: hold
# the mechanism fixed and the block SIZES fixed (4/22/2/2) while randomising
# membership, 500 draws, and the shuffled Sharpe lands at p5 -0.06, median 0.18,
# p95 0.64 against the real map's 0.97 — the 99.6th percentile. The classification
# carries information beyond its shape.
#
# It is also the reason these styles are confined to the ETF universe. On a stock
# index there is no metals-versus-global-equity split to exploit, so a block style
# there would BE the shuffled null, which scored at the median. Confining them is
# the honest reading of the evidence, not a limitation waiting to be lifted — see
# `needs_blocks` in METHOD_SPECS.
# Keyed on BARE symbols, which is the portfolio symbol convention inside the
# curation pipeline: the universe list carries "GOLDIETF.NS", but by the time a
# book is built the symbols are "GOLDIETF". Lookups go through _block_symbol()
# so either form resolves and the map cannot be broken by whichever end of the
# pipeline a caller reaches it from.
ETF_BLOCKS: Dict[str, Tuple[str, ...]] = {
    "india_broad": ("NIFTYIETF", "MONIFTY500", "MIDCAPIETF", "MOSMALL250"),
    "india_sector": ("AUTOIETF", "COMMOIETF", "CONSUMIETF", "CPSEETF",
                     "ECAPINSURE", "EVINDIA", "FINIETF", "FMCGIETF",
                     "HEALTHIETF", "INFRAIETF", "ITIETF", "MAKEINDIA",
                     "METALIETF", "MNC", "MODEFENCE", "MOREALTY",
                     "OILIETF", "PSUBNKIETF", "PVTBANIETF", "TNIDETF",
                     "GROWWPOWER", "CHEMICAL"),
    "metals": ("GOLDIETF", "SILVERIETF"),
    "global_equity": ("MON100", "MASPTOP50"),
}

# A block style needs enough of the universe mapped to mean anything. Below this
# share it refuses to build rather than quietly allocating most of the book to an
# "unmapped" bucket, which is the shuffled null wearing the style's name.
MIN_BLOCK_COVERAGE = 0.80

# Annualised volatility the vol-targeted styles scale toward, and the cap on any
# one block. 10% sits below the ~14% an all-equity ETF book runs at, so a
# targeted book spends real time partly in cash.
BLOCK_TARGET_VOL = 0.10
BLOCK_MAX_WEIGHT = 0.50
BLOCK_TREND_LOOKBACK = 200


def _block_symbol(symbol: str) -> str:
    """Bare NSE/BSE symbol, so "GOLDIETF.NS" and "GOLDIETF" are the same holding.

    The universe list and the curated book disagree on the suffix -- the first
    carries ".NS", the second does not -- and a map keyed on one silently covers
    0% of the other. Normalising here is what makes the block styles work from
    either end of the pipeline.
    """
    s = str(symbol).strip().upper()
    for suffix in (".NS", ".BO"):
        if s.endswith(suffix):
            return s[: -len(suffix)]
    return s


def block_of(symbol: str, blocks: Optional[Dict[str, Tuple[str, ...]]] = None
             ) -> Optional[str]:
    """Which block a symbol belongs to, or None. Suffix-insensitive."""
    key = _block_symbol(symbol)
    for name, members in (blocks or ETF_BLOCKS).items():
        if key in {_block_symbol(m) for m in members}:
            return name
    return None


def block_coverage(names: Sequence[str],
                   blocks: Optional[Dict[str, Tuple[str, ...]]] = None) -> float:
    """Share of `names` the block map covers."""
    if not len(names):
        return 0.0
    mapped = sum(1 for s in names if block_of(str(s), blocks) is not None)
    return mapped / float(len(names))


def _water_fill_cap(w: pd.Series, cap: float) -> pd.Series:
    """Cap and redistribute the excess proportionally, rather than clip-and-renormalise.

    Clipping then renormalising pushes the capped entries straight back over the
    cap, so it does not converge on the constraint it claims to enforce.
    """
    w = w.astype(float).copy()
    for _ in range(50):
        over = w > cap
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        free = ~over
        if not free.any() or float(w[free].sum()) <= 0:
            break
        w[free] = w[free] + excess * w[free] / float(w[free].sum())
    return w


def portfolio_vol_ann(weights: np.ndarray, cov: np.ndarray) -> float:
    """Annualised volatility of a weighted book, from a DAILY covariance."""
    w = np.asarray(weights, dtype=float)
    if w.size == 0 or cov is None:
        return 0.0
    var = float(w @ np.nan_to_num(cov, nan=0.0) @ w)
    return float(np.sqrt(max(var, 0.0)) * np.sqrt(252))


def trend_breadth(prices: pd.DataFrame, members: Sequence[str],
                  lookback: int = BLOCK_TREND_LOOKBACK) -> float:
    """Fraction of `members` trading above their own moving average.

    Used as a block's exposure multiplier instead of a threshold on an index
    level, which would need a scale parameter nobody can set honestly. A fraction
    is naturally bounded in [0, 1], needs no scaling, degrades smoothly rather
    than flipping, and is itself a breadth measure — which is the thing that
    carried the measured result.
    """
    if prices is None or prices.empty:
        return 0.0
    # Resolve members against the panel on the BARE symbol, so a member given
    # as CHEMICAL still finds a CHEMICAL.NS column. A plain membership test
    # would skip every name and return 0.0 -- a number indistinguishable from
    # "nothing is trending", which a caller would act on.
    _col = {_block_symbol(c): c for c in prices.columns}
    hits = total = 0
    for s in members:
        col = s if s in prices.columns else _col.get(_block_symbol(s))
        if col is None:
            continue
        ser = prices[col].dropna()
        if len(ser) < 20:
            continue
        total += 1
        if float(ser.iloc[-1]) > float(ser.tail(lookback).mean()):
            hits += 1
    return (hits / total) if total else 0.0


def _inner_weights(cov: np.ndarray, ii: np.ndarray, inner: str) -> np.ndarray:
    """Weights WITHIN one block, summing to 1.

    "inverse_vol" sizes each name inverse to its own volatility and ignores how
    a block's members move together. "hrp" hands the block's own sub-covariance
    to the same solver the HRP style uses, so a block holding four near-identical
    bank funds and one unrelated one splits by correlation structure rather than
    by volatility alone.

    MEASURED (research/block_evolve.py, 176 months on the index panel): "hrp"
    beat "inverse_vol" in 24 of 24 block structures tried — every blockset, every
    outer layer, both covariance windows — median +0.48 %/yr, worst +0.22. That
    consistency is the case for it. The margin itself is NOT significant against
    ERC once the 1,767 configurations the search scored are corrected for.
    """
    if len(ii) == 0:
        return np.zeros(0)
    if len(ii) == 1:
        return np.ones(1)
    if inner == "inverse_vol":
        iv = 1.0 / np.sqrt(np.maximum(np.diag(cov)[ii], 1e-12))
        return iv / iv.sum()
    if inner != "hrp":
        raise ValueError(f"unknown inner layer {inner!r}")
    sub = cov[np.ix_(ii, ii)]
    sd = np.sqrt(np.maximum(np.diag(sub), 1e-12))
    corr = sub / np.outer(sd, sd)
    np.fill_diagonal(corr, 1.0)
    w = np.asarray(hrp_weights(sub, np.clip(corr, -1.0, 1.0)), dtype=float).ravel()
    t = float(w.sum())
    # A block of two or three names is where recursive bisection has least to say;
    # if it returns nothing usable, hold the block equally rather than hold nothing.
    return w / t if t > 1e-12 and np.all(np.isfinite(w)) else np.full(len(ii), 1.0 / len(ii))


def block_weights(cov: np.ndarray, names: Sequence[str],
                  blocks: Optional[Dict[str, Tuple[str, ...]]] = None,
                  max_block: float = BLOCK_MAX_WEIGHT,
                  gate: Optional[Dict[str, float]] = None,
                  inner: str = "inverse_vol") -> np.ndarray:
    """Risk parity ACROSS blocks, inverse-volatility WITHIN them.

    Two layers, and neither forecasts anything. A block's weight is inverse to the
    volatility of that block held equal-weighted — NOT to the average volatility
    of its members, because a two-name block is not as diversified as a
    twenty-name one and should not be credited as though it were. Inside a block
    every mapped name is held, sized inverse to its own volatility: there is no
    selection step, because random 15-name books returned a median 5.1%/yr against
    an equal-weighted 30-name book's 9.3%, so concentration cost ~4pp a year with
    no forecasting involved.

    `gate` optionally scales a block's weight down (see `trend_breadth`). What a
    gated block gives up is NOT redistributed to the blocks that remain — it is
    left out of the book, so the caller can hold it as cash. Pushing it sideways
    would turn a de-risking signal into a concentration signal.
    """
    blocks = blocks or ETF_BLOCKS
    names = [str(s) for s in names]
    # Keyed on the NORMALISED symbol, so a book carrying ".NS" and a map that
    # does not still line up -- see _block_symbol.
    idx = {_block_symbol(s): i for i, s in enumerate(names)}
    var = np.diag(np.nan_to_num(cov, nan=0.0)).astype(float)

    members_by_block: Dict[str, List[str]] = {}
    for b, members in blocks.items():
        live = [_block_symbol(s) for s in members]
        live = [s for s in live if s in idx and var[idx[s]] > 0]
        if live:
            members_by_block[b] = live
    if not members_by_block:
        return np.full(len(names), 1.0 / max(len(names), 1))

    block_vol: Dict[str, float] = {}
    for b, live in members_by_block.items():
        ii = [idx[s] for s in live]
        eq = np.full(len(ii), 1.0 / len(ii))
        bv = portfolio_vol_ann(eq, cov[np.ix_(ii, ii)])
        if bv > 0:
            block_vol[b] = bv
    if not block_vol:
        return np.full(len(names), 1.0 / max(len(names), 1))

    inv = pd.Series({b: 1.0 / v for b, v in block_vol.items()})
    bw = _water_fill_cap(inv / inv.sum(), max_block)
    if gate:
        bw = pd.Series({b: float(bw[b]) * float(gate.get(b, 1.0)) for b in bw.index})

    w = np.zeros(len(names), dtype=float)
    for b, wb in bw.items():
        if wb <= 0:
            continue
        live = members_by_block[b]
        ii = np.array([idx[s] for s in live])
        w[ii] += wb * _inner_weights(cov, ii, inner)
    return w


def vol_target_scale(weights: np.ndarray, cov: np.ndarray,
                     target_vol: float = BLOCK_TARGET_VOL) -> float:
    """Scale factor toward `target_vol`, capped at 1.0 — it de-risks, never levers.

    Volatility targeting is the one construction choice in this family that has
    kept working after publication, and it is where most of the drawdown
    reduction comes from. Capping at 1.0 keeps the book unlevered, so the style
    can only ever hold cash, never borrow.
    """
    pv = portfolio_vol_ann(weights, cov)
    if pv <= 0 or not np.isfinite(pv):
        return 1.0
    return float(min(target_vol / pv, 1.0))


METHOD_SPECS = {
    "EQUAL": {
        "label": "Equal Weight",
        "short": "EQUAL",
        "family": "baseline",
        "formula": "1 / N",
        "tagline": "Identical share per holding — the default, and the bar",
        "uses_clusters": False,
        "uses_momentum": False,
        "rc_target": "none",
        "needs_covariance": False,
        "evidence": ("The default because nothing beat it reproducibly. Across 36 candidate allocators "
                     "on three universes, no method delivered a reproducible return "
                     "improvement: ERC gave up 0.51%/yr on Nifty 50 and 1.48% on Dow 30. "
                     "Lowest turnover of any style."),
        # The evidence above in one line, against Equal Weight — the form the
        # Analytics tab's Style Comparison quotes under a one-window table.
        "long_run": "the bar: no allocator tested on three universes beat it reproducibly on return",
        "sip_default": True,
    },
    "ERC": {
        "label": "Equal Risk Contribution",
        "short": "ERC",
        "family": "preservation",
        "formula": "w_i * (Cov w)_i identical for every holding",
        "tagline": "Every holding contributes the same share of variance",
        "uses_clusters": False,
        "uses_momentum": False,
        "rc_target": "equal",
        "needs_covariance": True,
        "evidence": ("The preferred risk-reduction style on return: it beats HRP on the "
                     "any-date hit rate in 6 of 6 cells across both stock universes (the "
                     "36-candidate search, not in this repository). On the in-repo harness "
                     "(research/style_search.py: monthly, every name held, net of costs, "
                     "2007-26) it does NOT beat equal weight on return (-0.49%/yr Nifty 50, "
                     "-1.27% Dow 30), at lower volatility (20.1 vs 22.2, 15.3 vs 16.5) and "
                     "about 0.6x HRP's turnover (0.42x/yr vs 0.72x on Nifty 50). "
                     "Shrinkage: Ledoit-Wolf (2004) constant correlation, with its rho term "
                     "since v12.2."),
        "long_run": ("-0.49%/yr on Nifty 50 and -1.27% on Dow 30 (2007-26, every name held), "
                     "at volatility 20.1 / 15.3 against Equal Weight's 22.2 / 16.5"),
        "sip_default": False,
    },
    "HRP": {
        "label": "Risk Parity (HRP)",
        "short": "HRP",
        "family": "preservation",
        "formula": "recursive bisection on cluster variance",
        "tagline": "Clusters by correlation, splits capital by cluster variance",
        # False: HRP bisects its own single-linkage leaf order, which the Ward panel is
        # not (its first split cuts a Ward cluster every month), so the panel is a
        # diagnostic for HRP too.
        "uses_clusters": False,
        "uses_momentum": False,
        "rc_target": "cluster",
        "needs_covariance": True,
        "evidence": ("The deepest volatility and drawdown cut of the styles on the in-repo "
                     "harness (research/style_search.py: monthly, every name held, net of "
                     "costs, 2007-26, v12.2's staggered windows): volatility 18.8 against "
                     "Equal Weight's 22.2 and ERC's 20.1 on Nifty 50, 14.2 against 16.5 / 15.3 "
                     "on Dow 30; max drawdown -49.3% vs -56.5% and -36.4% vs -39.9%. It pays "
                     "on return (-0.54%/yr Nifty 50, -2.47% Dow 30 against Equal Weight) at "
                     "about 1.7x ERC's turnover (0.72 vs 0.42x/yr; the staggered windows cut "
                     "it 40%), and won 0 of 115 five-year SIP streams. Measured holding every "
                     "name: at the default 30 positions on Nifty 50 the book is the 30 "
                     "lowest-variance names (19.11%/yr against 19.56, turnover 0.96x)."),
        "long_run": ("-0.54%/yr on Nifty 50 and -2.47% on Dow 30 (2007-26, every name held), "
                     "the deepest volatility and drawdown cut: volatility 18.8 / 14.2, "
                     "max drawdown -49.3% / -36.4%"),
        "sip_default": False,
    },
    # ── Implemented, deliberately NOT surfaced in the UI ─────────────────────
    # ERC + momentum was carried as the lead ship candidate until a defect was
    # found in the ERC solver (it renormalised inside the descent loop, so it
    # was solving for something between inverse-volatility and equal risk).
    # Re-measured against a CORRECT ERC the result inverted: the tilt went from
    # beating equal weight in 98-100% of 60-month SIP streams to 0 of 115, and
    # its Nifty lump-sum excess fell from +1.79%/yr to +0.19%/yr. It stays here
    # because the code is validated and the research harness uses it, but it is
    # excluded from METHOD_ORDER and cannot be selected.
    # ── Block allocation ─────────────────────────────────────────────────────
    # Three styles sharing one allocator, confined to the ETF universe by
    # `needs_blocks` (see ETF_BLOCKS for why that is the evidence rather than a
    # limitation). They differ only in what is switched on.
    #
    # Measured 2024-07-01 to 2026-12-07 on the 30-ETF book, monthly, net of
    # modelled cost, against an equal-weighted 30-name book at 9.2%/yr and
    # Sharpe 0.25. Read the CAGRs as a structure, not an expectation: the margin
    # comes largely from one fact about that window, that metals returned ~29.9%
    # and global equity ~33.1% a year while Indian equity returned ~3%. Risk
    # parity was POSITIONED for that structurally, not predictively, and a window
    # where India leads would invert it. Only 2.4 years of this universe exists —
    # 8 of the 30 ETFs traded in early 2023 — so the standard error on a Sharpe
    # of 1.0 here is 0.65 and nothing in this cell is significant on its own.
    "BLOCK_RP": {
        "label": "Block Risk Parity",
        "short": "BLOCK",
        "family": "preservation",
        "formula": "block weight ~ 1 / vol(block held equal-weighted), then 1/vol within",
        "tagline": "Equal risk across exposure blocks, every name held inside one",
        "uses_clusters": False,
        "uses_momentum": False,
        "rc_target": "block",
        "needs_covariance": True,
        "needs_blocks": True,
        "holds_cash": False,
        "evidence": ("14.70%/yr at Sharpe 0.65 and max drawdown -23.0% over 176 months "
                     "on the index panel, against ERC's 14.24 / 0.62 / -23.5 — the best "
                     "book of the three incumbents and the cheapest to run at 1.8% "
                     "turnover a rebalance, but only +0.46%/yr over ERC at t 1.03, "
                     "which is NOT significant. The margin is entirely cross-asset: "
                     "over the 17 Indian sleeves alone it is -0.28%/yr at t -0.22. "
                     "Against 500 random groupings of identical shape the map sits at "
                     "the 98.6th percentile, at lower volatility than the median."),
        "long_run": "+0.46%/yr against ERC over 176 months, t 1.03 — indistinguishable",
        "sip_default": False,
    },
    "BLOCK_RP_HRP": {
        "label": "Block Risk Parity (HRP inner)",
        "short": "BLKHRP",
        "family": "preservation",
        "formula": "block weight ~ 1 / vol(block equal-weighted), then HRP within",
        "tagline": "Equal risk across blocks, recursive bisection inside each",
        "uses_clusters": True,
        "uses_momentum": False,
        "rc_target": "block",
        "needs_covariance": True,
        "needs_blocks": True,
        "holds_cash": False,
        "block_inner": "hrp",
        "evidence": ("14.92%/yr at Sharpe 0.67 and max drawdown -22.5% over 176 "
                     "months on the index panel — the best of every style measured, "
                     "on return, volatility, drawdown and Sharpe at once — and ahead "
                     "of the best incumbent in ALL THREE eras (+0.41 / +0.50 / +0.65), "
                     "the only configuration of 1,767 searched to manage that. Against "
                     "ERC: +0.68%/yr at t 1.93, +0.81 at t 2.51 matched for volatility. "
                     "Clears the uncorrected bar, NOT the correction for 1,767 "
                     "configurations (4.03). Its case is consistency, not significance: "
                     "the HRP inner layer beat inverse-vol in 24 of 24 structures, "
                     "median +0.48%/yr. Costs 2.7% turnover a rebalance against 1.8%."),
        "long_run": "+0.68%/yr against ERC over 176 months, t 1.93 — not established",
        "sip_default": False,
    },
    "BLOCK_RP_VT": {
        "label": "Block Risk Parity + Vol Target",
        "short": "BLOCK+VT",
        "family": "preservation",
        "formula": "block risk parity x min(10% / forecast vol, 1)",
        "tagline": "Block risk parity, scaled toward 10% volatility — holds cash, never levers",
        "uses_clusters": False,
        "uses_momentum": False,
        "rc_target": "block",
        "needs_covariance": True,
        "needs_blocks": True,
        "holds_cash": True,
        "evidence": ("15.7%/yr at Sharpe 0.78 and max drawdown -11.0%, at 14.5% "
                     "turnover and a 0.39%/yr cost drag — the same drag as equal "
                     "weight. It gives up return against plain Block Risk Parity "
                     "(19.8%) and is the LESS significant of the two against equal "
                     "weight (IR t 1.28 against 2.4), which is a deliberate trade: "
                     "bare risk parity runs fully invested through everything, and "
                     "that is precisely the exposure a window with no bear market "
                     "cannot price."),
        "long_run": "+6.5%/yr against Equal Weight at three-quarters its volatility; IR t 1.28, not significant",
        "sip_default": False,
    },
    "BLOCK_TWO_LAYER": {
        "label": "Block Two-Layer",
        "short": "BLOCK+TL",
        "family": "preservation",
        "formula": "block risk parity x breadth gate x vol target",
        "tagline": "Adds a trend gate: a block's weight scales by how many of its names trend up",
        "uses_clusters": False,
        "uses_momentum": False,
        "rc_target": "block",
        "needs_covariance": True,
        "needs_blocks": True,
        "holds_cash": True,
        "evidence": ("14.4%/yr at Sharpe 0.80 and the shallowest drawdown of the "
                     "three at -7.8%, with volatility 9.5% against equal weight's "
                     "14.2% — but at 23.1% turnover and a 0.64%/yr drag, roughly "
                     "double the gated-off variant. The gate exists to protect "
                     "against a sustained decline and the measured window contains "
                     "none, so its value is UNMEASURED in both directions. Shipped "
                     "selectable, but it is the variant to watch through a real "
                     "drawdown before trusting."),
        "long_run": "deepest drawdown cut of the block styles (-7.8%), at double the turnover; gate unvalidated",
        "sip_default": False,
    },
    "ERC_MOM": {
        "label": "ERC + Momentum",
        "short": "ERC+MOM",
        "family": "experimental",
        "formula": "equal risk contribution x (1 + 0.5 z_momentum)",
        "tagline": "Research only — did not survive the ERC solver fix",
        "uses_clusters": False,
        "uses_momentum": True,
        "rc_target": "equal",
        "needs_covariance": True,
        "evidence": ("NOT SHIPPED. Against a corrected ERC base it beat equal weight in 0 "
                     "of 115 five-year SIP streams and by +0.19%/yr on Nifty lump-sum "
                     "(alpha t = 1.68). The earlier 98-100% SIP hit rate was an artifact "
                     "of a defect in the ERC solver."),
        "long_run": "+0.19%/yr on Nifty 50 lump-sum (t 1.68), 0 of 115 SIP streams won",
        "sip_default": False,
    },
}

# Selectable styles, in display order: the default first, then the
# risk-reduction family ordered by how well it does its job per unit of trading.
# ERC_MOM is implemented but intentionally absent — see its spec above.
#
# The three BLOCK styles come last because they are the narrowest: they are the
# only styles that cannot run on every universe (`needs_blocks`), and they rest on
# 2.4 years rather than the 2007-26 panel the others were measured over. Equal
# Weight stays the default and the bar.
METHOD_ORDER = ("EQUAL", "ERC", "HRP", "BLOCK_RP", "BLOCK_RP_HRP", "BLOCK_RP_VT",
                "BLOCK_TWO_LAYER")
METHODS = METHOD_ORDER

# Momentum tilt strength. 0.5 is the measured setting; the parameter surface is
# a plateau over roughly 0.3-1.0, and 1.0 raised turnover materially for a
# smaller and less stable gain.
MOMENTUM_LAMBDA = 0.5
MOMENTUM_LOOKBACK = 252
MOMENTUM_SKIP = 21

def method_spec(method: str) -> dict:
    """Registry lookup that never raises — unknown methods degrade to Equal Weight."""
    return METHOD_SPECS.get(str(method).upper(), METHOD_SPECS["EQUAL"])


def _apply_cap(w: np.ndarray, cap: float) -> np.ndarray:
    """Renormalize to 1 with every weight <= cap, by waterfall redistribution.

    The naive loop — clip to the cap, then divide by the new sum — does NOT
    converge: dividing by a sum below 1 pushes the capped names straight back
    above the cap, and the iteration oscillates until it runs out of passes and
    returns weights that violate the very bound it was enforcing. Measured here
    before the fix: a min-variance solution concentrated in 8 names came out at
    12.50% each against a 10% cap.

    The procedure here fixes capped names at the cap and fills the shortfall into
    the HEADROOM (cap - w) of the uncapped names, not pro rata to their weight:
    the smallest weights gain the most, which pulls the uncapped tail toward
    equal weight ([0.5, 0.3, 0.2] at a 0.4 cap gives [0.4, 0.333, 0.267], where
    pro rata gives [0.4, 0.36, 0.24]). Pro rata was measured within noise (|Δ| <=
    0.12%/yr on any style or era, top-15 to every name; research/audit_hrp.py
    D6), so the headroom rule is kept. Feasibility is checked first: capping n names at `cap` can only
    reach 100% when n * cap >= 1, so when the allocator concentrates into too
    few names the cap is relaxed to the tightest value that is satisfiable.
    """
    n = len(w)
    if n == 0:
        return w
    cap_eff = max(float(cap), 1.0 / n)          # n * cap_eff >= 1 by construction
    w = np.clip(np.nan_to_num(w, nan=0.0), 0.0, None)
    if w.sum() <= 1e-12:
        return np.full(n, 1.0 / n)
    w = w / w.sum()

    # Clip first, then fill the shortfall into the HEADROOM (cap - w) of names
    # that are still below the cap. Because every addition is bounded by that
    # headroom and the result is clipped again, no weight can end above the cap
    # — the guarantee holds by construction rather than by convergence.
    #
    # A trailing `w / w.sum()` would break exactly that guarantee: after
    # clipping, the sum is below 1, so dividing by it scales the capped names
    # right back over the line. Measured before this fix: 12.500070% against a
    # 12.5% cap.
    w = np.minimum(w, cap_eff)
    for _ in range(50):
        shortfall = 1.0 - float(w.sum())
        if shortfall <= 1e-12:
            break
        headroom = np.clip(cap_eff - w, 0.0, None)
        total_head = float(headroom.sum())
        if total_head <= 1e-12:
            break                                # everything already at the cap
        w = w + shortfall * (headroom / total_head)
        w = np.minimum(w, cap_eff)
    return w


def build_returns_matrix(history: Sequence[Tuple[object, pd.DataFrame]],
                         symbols: Optional[List[str]] = None,
                         lookback: int = 252,
                         ) -> pd.DataFrame:
    """Daily simple returns from a (date, snapshot) history, wide by symbol.

    Symbols with less than MIN_COVERAGE of the window are dropped BEFORE any
    row-wise NaN drop. Doing it the other way round discards a date whenever any
    single symbol is missing, which on a universe whose members listed at
    different times throws away most of the sample — measured, it collapsed a
    38-period backtest to 14.
    """
    rows: Dict[object, pd.Series] = {}
    for dt, df in history:
        if df is None or df.empty or "symbol" not in df.columns or "price" not in df.columns:
            continue
        s = pd.to_numeric(df.set_index("symbol")["price"], errors="coerce")
        rows[dt] = s[~s.index.duplicated(keep="last")]
    if not rows:
        return pd.DataFrame()

    px = pd.DataFrame(rows).T.sort_index()
    if symbols:
        px = px.reindex(columns=[c for c in symbols if c in px.columns])
    if px.empty or px.shape[1] == 0:
        return pd.DataFrame()

    # A close <= 0 is not a price, and a dead quote (>= _DEAD_QUOTE_RUN repeats of
    # the same close) is not a return series: both are unpriced BEFORE returns are
    # taken. The live estimation panel arrives unmasked (generate_historical_data);
    # a frozen name otherwise enters the covariance with variance ~0, and HRP gave
    # it ~100% of raw weight (J&KBANK, NIFTY SMLCAP 250, Oct 2016 - Feb 2017).
    px = px.where(px > 0)
    _same = px.diff().eq(0)
    _run = _same.apply(lambda c: c.groupby((~c).cumsum()).transform("sum"))
    _dead = _same & (_run >= _DEAD_QUOTE_RUN)
    dead_counts = {str(c): int(k) for c, k in _dead.sum().items() if k}
    if dead_counts:
        px = px.mask(_dead)
    # fill_method=None: the pandas default pads every interior gap into zero
    # returns, which re-carries a masked or suspended name at a frozen price.
    rets = px.pct_change(fill_method=None).tail(lookback)
    if rets.empty:
        return pd.DataFrame()
    cover = rets.notna().sum()
    keep = [c for c in rets.columns if cover[c] >= MIN_COVERAGE * len(rets)]
    if not keep:
        return pd.DataFrame()
    out = rets[keep].dropna(how="any")
    # Degenerate columns (non-finite or near-zero variance over the rows kept) are
    # left out of the estimation universe rather than floored: a floor hands the
    # frozen name 37-87% of HRP's raw weight, and ERC solves it to the cap too.
    _v = out.var(ddof=1)
    _zero = out.eq(0.0).mean() if len(out) else pd.Series(0.0, index=out.columns)
    _fin = np.isfinite(_v.to_numpy(dtype=float))
    _med = float(np.median(_v.to_numpy(dtype=float)[_fin])) if _fin.any() else 0.0
    degenerate = {str(c): (float(_v[c] / _med) if _med > 0 and np.isfinite(_v[c]) else float("nan"))
                  for c in out.columns
                  if not np.isfinite(_v[c]) or _v[c] <= 0 or _zero[c] >= _DEGENERATE_ZERO_SHARE
                  or _v[c] < _DEGENERATE_VAR_RATIO * _med}
    if degenerate:
        out = out.drop(columns=list(degenerate))
    # Record WHAT was dropped and by how much, so a book built on fewer names
    # than the declared universe can be explained rather than guessed at. A
    # recently listed ETF cannot have a 252-day covariance estimate; excluding
    # it is correct, but it should never be silent.
    out.attrs["excluded"] = {
        c: {"obs": int(cover[c]), "window": int(len(rets)),
            "coverage": float(cover[c] / len(rets))}
        for c in rets.columns if c not in keep
    }
    out.attrs["coverage_window"] = int(len(rets))
    out.attrs["coverage_required"] = float(MIN_COVERAGE)
    out.attrs["dead"] = dead_counts              # dead quotes unpriced, per symbol
    out.attrs["degenerate"] = degenerate         # symbol -> variance / median variance
    return out


def build_price_matrix(history: Sequence[Tuple[object, pd.DataFrame]],
                       symbols: Optional[List[str]] = None) -> pd.DataFrame:
    """Wide price panel from the same (date, snapshot) history.

    Momentum needs LEVELS, not the returns matrix: the returns matrix is
    truncated to the covariance lookback and row-wise NaN-dropped, which would
    silently shorten the 12-month momentum window. This reads the full panel and
    lets `momentum_scores` decide what it has enough history for.
    """
    rows: Dict[object, pd.Series] = {}
    for dt, df in history:
        if df is None or df.empty or "symbol" not in df.columns or "price" not in df.columns:
            continue
        s = pd.to_numeric(df.set_index("symbol")["price"], errors="coerce")
        rows[dt] = s[~s.index.duplicated(keep="last")]
    if not rows:
        return pd.DataFrame()
    px = pd.DataFrame(rows).T.sort_index()
    if symbols:
        px = px.reindex(columns=[c for c in symbols if c in px.columns])
    return px


def _is_priced(price: object) -> bool:
    """A usable, positive, finite price — the only input equal weight requires."""
    try:
        p = float(price)          # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(p)) and p > 0


# HRP's leaf order is re-drawn from scratch every month, and dropping 2 of 252 days changes it in
# 99% of trials: most of HRP's turnover is estimation noise, not a change of view. HRP is therefore
# the mean of its fits on HRP_WINDOWS windows of `lookback` rows ending 0, HRP_STEP, 2·HRP_STEP
# sessions back, inside the last HRP_PANEL sessions (the app's estimation panel holds ~400).
# Pre-registered and measured through this code on the v12.2 inputs (research/audit_hrp.py,
# O1-A, re-measured on the final v12.2 panels): higher net CAGR in all six era cells (+0.12 to
# +0.46 %/yr, none significant), ~40% less turnover (Nifty 50 1.23 -> 0.72x/yr, Dow 0.92 -> 0.53),
# point-in-time Dow +0.37, ETF book -0.25 over 19 months. A panel too short for a
# window simply uses fewer; on a single window it is exactly the one-fit HRP.
HRP_WINDOWS = 3
HRP_STEP = 21
HRP_PANEL = 400


def hrp_staggered(history: Sequence[Tuple[object, pd.DataFrame]], est_names: List[str],
                  cov: np.ndarray, corr: np.ndarray, lookback: int = 252) -> Tuple[np.ndarray, List[int]]:
    """(weights over est_names, the windows used): the mean of hrp_weights over the staggered
    windows. Window 0 is today's (`cov`, `corr`); an earlier window is built over today's
    estimation names with the same rules, and skipped when it is not estimable. A name an
    earlier window could not estimate is averaged over the windows that could."""
    hist = list(history)[-HRP_PANEL:]
    parts = [pd.Series(hrp_weights(cov, corr), index=est_names)]
    used = [0]
    for j in range(1, HRP_WINDOWS):
        end = len(hist) - HRP_STEP * j
        if end < lookback + 1:
            continue
        Rj = build_returns_matrix(hist[:end], symbols=list(est_names), lookback=lookback)
        nj = Rj.shape[1]
        if Rj.empty or nj < 2 or len(Rj) < MIN_OBS or len(Rj) < MIN_OBS_PER_ASSET * nj:
            continue
        Xj = Rj.to_numpy(dtype=float)
        cj = np.cov(Xj, rowvar=False)
        rj = np.nan_to_num(np.corrcoef(Xj, rowvar=False), nan=0.0)
        parts.append(pd.Series(hrp_weights(cj, rj), index=Rj.columns).reindex(est_names))
        used.append(j)
    W = pd.concat(parts, axis=1).mean(axis=1, skipna=True).fillna(0.0)
    tot = float(W.sum())
    return (W / tot).to_numpy(dtype=float) if tot > 0 else parts[0].to_numpy(dtype=float), used


def compute_nco_portfolio(history: Sequence[Tuple[object, pd.DataFrame]],
                          prices: Dict[str, float],
                          capital: float,
                          num_positions: int,
                          method: str = "HRP",
                          max_pos_pct: float = 0.10,
                          lookback: int = 252,
                          ) -> pd.DataFrame:
    """Curate a portfolio with one of the registered styles (METHOD_SPECS).

    Selection AND weighting both come from the allocator: weights are computed
    over every eligible symbol, the top `num_positions` by weight are kept, and
    those are renormalized. Equal Weight, ERC and HRP forecast nothing (ERC and
    HRP weight from the covariance, Equal Weight from nothing).

    ELIGIBILITY IS PER-STYLE, because it is a property of the weight formula.
    Styles that read the covariance (`needs_covariance` in METHOD_SPECS) can only
    hold names that HAVE one, so they are confined to the estimation universe —
    symbols with at least MIN_COVERAGE of the window. Equal weight reads nothing,
    so it allocates over every priced symbol; a coverage rule protects a
    covariance, and 1/N has none to protect. The risk diagnostics are always
    computed on the estimation universe, and `nco_rc_coverage` records the share
    of book weight they describe (1.0 for every covariance-driven style).

    A per-position cap is applied (relaxed to 1/n when n makes it infeasible),
    but NO book-level floor: a floor would fight the method. The entire point is that a
    redundant asset — one whose risk is already carried by a cluster peer —
    SHOULD receive a small weight. Forcing it up to 1% would re-introduce the
    concentration the clustering exists to remove.

    Returns a DataFrame with symbol / price / weightage_pct / units / value plus
    `cluster` and `risk_contribution`, and carries `.attrs` describing the fit
    (`nco_method`, `nco_clusters`, `nco_silhouette`, `nco_obs`, `max_pos_pct_eff`).
    Holdings with no covariance estimate carry NaN in every risk column rather
    than a fabricated number. Returns an empty frame when a covariance-driven
    style has no covariance it can trust.
    """
    empty = pd.DataFrame()
    if not prices or capital <= 0 or num_positions <= 0:
        return empty

    _m = str(method).upper()
    if _m not in METHOD_SPECS:
        # method_spec() degrades an unknown name to Equal Weight's spec for the UI;
        # here that ran HRP under EQUAL's eligibility and crashed or mislabelled.
        raise ValueError(f"unknown method {method!r}; registered: {', '.join(METHOD_SPECS)}")
    _spec = method_spec(_m)
    # Does this style's WEIGHT FORMULA read the covariance? The answer decides
    # which names it is allowed to hold — see the eligibility split below.
    _needs_cov = bool(_spec.get("needs_covariance", True))

    rets = build_returns_matrix(history, symbols=list(prices.keys()), lookback=lookback)
    est_names = list(rets.columns)
    n_est = len(est_names)
    # Is the covariance estimable? Enough observations outright, and at least
    # MIN_OBS_PER_ASSET (one) per asset. Behaviour is unchanged from the old
    # `4.0 * n / 4.0`; T/n is recorded so a book estimated near 1 is visible.
    cov_ok = (
        not rets.empty
        and n_est >= 2
        and len(rets) >= MIN_OBS
        and len(rets) >= MIN_OBS_PER_ASSET * n_est
    )
    # A style that allocates FROM the covariance cannot proceed without one. A
    # style that does not, can — and must: refusing to build an equal-weight book
    # because a matrix it never looks at was not estimable is a defect dressed as
    # a safeguard.
    if _needs_cov and not cov_ok:
        # Say WHY, with the numbers: the app's empty-book message reads these.
        empty.attrs.update(nco_obs=int(len(rets)), nco_n_est=int(n_est),
                           nco_coverage_window=int(rets.attrs.get("coverage_window", 0)))
        return empty

    # A block style allocates ACROSS a hand-made economic map, so it can only run
    # on a universe that map covers. The same shape of gate as `needs_covariance`
    # above, and for the same reason: an allocator cannot be asked to work from an
    # input it does not have. Refusing loudly beats allocating most of the book to
    # an "unmapped" bucket, which is the shuffled-block null wearing the style's
    # name — and that null scored at the median.
    _needs_blocks = bool(_spec.get("needs_blocks", False))
    _block_cov = block_coverage(list(prices.keys())) if _needs_blocks else 1.0
    if _needs_blocks and _block_cov < MIN_BLOCK_COVERAGE:
        empty.attrs.update(nco_block_coverage=float(_block_cov),
                           nco_block_coverage_min=float(MIN_BLOCK_COVERAGE),
                           nco_needs_blocks=True)
        return empty

    # ── Two universes, not one ────────────────────────────────────────────────
    # ESTIMATION universe: the names carrying at least MIN_COVERAGE of the
    # window, i.e. the names that HAVE a covariance estimate. Every risk number
    # this module reports — cluster, risk contribution, volatility, correlation
    # to the book, ex-ante volatility — is computed over these and only these.
    #
    # ALLOCATION universe: the names capital is actually spread across. For a
    # covariance-driven style the two sets are identical, because a weight for a
    # name with no estimate is undefined. Equal weight estimates nothing, so its
    # allocation universe is every priced symbol: the coverage rule exists to
    # protect a covariance, and 1/N has no covariance to protect. Excluding a
    # recently listed ETF from a 1/N book was a rule with no statistic behind it.
    #
    # The estimation set is still computed on an equal-weight run — the risk
    # diagnostics are the reason to look at the book — but it no longer decides
    # what the book holds.
    if _needs_cov:
        alloc_names = list(est_names)
    else:
        alloc_names = [s for s in prices if _is_priced(prices.get(s))]
    if not alloc_names:
        return empty

    est_pos = {s: i for i, s in enumerate(est_names)}

    if cov_ok:
        R = rets.to_numpy(dtype=float)
        cov = np.cov(R, rowvar=False)
        corr = np.nan_to_num(np.corrcoef(R, rowvar=False), nan=0.0)
        # Clustered ONCE and reused for both the count/silhouette report and the
        # per-holding labels. Two separate calls cost twice as much for the same
        # answer, and would silently disagree if the routine ever stopped being
        # deterministic.
        labels, k, sil = cluster_assets(corr)
        lab_by_name = {s: int(labels[i]) for i, s in enumerate(est_names)}
    else:
        R = np.zeros((0, 0))
        cov = None
        corr = None
        labels, k, sil = np.zeros(0, dtype=int), 0, 0.0
        lab_by_name = {}

    # Every style is computed HERE rather than short-circuited earlier, so all of
    # them travel the identical pipeline — same selection, same position cap,
    # same risk decomposition. That makes the styles genuinely comparable on
    # screen: any difference the user sees is the allocator. The one thing they
    # do NOT share is the eligibility rule above, which is a property of the
    # weight formula rather than a stylistic choice.
    mom = pd.Series(np.nan, index=alloc_names)
    _hrp_windows: Optional[List[int]] = None
    # The covariance the ALLOCATOR optimised against. The convergence diagnostic
    # below must be measured on this matrix, not on the sample covariance used
    # for reporting: ERC solves on the shrunk estimate, so scoring its solution
    # against the raw sample matrix reports a dispersion of ~0.07 for a solver
    # that in fact converged exactly. Two different matrices, two different
    # questions — keep them apart.
    solver_cov = cov
    # Gross exposure a gated style asks for, before the vol target. 1.0 for every
    # style that is fully invested by construction.
    _block_gate_gross = 1.0

    if _m == "EQUAL":
        w = np.full(len(alloc_names), 1.0 / len(alloc_names))
    elif cov is None or corr is None:
        # Unreachable as the registry stands: every covariance-driven style
        # returned above when the covariance was not estimable. Kept as a hard
        # guard so a style added later without `needs_covariance` set cannot
        # silently dereference a matrix that was never built.
        return empty
    elif _m == "HRP":
        w, _hrp_windows = hrp_staggered(history, est_names, cov, corr, lookback)
    elif _m in ("BLOCK_RP", "BLOCK_RP_HRP", "BLOCK_RP_VT", "BLOCK_TWO_LAYER"):
        # The breadth gate is the only part that reads prices rather than the
        # covariance. What it gates away is carried out of the book as cash, so
        # its effect on gross exposure is captured here and reapplied after
        # selection — the renormalisation below would otherwise scale the
        # de-risking straight back out.
        _gate = None
        if _m == "BLOCK_TWO_LAYER":
            _px_panel = build_price_matrix(history, symbols=alloc_names)
            # Group the panel's OWN columns by block rather than looking up
            # ETF_BLOCKS' bare members inside the panel. The caller's symbols may
            # carry an exchange suffix (NIFTYIETF.NS) where ETF_BLOCKS is keyed
            # bare, and `block_of` normalises that away where a plain membership
            # test would miss every name, read every breadth as 0.0, and gate the
            # entire book into cash without raising anything.
            _members: Dict[str, List[str]] = {b: [] for b in ETF_BLOCKS}
            for _s in _px_panel.columns:
                _b = block_of(_s)
                if _b is not None:
                    _members[_b].append(str(_s))
            _gate = {b: trend_breadth(_px_panel, ms)
                     for b, ms in _members.items()}
        w = block_weights(cov, alloc_names, gate=_gate, max_block=BLOCK_MAX_WEIGHT,
                          inner=str(_spec.get("block_inner", "inverse_vol")))
        _block_gate_gross = float(np.clip(w.sum(), 0.0, 1.0))
        _tot = float(w.sum())
        w = w / _tot if _tot > 1e-12 else np.full(len(alloc_names),
                                                  1.0 / max(len(alloc_names), 1))
    elif _m in ("ERC", "ERC_MOM"):
        solver_cov = ledoit_wolf(R)
        w = erc_weights(solver_cov)
        if _m == "ERC_MOM":
            px_panel = build_price_matrix(history, symbols=alloc_names)
            mom = momentum_scores(px_panel, MOMENTUM_LOOKBACK, MOMENTUM_SKIP)
            mom = mom.reindex(alloc_names)
            if mom.notna().sum() >= 2:
                w = apply_momentum_tilt(w, mom, MOMENTUM_LAMBDA)
            # Too few names carry a full 12-1 window to rank meaningfully; the
            # book falls back to plain ERC rather than tilting on noise. The
            # caller can see this happened via the `nco_momentum_names` attr.
    else:
        raise ValueError(f"no weight rule for registered method {_m!r}")

    w = np.nan_to_num(w, nan=0.0)
    if w.sum() <= 1e-12:
        return empty
    w = w / w.sum()

    # Risk balance as SOLVED, over the full eligible set and before any selection
    # or cap. Kept separately from the realised figure below because the two
    # answer different questions: this one says whether the optimiser converged,
    # the realised one says what the book the user actually holds looks like
    # after top-N selection and the position cap have moved it. Conflating them
    # makes a correct ERC solve look like a failed one.
    #
    # Undefined for a style that solves nothing: 1/N has no solution to converge
    # to, and its weight vector does not even span the estimation universe.
    if _needs_cov and cov_ok and solver_cov is not None:
        _rc_solved = risk_contributions(w, solver_cov)
        _rc_solved_disp = (float(np.std(_rc_solved) / np.mean(_rc_solved))
                           if np.mean(_rc_solved) > 1e-18 else 0.0)
    else:
        _rc_solved_disp = float("nan")

    # Sorted by weight, and STABLY. Equal weight makes every entry a tie, so an
    # unstable sort would leave quicksort's partition order to decide which N of
    # them the book holds — arbitrary, and liable to change under an unrelated
    # pandas upgrade. A stable sort keeps ties in universe order, which for an
    # index universe is its published constituent order.
    ser = pd.Series(w, index=alloc_names).sort_values(ascending=False, kind="stable")
    # Drop names the allocator zeroed out BEFORE selecting. Corner-solution
    # optimisers (minimum variance, maximum diversification) put most names at
    # exactly 0, and carrying those into the top-N selection would fill the book
    # with zero-weight rows that the cap logic then has to reason about.
    #
    # This is also why Max Diversification was withdrawn as a shipped style: it
    # routinely zeroed enough names that the book came back SHORTER than the
    # position count the user asked for (10 of a requested 15 on this universe).
    # A style that silently re-decides how many positions you hold is not a
    # weighting method. `nco_positions_short` below makes any recurrence visible
    # rather than silent.
    n_nonzero = int((ser > 1e-9).sum())
    ser = ser[ser > 1e-9]
    if ser.empty:
        return empty
    chosen = ser.head(min(num_positions, len(ser)))
    chosen = chosen / chosen.sum()

    wv = _apply_cap(chosen.to_numpy(dtype=float), max_pos_pct)
    n = len(wv)
    cap_eff = max(max_pos_pct, 1.0 / n)

    sel = list(chosen.index)
    # Which HOLDINGS carry a covariance estimate. Identical to `sel` for every
    # covariance-driven style. On an equal-weight book it can be a strict subset,
    # and the diagnostics below are then reported over that subset with the share
    # of book weight they cover recorded in `nco_rc_coverage` — rather than
    # quietly implying they describe the whole book.
    covered = np.array([bool(cov_ok and s in est_pos) for s in sel])

    rc = np.full(n, np.nan)
    ann_vol = np.full(n, np.nan)
    corr_to_book = np.full(n, np.nan)
    cluster_col = np.full(n, np.nan)
    port_var = float("nan")
    rc_coverage = 0.0

    if covered.any() and cov is not None:
        cidx = [est_pos[s] for s, ok in zip(sel, covered) if ok]
        sub_cov = cov[np.ix_(cidx, cidx)]
        w_cov = wv[covered]
        rc_coverage = float(w_cov.sum())
        # Renormalised WITHIN the covered sub-book, so every figure below reads
        # as "of the risk this book's measurable part carries". At full coverage
        # — every style except a partially estimable equal-weight run — the
        # renormalisation is by 1.0 and these are exactly the same numbers as
        # before the estimation set and the allocation set were separated.
        wc = (w_cov / w_cov.sum() if w_cov.sum() > 1e-18
              else np.full(len(cidx), 1.0 / len(cidx)))
        port_var = float(wc @ sub_cov @ wc)
        # Marginal risk contribution, normalised to sum to 1 — shows whether the
        # clustering actually balanced risk or merely balanced capital.
        _rc = wc * (sub_cov @ wc)
        _rc = (_rc / _rc.sum() if abs(_rc.sum()) > 1e-18
               else np.full(len(cidx), 1.0 / len(cidx)))
        rc[covered] = _rc
        # Per-asset diagnostics for the risk heatmap: annualized volatility, and
        # each holding's correlation to the finished book (how much it moves WITH
        # the portfolio, i.e. how little it diversifies).
        ann_vol[covered] = np.sqrt(np.diag(sub_cov)) * np.sqrt(252)
        book_ret = R[:, cidx] @ wc
        corr_to_book[covered] = np.nan_to_num(np.array([
            float(np.corrcoef(R[:, j], book_ret)[0, 1]) if np.std(R[:, j]) > 1e-12 else 0.0
            for j in cidx
        ], dtype=float), nan=0.0)
        cluster_col[covered] = [float(lab_by_name.get(s, 0))
                                for s, ok in zip(sel, covered) if ok]

    px_arr = np.array([float(prices.get(s, np.nan)) for s in sel], dtype=float)
    # Momentum is carried per-holding so the risk profile chart can show the
    # tilt that was actually applied, not a re-derivation of it. Methods that do
    # not use momentum emit NaN, and the chart drops the row.
    _mom_sel = mom.reindex(sel) if _spec["uses_momentum"] else pd.Series(
        np.nan, index=sel)
    _mom_z = (rank_z(_mom_sel) if _spec["uses_momentum"] and _mom_sel.notna().sum() >= 2
              else pd.Series(np.nan, index=sel))
    out = pd.DataFrame({
        "symbol": sel,
        "price": px_arr,
        "weightage_pct": wv * 100.0,
        "cluster": cluster_col,
        "risk_contribution": rc,
        "volatility": ann_vol,
        "corr_to_book": corr_to_book,
        "momentum": _mom_sel.to_numpy(dtype=float),
        "momentum_z": _mom_z.to_numpy(dtype=float),
    })
    out = out[out["price"].notna() & (out["price"] > 0)].copy()
    if out.empty:
        return empty
    out["weightage_pct"] = out["weightage_pct"] / out["weightage_pct"].sum() * 100.0

    # ── Gross exposure ───────────────────────────────────────────────────────
    # Every style up to here is fully invested, and `nco_gross_exposure` is 1.0
    # for all of them. A style with `holds_cash` is scaled toward a volatility
    # target instead, and the shortfall is cash ON PURPOSE rather than the
    # integer-lot residue the top-up below exists to mop up. The two must not be
    # confused: the app reads this attr so it reports an intentional cash holding
    # as intended, not as a failure to deploy.
    #
    # The target is measured on the weights ACTUALLY held — after selection, the
    # cap and this renormalisation — not on the pre-selection weights. Truncating
    # to `num_positions` changes the book's volatility, so targeting the
    # untruncated book would target a portfolio nobody holds.
    _gross = 1.0
    if bool(_spec.get("holds_cash", False)):
        _final_w = out["weightage_pct"].to_numpy(dtype=float) / 100.0
        _est_idx = {s: i for i, s in enumerate(est_names)}
        _ii = [_est_idx[s] for s in out["symbol"].astype(str) if s in _est_idx]
        if cov is not None and len(_ii) == len(out):
            _scale = vol_target_scale(_final_w, cov[np.ix_(_ii, _ii)],
                                      BLOCK_TARGET_VOL)
        else:
            _scale = 1.0
        _gross = float(np.clip(_block_gate_gross * _scale, 0.0, 1.0))
        out["weightage_pct"] = out["weightage_pct"] * _gross

    # Capital this book is allowed to put to work. For a fully invested style it
    # is the whole of it, which is the previous behaviour exactly.
    _invest = capital * _gross
    out["units"] = np.floor((capital * out["weightage_pct"] / 100.0) / out["price"])
    # Flooring to whole shares alone left up to ~14% of capital idle on a Rs 5L, 50-name
    # book (91.6% invested on average 2020-26); every measured figure assumes a fully
    # invested book. The leftover is spent one share at a time on the holding furthest
    # below its target value, never past the position cap, until no further share is
    # affordable (the v12.2 audit).
    # copy=True because pandas 3's copy-on-write returns a READ-ONLY view here, and
    # the water-filling top-up below writes into these arrays in place: without it
    # every curation raises "assignment destination is read-only" on pandas >= 3.
    # Unrelated to the block styles; found while testing them on pandas 3.0.5.
    _units = out["units"].to_numpy(dtype=float, copy=True)
    _px_u = out["price"].to_numpy(dtype=float, copy=True)
    _target = capital * out["weightage_pct"].to_numpy(dtype=float) / 100.0
    _cap_value = max(cap_eff, 1.0 / len(out)) * capital + 1e-9
    # Against `_invest`, not `capital`: the top-up spends the integer-lot residue,
    # and must not reach into a vol target's deliberate cash reserve.
    _cash = float(_invest - (_units * _px_u).sum())
    _topped = 0
    # The same result as buying one share at a time for the holding furthest below target, but
    # computed by water-filling: among the names still affordable (a share fits the cash and the
    # cap), find by bisection the lowest level L whose shares — every share bought while a name's
    # gap to target is above L — fit the cash, and buy them; a name whose share no longer fits
    # drops out, and the rest fill again. At most one round per name. One share at a time took
    # ~1e5 steps on a book of sub-dollar coins (SHIB ~1.2e-5, XLM, DOGE).
    for _ in range(len(_units) + 5):
        _room = np.floor((_cap_value - _units * _px_u) / _px_u)
        _ok = (_px_u <= _cash + 1e-9) & (_room >= 1)
        if not _ok.any():
            break
        _p, _g, _r = _px_u[_ok], (_target - _units * _px_u)[_ok], _room[_ok]

        def _take(level):
            return np.clip(np.ceil((_g - level) / _p), 0.0, _r)

        _hi = float(_g.max())                        # nothing is bought above the largest gap
        _lo = float((_g - _r * _p).min()) - 1.0      # everything affordable within the cap
        if float((_take(_lo) * _p).sum()) <= _cash + 1e-9:
            _hi = _lo
        else:
            for _ in range(200):
                _mid = 0.5 * (_lo + _hi)
                if float((_take(_mid) * _p).sum()) <= _cash + 1e-9:
                    _hi = _mid
                else:
                    _lo = _mid
        _k = _take(_hi)
        if _k.sum() <= 0:                            # the next share of every name exceeds the cash
            _i = int(np.argmax(np.where(_p <= _cash + 1e-9, _g, -np.inf)))
            _k = np.zeros_like(_g)
            _k[_i] = 1.0
        _units[_ok] += _k
        _cash -= float((_k * _p).sum())
        _topped += int(_k.sum())
    out["units"] = _units
    out["value"] = out["units"] * out["price"]
    # Rows that hold no share even after the top-up (the price exceeds the cash left or the
    # cap): in the book, unfunded. Any
    # style can produce them (a small weight on an expensive name). Recorded so the app
    # can say so, never hidden.
    _unfunded = out.loc[out["units"] <= 0, "symbol"].astype(str).tolist()

    out.attrs["nco_method"] = _m
    out.attrs["nco_method_label"] = _spec["label"]
    out.attrs["nco_method_family"] = _spec["family"]
    out.attrs["nco_method_formula"] = _spec["formula"]
    out.attrs["nco_rc_target"] = _spec["rc_target"]
    out.attrs["nco_uses_clusters"] = bool(_spec["uses_clusters"])
    out.attrs["nco_uses_momentum"] = bool(_spec["uses_momentum"])
    out.attrs["nco_needs_covariance"] = bool(_needs_cov)
    out.attrs["nco_needs_blocks"] = bool(_spec.get("needs_blocks", False))
    out.attrs["nco_holds_cash"] = bool(_spec.get("holds_cash", False))
    # 1.0 for every fully invested style. Below 1.0 only when the style holds cash
    # by design, in which case `capital * (1 - nco_gross_exposure)` is intended to
    # be uninvested and is NOT a deployment shortfall.
    out.attrs["nco_gross_exposure"] = float(_gross)
    out.attrs["nco_block_gate_gross"] = float(_block_gate_gross)
    if bool(_spec.get("needs_blocks", False)):
        out.attrs["nco_block_coverage"] = float(_block_cov)
        _sym_block = out["symbol"].astype(str).map(lambda s: block_of(s) or "unmapped")
        out.attrs["nco_block_weights"] = {
            b: float(out.loc[_sym_block == b, "weightage_pct"].sum() / 100.0)
            for b in list(ETF_BLOCKS) + (["unmapped"] if (_sym_block == "unmapped").any() else [])}
    out.attrs["nco_cov_estimable"] = bool(cov_ok)
    out.attrs["nco_clusters"] = int(k)
    out.attrs["nco_silhouette"] = float(sil)
    out.attrs["nco_obs"] = int(len(rets))
    out.attrs["nco_obs_per_asset"] = float(len(rets) / n_est) if n_est else float("nan")
    if _hrp_windows is not None:
        # The staggered windows HRP averaged (sessions back = HRP_STEP × each entry).
        out.attrs["nco_hrp_windows"] = list(_hrp_windows)
    out.attrs["nco_dead_quotes"] = dict(rets.attrs.get("dead", {}))
    out.attrs["nco_degenerate"] = dict(rets.attrs.get("degenerate", {}))
    # The set the ALLOCATOR worked over, and the (possibly smaller) set the risk
    # numbers were estimated on. They differ only when a style that needs no
    # covariance holds a name that has none.
    out.attrs["nco_universe"] = int(len(alloc_names))
    out.attrs["nco_estimation_universe"] = int(n_est)
    # The volatility of the book AS HELD. port_var is computed on weights
    # renormalised within the covered sub-book, so for a style holding cash by
    # design it describes the invested sleeve, not the book: a vol-targeted book at
    # 65% gross showed 15.3% here while actually running at 10.0%, which is the
    # number the target exists to deliver. Scaling by gross makes the headline
    # figure describe what the holder owns; the unscaled sleeve figure is kept
    # alongside it, because that is what the risk decomposition below is computed on.
    _vol_invested = (float(np.sqrt(max(port_var, 0.0)) * np.sqrt(252))
                     if np.isfinite(port_var) else float("nan"))
    out.attrs["nco_port_vol_ann"] = _vol_invested * _gross
    out.attrs["nco_port_vol_ann_invested"] = _vol_invested
    # What share of the book's weight the risk figures above actually describe.
    # 1.0 for every covariance-driven style, by construction.
    out.attrs["nco_rc_coverage"] = float(rc_coverage)
    out.attrs["nco_positions_uncovered"] = int(out["risk_contribution"].isna().sum())
    out.attrs["max_pos_pct_eff"] = float(cap_eff)
    out.attrs["min_pos_pct_eff"] = 0.0
    # Risk-balance diagnostics. `rc_dispersion` is the coefficient of variation
    # of the risk contributions: 0 is perfect equal-risk, and it is the number
    # that says whether ERC actually achieved what it targets. `rc_concentration`
    # is the heaviest holding's risk share against its equal share — the header
    # card's "Risk Concentration".
    _rc_fin = rc[np.isfinite(rc)]
    _rc_sel = _rc_fin[_rc_fin > 0] if (_rc_fin > 0).any() else _rc_fin
    out.attrs["nco_rc_dispersion"] = (float(np.std(_rc_sel) / np.mean(_rc_sel))
                                      if len(_rc_sel) and np.mean(_rc_sel) > 1e-18
                                      else float("nan"))
    out.attrs["nco_rc_dispersion_solved"] = float(_rc_solved_disp)
    out.attrs["nco_rc_concentration"] = (float(np.nanmax(rc) * len(_rc_fin))
                                         if len(_rc_fin) else float("nan"))
    # Position-count contract: the book must hold exactly what the user asked
    # for, unless the ELIGIBLE UNIVERSE itself is smaller. `nco_positions_short`
    # separates the two causes — a short book because the universe ran out is a
    # data condition the user can act on; a short book because the allocator
    # zeroed names out is an allocator defect.
    #
    # Eligibility, carried through so the UI can say why the book was built from
    # fewer names than the universe declares. `nco_universe_excluded` is what the
    # coverage rule kept OUT OF THE BOOK — empty for a style that excludes
    # nothing — while `nco_diagnostic_excluded` is what it kept out of the RISK
    # NUMBERS, which is the same set for a covariance-driven style and a
    # strictly milder statement for equal weight.
    _excl = dict(rets.attrs.get("excluded", {})) if not rets.empty else {}
    _degen = dict(rets.attrs.get("degenerate", {})) if not rets.empty else {}
    out.attrs["nco_universe_requested"] = int(n_est + len(_excl) + len(_degen) if _needs_cov
                                              else len(alloc_names))
    out.attrs["nco_universe_excluded"] = dict(_excl) if _needs_cov else {}
    out.attrs["nco_diagnostic_excluded"] = dict(_excl)
    out.attrs["nco_coverage_required"] = float(rets.attrs.get("coverage_required", MIN_COVERAGE))
    out.attrs["nco_coverage_window"] = int(rets.attrs.get("coverage_window", len(rets)))
    out.attrs["nco_positions_requested"] = int(num_positions)
    out.attrs["nco_positions_delivered"] = int(len(out))
    out.attrs["nco_positions_nonzero"] = int(n_nonzero)
    out.attrs["nco_positions_short"] = max(0, int(num_positions) - int(len(out)))
    out.attrs["nco_positions_unfunded"] = int(len(_unfunded))
    out.attrs["nco_cash"] = float(max(_cash, 0.0))
    # n x cap <= 1: the cap pins every holding at exactly 1/n (10 positions at 10%, or any
    # count where the cap was relaxed to 1/n), so the style chose the names, not the weights.
    out.attrs["nco_flat_by_cap"] = bool(len(out) * max(cap_eff, 1.0 / len(out)) <= 1.0 + 1e-9)
    out.attrs["nco_topup_shares"] = int(_topped)
    out.attrs["nco_unfunded_symbols"] = list(_unfunded)
    out.attrs["nco_short_cause"] = (
        "none" if len(out) >= num_positions
        else "universe" if len(alloc_names) <= num_positions or n_nonzero >= num_positions
        else "allocator_zeroed")
    out.attrs["nco_momentum_names"] = int(_mom_sel.notna().sum())
    out.attrs["nco_momentum_lambda"] = (float(MOMENTUM_LAMBDA) if _spec["uses_momentum"]
                                        else 0.0)
    out.attrs["nco_momentum_applied"] = bool(
        _spec["uses_momentum"] and _mom_sel.notna().sum() >= 2)
    # Full correlation matrix plus the cluster ordering, so the UI can draw the
    # correlation structure of the estimation universe. Ordering by the Ward
    # clusters is what makes the block structure visible; it is a diagnostic for
    # every style — HRP bisects its own single-linkage leaf order, not this one.
    # Absent when there was no estimable covariance to
    # draw, which the UI reads as "skip the Risk Structure section".
    if cov_ok:
        _order = [est_names[i] for i in np.argsort(labels, kind="stable")]
        out.attrs["corr_matrix"] = pd.DataFrame(
            corr, index=est_names, columns=est_names).loc[_order, _order]
        out.attrs["cluster_order"] = _order
        out.attrs["cluster_labels"] = dict(lab_by_name)
    # Stable, so ties keep the order the allocator filled them in: universe
    # order for 1/N.
    return out.sort_values("weightage_pct", ascending=False, kind="stable").reset_index(drop=True)


__all__ = [
    "METHODS",
    "METHOD_ORDER",
    "METHOD_SPECS",
    "method_spec",
    "MOMENTUM_LAMBDA",
    "MOMENTUM_LOOKBACK",
    "MOMENTUM_SKIP",
    "hrp_staggered",
    "HRP_WINDOWS",
    "correlation_distance",
    "inverse_variance",
    "ETF_BLOCKS",
    "MIN_BLOCK_COVERAGE",
    "BLOCK_TARGET_VOL",
    "BLOCK_MAX_WEIGHT",
    "BLOCK_TREND_LOOKBACK",
    "block_of",
    "block_coverage",
    "block_weights",
    "_inner_weights",
    "portfolio_vol_ann",
    "trend_breadth",
    "vol_target_scale",
    "ledoit_wolf",
    "cluster_assets",
    "risk_contributions",
    "hrp_weights",
    "erc_weights",
    "momentum_scores",
    "rank_z",
    "apply_momentum_tilt",
    "build_returns_matrix",
    "build_price_matrix",
    "compute_nco_portfolio",
]
