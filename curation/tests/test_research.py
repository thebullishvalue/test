"""
Tests for the research layer.

A measuring instrument that is wrong is worse than no instrument, because it
produces confident numbers. These checks are mostly about the harness itself: that
a single-name buy-and-hold reproduces that name's own return exactly, that nothing
reads a price before it exists, that costs and turnover reconcile against the trade
log, and that the no-trade band actually suppresses trades.

Run: python tests/test_research.py
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from research.blocks import BLOCKS, TwoLayer, block_of, unclassified
from research.costs import CostModel, build_liquidity, tiered_spread_bps
from research.metrics import sharpe_standard_error, summarise, information_ratio
from research.models import BuyAndHold, EqualWeight, InverseVolatility, RandomK
from research.walkforward import BacktestConfig, build_panel, rebalance_dates, run_backtest

FAILURES = []


def check(cond, label, detail=''):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  [{detail}]" if detail else ''))
    if not cond:
        FAILURES.append(label)


def make_bars(n_sym=6, n_days=500, seed=3, start_offsets=None):
    """Synthetic geometric random walks; `start_offsets` delays a symbol's listing."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range('2023-01-02', periods=n_days)
    bars = {}
    for i in range(n_sym):
        sym = f'S{i:02d}'
        shocks = rng.normal(0.0003, 0.010 + 0.004 * i, n_days)
        close = 100.0 * np.exp(np.cumsum(shocks))
        df = pd.DataFrame({
            'open': close * (1 + rng.normal(0, 0.002, n_days)),
            'high': close * (1 + np.abs(rng.normal(0, 0.004, n_days))),
            'low': close * (1 - np.abs(rng.normal(0, 0.004, n_days))),
            'close': close,
            'volume': rng.integers(200_000, 3_000_000, n_days).astype(float),
        }, index=dates)
        off = (start_offsets or {}).get(sym, 0)
        bars[sym] = df.iloc[off:]
    return bars


FREE = CostModel(brokerage_bps=0, exchange_bps=0, sebi_bps=0, stamp_bps=0,
                 stt_sell_bps=0, impact_coef=0, spread_multiple=0, unknown_spread_bps=0)


def main():
    bars = make_bars()
    liq = build_liquidity(bars)
    syms = sorted(bars)
    cfg = BacktestConfig(capital=1_000_000.0, start=None, end=None)

    print("\n=== 1) harness reproduces a single name exactly, with no costs ===")
    res = run_backtest(BuyAndHold('S00'), bars, liq, cfg, FREE)
    px = bars['S00']['close']
    expected = float(px.iloc[-1] / px.iloc[0] - 1.0)
    check(abs(res.summary.total_return - expected) < 1e-9,
          'buy-and-hold total return equals the underlying',
          f'got {res.summary.total_return:.10f} vs {expected:.10f}')
    check(len(res.trades) == 1 and res.trades.iloc[0]['side'] == 'buy',
          'buy-and-hold trades exactly once', f'{len(res.trades)} trades')

    print("\n=== 2) costs reduce return, monotonically in assumed spread ===")
    exact = BacktestConfig(capital=1_000_000.0, band_abs=0.0, band_rel=0.0)
    cagrs = [run_backtest(EqualWeight(syms), bars, liq, exact,
                          CostModel(spread_multiple=m)).summary.cagr
             for m in (0.0, 1.0, 2.0, 4.0)]
    check(all(a > b for a, b in zip(cagrs, cagrs[1:])),
          'CAGR strictly decreasing as assumed spread rises (band pinned to 0)',
          ' > '.join(f'{c:.4%}' for c in cagrs))

    print("\n=== 3) the no-trade band actually suppresses trading ===")
    tight = run_backtest(EqualWeight(syms), bars, liq,
                         BacktestConfig(capital=1e6, band_abs=0.0, band_rel=0.0), FREE)
    wide = run_backtest(EqualWeight(syms), bars, liq,
                        BacktestConfig(capital=1e6, band_abs=1.0, band_rel=1.0), FREE)
    check(len(wide.trades) < len(tight.trades),
          'a wide band trades less than a tight one',
          f'{len(wide.trades)} vs {len(tight.trades)}')
    check(len(wide.trades) == len(syms),
          'an infinite band trades only the initial buys', f'{len(wide.trades)}')

    print("\n=== 4) turnover and cost reconcile against the trade log ===")
    r = run_backtest(EqualWeight(syms), bars, liq, cfg, CostModel())
    check(abs(r.total_cost - float(r.trades['cost'].sum())) < 1e-6,
          'reported total cost equals the sum of trade costs')
    first = r.turnover.index[0]
    notional = float(r.trades[r.trades['date'] == first]['notional'].sum())
    check(abs(r.turnover.loc[first] - notional / cfg.capital) < 1e-6,
          'turnover equals traded notional over equity',
          f'{r.turnover.loc[first]:.4f}')
    check(r.turnover.loc[first] > 0.99,
          'the first rebalance invests essentially the whole book',
          f'{r.turnover.loc[first]:.4f}')

    print("\n=== 5) no lookahead: truncating the future changes nothing ===")
    asof = bars['S00'].index[300]
    full = InverseVolatility(bars).target_weights(asof)
    trunc_bars = {s: d.loc[d.index <= asof] for s, d in bars.items()}
    trunc = InverseVolatility(trunc_bars).target_weights(asof)
    same = (set(full) == set(trunc)
            and all(abs(full[k] - trunc[k]) < 1e-12 for k in full))
    check(same, 'InverseVol weights identical with and without future bars',
          f'{len(full)} names')

    liq_full = build_liquidity(bars)['S00']
    liq_trunc = build_liquidity(trunc_bars)['S00']
    check(abs(float(liq_full.loc[asof]) - float(liq_trunc.loc[asof])) < 1e-6,
          'trailing liquidity at a date ignores later bars')

    print("\n=== 6) an unlisted symbol cannot be held ===")
    late = make_bars(n_sym=3, start_offsets={'S02': 400})
    lres = run_backtest(EqualWeight(sorted(late)), late, build_liquidity(late),
                        BacktestConfig(capital=1e6), FREE)
    early = lres.target_weights.index[0]
    check('S02' not in lres.target_weights.columns
          or lres.target_weights.loc[early].get('S02', 0.0) == 0.0,
          'a symbol with no bar yet gets zero weight')
    check(abs(lres.target_weights.loc[early].sum() - 1.0) < 1e-9,
          'weights renormalise onto the listed names',
          f'{lres.target_weights.loc[early].sum():.10f}')

    print("\n=== 7) weights never exceed the cap, and sum to one ===")
    iv = InverseVolatility(bars, max_weight=0.20).target_weights(bars['S00'].index[-1])
    check(abs(sum(iv.values()) - 1.0) < 1e-9, 'InverseVol weights sum to 1',
          f'{sum(iv.values()):.10f}')
    check(max(iv.values()) <= 0.20 + 1e-9, 'InverseVol respects the weight cap',
          f'max {max(iv.values()):.4f}')

    print("\n=== 8) metrics: error bars and excess-return handling ===")
    check(sharpe_standard_error(1.0, 252 * 3) > sharpe_standard_error(1.0, 252 * 10),
          'Sharpe standard error shrinks with more history')
    flat = pd.Series([0.0] * 300)
    check(summarise(flat, rf_annual=0.0).sharpe == 0.0,
          'a flat series has zero Sharpe, not a divide-by-zero')
    rf_only = pd.Series([(1.065) ** (1 / 252) - 1] * 504)
    s = summarise(rf_only, rf_annual=0.065)
    check(abs(s.sharpe) < 1e-6,
          'earning exactly the risk-free rate gives Sharpe 0',
          f'{s.sharpe:.8f}')
    ir = information_ratio(pd.Series([0.001] * 252), pd.Series([0.001] * 252))
    check(abs(ir['info_ratio']) < 1e-9, 'IR against itself is zero')

    print("\n=== 9) cost model: the ETF STT schedule and liquidity tiers ===")
    cm = CostModel()
    check(cm.statutory_bps('sell') > cm.statutory_bps('buy') - cm.stamp_bps,
          'STT applies on the sell side only')
    check(tiered_spread_bps(200e7) < tiered_spread_bps(1e7) < tiered_spread_bps(0.1e7),
          'assumed spread widens as turnover falls',
          f'{tiered_spread_bps(200e7)}/{tiered_spread_bps(1e7)}/{tiered_spread_bps(0.1e7)}')
    check(cm.impact_bps(1e6, 1e8) < cm.impact_bps(1e7, 1e8),
          'impact rises with participation')
    check(cm.cost('buy', 1e6, np.nan) > cm.cost('buy', 1e6, 1e9),
          'unknown liquidity is assumed expensive, not free')

    print("\n=== 10) random-K is a fair null ===")
    r1 = run_backtest(RandomK(syms, 3, 7), bars, liq, cfg, FREE)
    r2 = run_backtest(RandomK(syms, 3, 7), bars, liq, cfg, FREE)
    check(abs(r1.summary.total_return - r2.summary.total_return) < 1e-12,
          'a given seed is reproducible')
    r3 = run_backtest(RandomK(syms, 3, 8), bars, liq, cfg, FREE)
    check(abs(r1.summary.total_return - r3.summary.total_return) > 1e-9,
          'different seeds give different portfolios')
    check(all(abs(row.sum() - 1.0) < 1e-9
              for _, row in r1.target_weights.iterrows()),
          'random-K weights sum to 1 at every rebalance')

    print("\n=== 11) rebalance schedule ===")
    dates = pd.bdate_range('2024-01-01', periods=300)
    me = rebalance_dates(dates, 'ME')
    qe = rebalance_dates(dates, 'QE')
    check(len(me) > len(qe), 'month-end rebalances more often than quarter-end',
          f'{len(me)} vs {len(qe)}')
    check(me[0] == dates[0], 'the first trading day is always a rebalance')
    check(len(set(me)) == len(me), 'no duplicate rebalance dates')

    print("\n=== 12) normalisation is the model's decision, not the engine's ===")
    # This contract exists because breaking it is silent and self-flattering: with
    # the engine refusing to renormalise, EqualWeight parked 13% of the book in
    # cash and its Sharpe went UP, making the benchmark easier to beat.
    class Partial:
        name = 'Partial'
        renormalise = False
        def target_weights(self, asof):
            return {s: 0.2 for s in syms[:2]}

    class Full:
        name = 'Full'
        renormalise = True
        def target_weights(self, asof):
            return {s: 0.2 for s in syms[:2]}

    p_res = run_backtest(Partial(), bars, liq, cfg, FREE)
    f_res = run_backtest(Full(), bars, liq, cfg, FREE)
    check(abs(p_res.target_weights.iloc[0].sum() - 0.4) < 1e-9,
          'renormalise=False keeps the stated gross exposure',
          f'{p_res.target_weights.iloc[0].sum():.4f}')
    check(abs(f_res.target_weights.iloc[0].sum() - 1.0) < 1e-9,
          'renormalise=True scales to fully invested',
          f'{f_res.target_weights.iloc[0].sum():.4f}')
    check(getattr(EqualWeight(syms), 'renormalise', True) is True,
          'EqualWeight renormalises by default (it means "equal across what is listed")')
    check(p_res.summary.ann_vol < f_res.summary.ann_vol,
          'holding cash lowers realised volatility',
          f'{p_res.summary.ann_vol:.2%} vs {f_res.summary.ann_vol:.2%}')

    print("\n=== 13) idle cash earns the short rate, exactly ===")
    class AllCash:
        name = 'AllCash'
        renormalise = False
        def target_weights(self, asof):
            return {}
    c_res = run_backtest(AllCash(), bars, liq,
                         BacktestConfig(capital=1e6, rf_annual=0.065), FREE)
    check(abs(c_res.summary.cagr - 0.065) < 5e-4,
          'an all-cash book compounds at the risk-free rate',
          f'{c_res.summary.cagr:.4%}')
    check(abs(c_res.summary.sharpe) < 1e-6,
          'an all-cash book has Sharpe zero, not a positive one',
          f'{c_res.summary.sharpe:.8f}')

    print("\n=== 14) the block map covers the real universe ===")
    import market_data
    real = list(market_data.load_symbols())
    check(unclassified(real) == [],
          'every symbol in symbols.txt belongs to exactly one block',
          f'unmapped: {unclassified(real)}')
    flat = [s for ms in BLOCKS.values() for s in ms]
    check(len(flat) == len(set(flat)), 'no symbol appears in two blocks')
    check(block_of('GOLDIETF.NS') == 'metals'
          and block_of('MON100.NS') == 'global_equity',
          'blocks group by exposure, not by issuer')
    check(block_of('NOSUCH.NS') is None, 'an unknown symbol maps to no block')

    print("\n=== 15) TwoLayer: breadth, caps, and de-risking ===")
    tl_blocks = {'a': syms[:2], 'b': syms[2:4], 'c': syms[4:]}
    tl = TwoLayer(bars, blocks=tl_blocks, vol_lookback=60, min_obs=30,
                  use_trend=False, use_vol_target=False, max_block=0.50)
    w = tl.target_weights(bars[syms[0]].index[-1])
    check(set(w) == set(syms),
          'with no gate every available name is held -- full breadth, never a subset',
          f'{len(w)} of {len(syms)}')
    check(abs(sum(w.values()) - 1.0) < 1e-6,
          'ungated TwoLayer is fully invested', f'{sum(w.values()):.6f}')
    for b, members in tl_blocks.items():
        got = sum(w[s] for s in members if s in w)
        check(got <= 0.50 + 1e-6, f'block {b} respects the 50% cap', f'{got:.4f}')
    tgt = TwoLayer(bars, blocks=tl_blocks, min_obs=30, use_trend=False,
                   use_vol_target=True, target_vol=0.01)
    wv = tgt.target_weights(bars[syms[0]].index[-1])
    check(sum(wv.values()) < 0.5,
          'an unreachably low vol target forces most of the book into cash',
          f'gross {sum(wv.values()):.4f}')
    check(getattr(tgt, 'renormalise', True) is False,
          'TwoLayer declares that it must NOT be renormalised')
    hi = TwoLayer(bars, blocks=tl_blocks, min_obs=30, use_trend=False,
                  use_vol_target=True, target_vol=5.0)
    check(abs(sum(hi.target_weights(bars[syms[0]].index[-1]).values()) - 1.0) < 1e-6,
          'vol targeting never levers above fully invested')

    print()
    if FAILURES:
        print(f"{len(FAILURES)} CHECK(S) FAILED:")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("ALL RESEARCH CHECKS PASSED")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
