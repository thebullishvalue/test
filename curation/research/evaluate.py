"""
The verdict: does a model beat the benchmarks, net of cost, by more than noise?

Reports three comparisons for every model, in rising order of difficulty:

1. Against the NIFTY 50. The easiest, and the least informative -- most of the
   answer is just how much equity beta the model happened to carry.
2. Against an equal-weight book of the same universe, rebalanced on the same
   schedule and paying the same costs. This is the benchmark that isolates
   selection skill, and it is stubborn.
3. Against the distribution of random portfolios holding the same number of names,
   sized and traded identically. This is the one that settles it. A percentile
   below ~95 means the result is consistent with having picked names out of a hat.

Every figure is net of modelled cost, and every Sharpe carries its standard error,
because on this universe the available history is short enough that the error bars
are the dominant term -- see `history_warning`.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .costs import CostModel, build_liquidity
from .metrics import TRADING_DAYS, information_ratio, sharpe_standard_error, summarise
from .models import BuyAndHold, EqualWeight, RandomK
from .walkforward import BacktestConfig, BacktestResult, run_backtest, build_panel


def history_warning(n_days: int, n_symbols: int) -> str:
    yrs = n_days / TRADING_DAYS
    se = sharpe_standard_error(1.0, n_days)
    return (f"{yrs:.2f} years of history over {n_symbols} symbols. "
            f"At a true Sharpe of 1.0 the standard error here is {se:.2f}, so a "
            f"95% interval spans roughly {1.0 - 1.96 * se:+.2f} to {1.0 + 1.96 * se:+.2f}. "
            f"Any ranking of strategies on this window is mostly noise.")


@dataclass
class Verdict:
    name: str
    summary: Dict[str, float]
    cost_drag_annual: float
    avg_turnover: float
    vs_benchmark: Dict[str, float]
    vs_equal_weight: Dict[str, float]
    bootstrap_percentile: Optional[float]
    bootstrap_n: int
    verdict: str


def _pct_rank(value: float, population: Sequence[float]) -> float:
    pop = np.asarray([p for p in population if np.isfinite(p)], dtype=float)
    if pop.size == 0:
        return float('nan')
    return float((pop < value).mean() * 100.0)


def run_bootstrap(symbols: Sequence[str], k: int, bars, liquidity,
                  config: BacktestConfig, costs: CostModel, n: int = 2000,
                  seed0: int = 10_000, progress=None) -> pd.DataFrame:
    """Distribution of random-K portfolios under identical rules."""
    rows = []
    for i in range(n):
        res = run_backtest(RandomK(symbols, k, seed0 + i), bars, liquidity,
                           config, costs)
        s = res.summary
        rows.append({'seed': seed0 + i, 'sharpe': s.sharpe, 'cagr': s.cagr,
                     'ann_vol': s.ann_vol, 'max_drawdown': s.max_drawdown,
                     'total_return': s.total_return})
        if progress and (i % 100 == 0 or i == n - 1):
            progress((i + 1) / n, f"bootstrap {i + 1}/{n}")
    return pd.DataFrame(rows)


def shuffled_block_bootstrap(bars, symbols: Sequence[str], blocks: Dict[str, list],
                             liquidity, config: BacktestConfig, costs: CostModel,
                             n: int = 500, seed: int = 42, progress=None,
                             **model_kwargs) -> pd.DataFrame:
    """
    The null for a block allocator: keep the block SIZES, randomise membership.

    A random-K null cannot test a block model, because the block structure itself
    does most of the work. The real objection to a hand-made classification is that
    it was drawn knowing which assets did well -- so the right null holds the
    mechanism fixed and destroys only the economic grouping. If the real map beats
    this distribution, the classification carries information beyond its shape.
    """
    from .blocks import TwoLayer
    rng = np.random.default_rng(seed)
    names, sizes = list(blocks), [len(v) for v in blocks.values()]
    universe = {s: b for s, b in bars.items() if s in set(symbols)}
    rows = []
    for i in range(n):
        perm = list(rng.permutation(list(symbols)))
        shuffled, k = {}, 0
        for nm, sz in zip(names, sizes):
            shuffled[nm] = perm[k:k + sz]
            k += sz
        r = run_backtest(TwoLayer(universe, blocks=shuffled, **model_kwargs),
                         bars, liquidity, config, costs)
        rows.append({'sharpe': r.summary.sharpe, 'cagr': r.summary.cagr,
                     'max_drawdown': r.summary.max_drawdown})
        if progress and (i % 50 == 0 or i == n - 1):
            progress((i + 1) / n, f"block shuffle {i + 1}/{n}")
    return pd.DataFrame(rows)


def evaluate(models: List, bars: Dict[str, pd.DataFrame], symbols: Sequence[str],
             config: BacktestConfig, costs: Optional[CostModel] = None,
             benchmark_symbol: str = '^NSEI', bootstrap_k: Optional[int] = None,
             bootstrap_n: int = 2000, progress=None) -> dict:
    costs = costs or CostModel()
    liquidity = build_liquidity(bars)

    bench = run_backtest(BuyAndHold(benchmark_symbol), bars, liquidity, config, costs) \
        if benchmark_symbol in bars else None
    eqw = run_backtest(EqualWeight(list(symbols)), bars, liquidity, config, costs)

    boot = pd.DataFrame()
    if bootstrap_k:
        boot = run_bootstrap(symbols, bootstrap_k, bars, liquidity, config, costs,
                             n=bootstrap_n, progress=progress)

    results: Dict[str, BacktestResult] = {'EqualWeight': eqw}
    if bench is not None:
        results[bench.name] = bench
    for m in models:
        results[getattr(m, 'name', m.__class__.__name__)] = run_backtest(
            m, bars, liquidity, config, costs, progress=progress)

    verdicts = []
    for name, res in results.items():
        pct = _pct_rank(res.summary.sharpe, boot['sharpe']) if not boot.empty else None
        if pct is None:
            v = 'no bootstrap run'
        elif not np.isfinite(pct):
            v = 'bootstrap degenerate'
        elif pct >= 95.0:
            v = 'beats the random-K null at 95%'
        elif pct >= 80.0:
            v = 'suggestive, not significant'
        else:
            v = 'INDISTINGUISHABLE from picking names at random'
        verdicts.append(Verdict(
            name=name, summary=res.summary.as_dict(),
            cost_drag_annual=res.cost_drag_annual,
            avg_turnover=float(res.turnover.mean()) if len(res.turnover) else 0.0,
            vs_benchmark=information_ratio(res.returns, bench.returns) if bench is not None else {},
            vs_equal_weight=information_ratio(res.returns, eqw.returns),
            bootstrap_percentile=pct, bootstrap_n=int(len(boot)), verdict=v))

    panel = build_panel({s: b for s, b in bars.items() if s in set(symbols)})
    idx = panel.index
    if config.start:
        idx = idx[idx >= pd.Timestamp(config.start)]
    if config.end:
        idx = idx[idx <= pd.Timestamp(config.end)]

    return {'results': results, 'verdicts': verdicts, 'bootstrap': boot,
            'config': config, 'costs': costs,
            'window': {'start': str(idx[0].date()) if len(idx) else None,
                       'end': str(idx[-1].date()) if len(idx) else None,
                       'trading_days': int(len(idx))},
            'warning': history_warning(len(idx), len(symbols))}


def format_report(out: dict) -> str:
    w, lines = out['window'], []
    lines.append(f"WINDOW  {w['start']} -> {w['end']}  ({w['trading_days']} trading days)")
    lines.append(f"COSTS   spread_multiple={out['costs'].spread_multiple:.1f}  "
                 f"rebalance={out['config'].rebalance}  "
                 f"band={out['config'].band_abs:.3f}/{out['config'].band_rel:.2f}")
    lines.append("")
    lines.append(f"{'model':22s} {'CAGR':>7s} {'vol':>6s} {'Sharpe':>7s} {'+/-SE':>6s} "
                 f"{'maxDD':>7s} {'turn':>6s} {'cost':>6s} {'IR vs EW':>9s} {'pctile':>7s}")
    lines.append("-" * 104)
    for v in sorted(out['verdicts'], key=lambda x: -x.summary['sharpe']):
        s = v.summary
        pct = v.bootstrap_percentile
        lines.append(
            f"{v.name:22s} {s['cagr']:6.1%} {s['ann_vol']:6.1%} {s['sharpe']:7.2f} "
            f"{s['sharpe_se']:6.2f} {s['max_drawdown']:7.1%} "
            f"{v.avg_turnover:6.1%} {v.cost_drag_annual:6.2%} "
            f"{v.vs_equal_weight.get('info_ratio', float('nan')):9.2f} "
            f"{(f'{pct:.1f}' if pct is not None and np.isfinite(pct) else '-'):>7s}")
    lines.append("")
    lines.append("VERDICTS")
    for v in sorted(out['verdicts'], key=lambda x: -x.summary['sharpe']):
        lines.append(f"  {v.name:22s} {v.verdict}")
    lines.append("")
    lines.append("CAVEAT  " + out['warning'])
    return "\n".join(lines)
