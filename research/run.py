"""
CLI: reproduce the verdict.

    python -m research.run --sync                      # refresh the bar store
    python -m research.run --start 2024-07-01          # headline table
    python -m research.run --engine --bootstrap 2000   # include the curation engine
    python -m research.run --sensitivity               # does it survive worse costs?

Snapshots and the engine's per-date cache are expensive to build (~4 minutes each)
and are persisted under data/cache, so only the first run pays for them.
"""

from __future__ import annotations
import argparse
import os
import pickle
import sys
import time

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'data', 'cache')


def _snapshots(bars, history_days: int):
    import market_data
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f'snapshots_{history_days}.pkl')
    if os.path.exists(path):
        with open(path, 'rb') as fh:
            return pickle.load(fh)
    t = time.time()
    snaps = market_data.build_snapshots(
        frames=bars, history_days=history_days,
        progress=lambda f, txt: print(f"\r  {f:5.0%} {txt}", end='', flush=True))
    print(f"\n  built {len(snaps)} snapshots in {time.time() - t:.0f}s")
    with open(path, 'wb') as fh:
        pickle.dump(snaps, fh)
    return snaps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sync', action='store_true', help='refresh the bar store first')
    ap.add_argument('--start', default='2024-07-01')
    ap.add_argument('--end', default=None)
    ap.add_argument('--rebalance', default='ME', help="pandas offset: ME, QE, W-FRI")
    ap.add_argument('--positions', type=int, default=15)
    ap.add_argument('--bootstrap', type=int, default=2000,
                    help='random-K draws; 0 to skip')
    ap.add_argument('--engine', action='store_true',
                    help='include the live curation engine (slow first run)')
    ap.add_argument('--history-days', type=int, default=900,
                    help='snapshot depth for the engine')
    ap.add_argument('--train-days', type=int, default=250)
    ap.add_argument('--spread-multiple', type=float, default=1.0)
    ap.add_argument('--sensitivity', action='store_true',
                    help='sweep the assumed spread 0x..4x')
    args = ap.parse_args(argv)

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo not in sys.path:
        sys.path.insert(0, repo)

    import logging
    logging.disable(logging.CRITICAL)
    import market_data
    from research import datastore as ds
    from research.costs import CostModel
    from research.evaluate import evaluate, format_report
    from research.models import InverseVolatility
    from research.walkforward import BacktestConfig

    symbols = list(market_data.load_symbols())
    if args.sync:
        print("syncing bars...")
        ds.sync(symbols)
    bars = ds.load(symbols + [ds.BENCHMARK_SYMBOL])
    print(f"loaded {len(bars)} series from {ds.STORE_DIR}")

    models = [InverseVolatility({s: b for s, b in bars.items() if s in set(symbols)})]
    if args.engine:
        from research.engine_adapter import load_engine, EngineModel
        print(f"building snapshots (history_days={args.history_days})...")
        snaps = _snapshots({s: b for s, b in bars.items() if s in set(symbols)},
                           args.history_days)
        em = EngineModel(load_engine(), snaps, train_days=args.train_days,
                         num_positions=args.positions)
        print("caching engine per-date portfolios...")
        em.build_cache(progress=lambda f, txt: print(f"\r  {f:5.0%} {txt}",
                                                     end='', flush=True))
        print()
        models.append(em)

    multiples = [0.0, 1.0, 2.0, 4.0] if args.sensitivity else [args.spread_multiple]
    for mult in multiples:
        cfg = BacktestConfig(start=args.start, end=args.end, rebalance=args.rebalance)
        out = evaluate(models, bars, symbols, cfg, CostModel(spread_multiple=mult),
                       bootstrap_k=args.positions,
                       bootstrap_n=args.bootstrap if args.bootstrap else None)
        print()
        print("=" * 104)
        print(format_report(out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
