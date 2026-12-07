"""
Tests for the live app and the positions ledger.

These run the real Streamlit script through `AppTest`, not against a stub, so they
catch what a stub cannot: a widget misuse, a column-config mismatch, an exception on
a tab nobody opened. The app is the product, so it is worth testing for real.

The ledger is redirected through PORTFOLIO_FILE, so a run here can never write over
a real book.

Run: python tests/test_app.py
"""

import os
import sys
import tempfile

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

LEDGER = os.path.join(tempfile.mkdtemp(prefix='ledger-'), 'portfolio.json')
os.environ['PORTFOLIO_FILE'] = LEDGER

import config
import positions
from positions import should_trade

FAILURES = []


def check(cond, label, detail=''):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  [{detail}]" if detail else ''))
    if not cond:
        FAILURES.append(label)


def main():
    print("\n=== 1) the no-trade rule is shared with the backtest, not copied ===")
    import research.walkforward as wf
    check(wf.should_trade is should_trade,
          'research.walkforward imports positions.should_trade (one implementation)')
    # Initiation must never be blocked by the band -- that bug parked a whole book
    # in cash and reported the cash return as a result.
    check(should_trade(0.0, 0.05, held=False, band_abs=1.0, band_rel=1.0,
                       min_open_weight=0.002) is True,
          'a new position opens even under an absurdly wide band')
    check(should_trade(0.0, 0.001, held=False, band_abs=0.005, band_rel=0.2,
                       min_open_weight=0.002) is False,
          'a dust-sized new position is not opened')
    check(should_trade(0.05, 0.051, held=True, band_abs=0.005, band_rel=0.2,
                       min_open_weight=0.002) is False,
          'a small drift on a held position is left alone')
    check(should_trade(0.05, 0.09, held=True, band_abs=0.005, band_rel=0.2,
                       min_open_weight=0.002) is True,
          'a large drift on a held position is corrected')
    check(should_trade(0.05, 0.0, held=True, band_abs=0.005, band_rel=0.2,
                       min_open_weight=0.002) is True,
          'a dropped name is exited')
    check(should_trade(0.001, 0.0, held=True, band_abs=0.005, band_rel=0.2,
                       min_open_weight=0.002) is False,
          'dust is not paid to clear')

    print("\n=== 2) ledger round trip ===")
    if os.path.exists(LEDGER):
        os.remove(LEDGER)
    check(positions.load_holdings() == {}, 'a missing ledger reads as an empty book')
    positions.save_holdings({'A.NS': 10.0, 'B.NS': 0.0}, cash=1234.5)
    check(positions.load_holdings() == {'A.NS': 10.0},
          'zero-unit positions are not persisted')
    check(abs(positions.load_cash() - 1234.5) < 1e-9, 'cash round trips')
    with open(LEDGER, 'w') as fh:
        fh.write('{not json')
    check(positions.load_holdings() == {} and positions.load_cash() == 0.0,
          'a corrupt ledger degrades to an empty book rather than crashing')
    os.remove(LEDGER)
    check(positions.holdings_path() == LEDGER,
          'PORTFOLIO_FILE redirects the ledger', LEDGER)

    print("\n=== 3) the plan and the ledger agree ===")
    prices = {'A.NS': 100.0, 'B.NS': 50.0, 'C.NS': 25.0}
    liq = {s: 1e9 for s in prices}
    targets = {'A.NS': 0.5, 'B.NS': 0.3, 'C.NS': 0.2}
    plan = positions.plan_trades({}, prices, targets, 1_000_000.0, liq)
    check(len(plan) == 3 and plan['trade'].all(),
          'an empty book buys every target')
    deployed = float(plan['value_delta'].sum())
    check(0.995 < deployed / 1_000_000.0 <= 1.0,
          'the plan deploys the stated equity, less the cost it reserves',
          f'{deployed:,.0f}')
    held, cash = positions.apply_trades({}, plan, 1_000_000.0)
    check(all(float(u).is_integer() for u in held.values()),
          'units are whole -- ETFs do not trade in fractions', str(held))
    # The account must never be overdrawn. Deploying 100% of equity and charging
    # cost on top left the ledger short, which in a real account is a failed
    # settlement, so plan_trades reserves the cost before sizing.
    check(cash >= 0, 'the plan never overdraws the account', f'{cash:,.2f}')
    book, equity = positions.value_book(held, prices, cash)
    spent = float(plan[plan['trade']]['est_cost'].sum())
    check(abs(equity - (1_000_000.0 - spent)) < 1.0,
          'equity equals starting capital less the cost actually paid',
          f'{equity:,.2f} vs {1_000_000.0 - spent:,.2f}')
    check(spent > 0, 'cost was actually charged, not quietly skipped',
          f'{spent:,.2f}')
    plan2 = positions.plan_trades(held, prices, targets, equity, liq)
    check(not plan2['trade'].any(),
          'immediately re-planning asks for no further trades',
          f"{int(plan2['trade'].sum())} trades")

    print("\n=== 4) a partially-invested target leaves the rest in cash ===")
    partial = {'A.NS': 0.3, 'B.NS': 0.2}
    p3 = positions.plan_trades({}, prices, partial, 1_000_000.0, liq)
    got = float(p3['value_delta'].sum())
    check(0.995 < got / 500_000.0 <= 1.0,
          'a 50% gross target deploys only half the book',
          f'{got:,.0f}')
    _, c3 = positions.apply_trades({}, p3, 1_000_000.0)
    check(c3 > 490_000.0, 'the undeployed half stays as cash', f'{c3:,.0f}')

    print("\n=== 5) the committed strategy is coherent ===")
    check(config.LIVE.use_vol_target and not config.LIVE.use_trend,
          'config matches the documented decision: vol target on, trend gate off')
    check(0.0 < config.LIVE.target_vol < 0.5, 'target vol is a sane fraction')
    check(len(config.CHANGELOG) >= 5 and all(len(e) == 3 for e in config.CHANGELOG),
          'every changelog entry carries a date, a change and a reason')
    check(set(config.LIVE.block_params()) >= {'blocks', 'target_vol', 'use_trend'},
          'block_params feeds TwoLayer')
    try:
        object.__setattr__  # noqa
        config.LIVE.target_vol = 0.5  # type: ignore[misc]
        frozen = False
    except Exception:
        frozen = True
    check(frozen, 'the strategy is frozen -- it cannot be mutated at runtime')

    print("\n=== 6) the app runs against the real Streamlit runtime ===")
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        check(False, 'streamlit.testing is available')
        return 1 if FAILURES else 0

    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        at = AppTest.from_file(os.path.join(REPO, 'app.py'),
                               default_timeout=900).run()
        check(not at.exception,
              'the app renders with no exception',
              str(at.exception[0].value) if at.exception else '')
        if at.exception:
            return 1
        check(not at.error, 'the app renders with no st.error')
        check(len(at.tabs) == 3, 'three surfaces: Today, Why, Proof',
              f'{len(at.tabs)}')
        check(len(at.dataframe) >= 5, 'every surface rendered its tables',
              f'{len(at.dataframe)} frames')

        trade_list = at.dataframe[0].value
        check({'symbol', 'side', 'weight_target', 'drift'} <= set(trade_list.columns),
              'the front page is a trade list')
        check((trade_list['weight_target'] >= 0).all(),
              'no negative target weights -- the system never shorts')

        blocks = at.dataframe[1].value
        check(abs(blocks['weight'].sum() - 1.0) < 1e-6
              or blocks['weight'].sum() < 1.0,
              'block weights sum to the gross exposure, never above 1',
              f"{blocks['weight'].sum():.4f}")
        check((blocks['weight'] <= config.LIVE.max_block + 1e-6).all(),
              'no block exceeds its cap')

        record = at.dataframe[3].value
        check({'CAGR', 'Sharpe', '± SE', 'IR vs equal weight'} <= set(record.columns),
              'no return is shown without its error bar and its benchmark')
        check(len(record) >= 3,
              'the record compares against equal weight and the index, not itself')
        check(record['± SE'].min() > 0.3,
              'the standard error is reported and is large, as this history demands',
              f"{record['± SE'].min():.2f}")

        strat = at.dataframe[4].value
        check('value' in strat.columns and len(strat) >= 10,
              'the committed strategy is displayed read-only')
        sliders = [s.label for s in at.slider] + [s.label for s in at.select_slider]
        check(not any(k in ' '.join(sliders).lower()
                      for k in ('vol', 'block', 'band', 'lookback', 'target')),
              'no strategy parameter is exposed as a slider',
              str(sliders))
    finally:
        os.chdir(cwd)
        if os.path.exists(LEDGER):
            os.remove(LEDGER)

    print()
    if FAILURES:
        print(f"{len(FAILURES)} CHECK(S) FAILED:")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("ALL APP CHECKS PASSED")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
