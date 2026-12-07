"""
The system.

Three surfaces, in the order they matter:

  Today  -- the trade list. Not a dashboard. The only output that matters is what
            to do, so that is the front page.
  Why    -- where every weight came from: block risk parity, the gate, the vol
            scaling, the sizing inside each block.
  Proof  -- the walk-forward record against three benchmarks, the random-portfolio
            null, and an honest statement of how little 2.4 years can establish.

Two rules this UI follows that the previous one did not.

No number appears without its benchmark. An absolute return on its own is the
easiest way to fool yourself, so the comparison travels with it.

No strategy knobs. The strategy lives in config.py and is shown read-only, with the
changelog that justifies each value. Sliders invite overfitting, and they mean the
portfolio you see depends on where you last left a widget.

Run: streamlit run app.py
"""

from __future__ import annotations
import os
from typing import Dict

import numpy as np
import pandas as pd
import streamlit as st

import config
import market_data
import positions
from research import datastore
from research.blocks import TwoLayer, BLOCKS
from research.costs import CostModel, build_liquidity, tiered_spread_bps
from research.evaluate import evaluate, run_bootstrap
from research.metrics import TRADING_DAYS, information_ratio, sharpe_standard_error
from research.models import BuyAndHold, EqualWeight
from research.walkforward import BacktestConfig, run_backtest

S = config.LIVE

st.set_page_config(page_title='Portfolio', page_icon='•', layout='wide')

st.markdown("""
<style>
  .stApp { background:#0d0f12; }
  section.main > div { padding-top: 1.2rem; }
  h1,h2,h3 { color:#e8e6e3 !important; letter-spacing:-0.01em; }
  .hdr { font-size:0.72rem; text-transform:uppercase; letter-spacing:0.12em;
         color:#7d8590; margin-bottom:0.15rem; }
  .big { font-size:1.65rem; font-weight:600; color:#e8e6e3; line-height:1.1; }
  .sub { font-size:0.78rem; color:#7d8590; }
  .pos { color:#3fb950; } .neg { color:#f85149; } .mut { color:#7d8590; }
  .card { background:#161b22; border:1px solid #21262d; border-radius:8px;
          padding:0.85rem 1rem; }
  .note { background:#12161c; border-left:3px solid #d29922; padding:0.7rem 0.9rem;
          border-radius:4px; color:#c9d1d9; font-size:0.86rem; }
  div[data-testid="stDataFrame"] { border:1px solid #21262d; border-radius:6px; }
</style>
""", unsafe_allow_html=True)


# ---- data ----------------------------------------------------------------------
@st.cache_resource(show_spinner='Loading price history...')
def load_bars(symbols: tuple, use_store: bool = True):
    syms = list(symbols)
    if use_store and os.path.isdir(datastore.STORE_DIR):
        bars = datastore.load(syms + [datastore.BENCHMARK_SYMBOL])
        if bars:
            return bars
    return market_data.fetch_ohlcv(tuple(syms + [datastore.BENCHMARK_SYMBOL]),
                                   market_data.DEFAULT_FETCH_PERIOD)


def metric(col, label, value, sub=''):
    col.markdown(f"<div class='hdr'>{label}</div><div class='big'>{value}</div>"
                 f"<div class='sub'>{sub}</div>", unsafe_allow_html=True)


def rupees(x: float) -> str:
    if not np.isfinite(x):
        return '—'
    a = abs(x)
    if a >= 1e7:
        return f"{'-' if x < 0 else ''}₹{a/1e7:,.2f} cr"
    if a >= 1e5:
        return f"{'-' if x < 0 else ''}₹{a/1e5:,.2f} L"
    return f"{'-' if x < 0 else ''}₹{a:,.0f}"


# ---- header --------------------------------------------------------------------
symbols = tuple(market_data.load_symbols())
if not symbols:
    st.error('symbols.txt is empty or missing.')
    st.stop()

bars = load_bars(symbols)
universe = {s: b for s, b in bars.items() if s in set(symbols)}
if not universe:
    st.error('No price history could be loaded.')
    st.stop()

close = pd.DataFrame({s: b.sort_index()['close'].astype(float)
                      for s, b in universe.items()}).sort_index()
asof = close.index[-1]
prices = {s: float(v) for s, v in close.loc[asof].items() if np.isfinite(v)}
liq_series = build_liquidity(universe)
liquidity = {s: float(v.dropna().iloc[-1]) if len(v.dropna()) else np.nan
             for s, v in liq_series.items()}
costs = CostModel()

model = TwoLayer(universe, **S.block_params())
targets = model.target_weights(asof)
gross = sum(targets.values())

left, right = st.columns([3, 1])
left.markdown(f"## Portfolio &nbsp;<span class='sub'>{S.name}</span>",
              unsafe_allow_html=True)
right.markdown(f"<div class='hdr'>as of</div><div class='big'>{asof.date()}</div>"
               f"<div class='sub'>{len(prices)} of {len(symbols)} priced</div>",
               unsafe_allow_html=True)

tab_today, tab_why, tab_proof = st.tabs(['Today', 'Why', 'Proof'])


# ================================================================= TODAY ========
with tab_today:
    held = positions.load_holdings()
    cash_held = positions.load_cash()

    if not held:
        st.markdown("<div class='note'>No holdings recorded yet. Enter the capital "
                    "to deploy, or paste your current units below — the trade list "
                    "is the difference between what you hold and the target, so it "
                    "needs to know where you are starting.</div>",
                    unsafe_allow_html=True)
        cash_held = st.number_input('Capital to deploy (₹)', min_value=0.0,
                                    value=2_500_000.0, step=100_000.0,
                                    format='%.0f')

    book, equity = positions.value_book(held, prices, cash_held)
    plan = positions.plan_trades(held, prices, targets, equity, liquidity, costs,
                                 S.band_abs, S.band_rel, S.min_open_weight)

    trades = plan[plan['trade']] if not plan.empty else plan
    buy = float(trades[trades['side'] == 'BUY']['value_delta'].sum()) if len(trades) else 0.0
    sell = float(-trades[trades['side'] == 'SELL']['value_delta'].sum()) if len(trades) else 0.0
    est_cost = float(trades['est_cost'].sum()) if len(trades) else 0.0

    c = st.columns(5)
    metric(c[0], 'equity', rupees(equity), f"{len(held)} positions")
    metric(c[1], 'target exposure', f"{gross:.1%}",
           f"{1 - gross:.1%} in cash" if gross < 0.999 else 'fully invested')
    metric(c[2], 'trades today', f"{len(trades)}",
           f"{len(plan) - len(trades)} left alone" if not plan.empty else '')
    metric(c[3], 'to trade', rupees(buy + sell), f"buy {rupees(buy)} · sell {rupees(sell)}")
    metric(c[4], 'est. cost', rupees(est_cost),
           f"{(est_cost / equity * 10_000):.1f} bps of book" if equity > 0 else '')

    st.markdown('### Trade list')
    if plan.empty:
        st.info('Nothing to show: no target weights and no holdings.')
    else:
        show = plan.copy()
        show['units'] = show['units_delta'].apply(
            lambda u: f"{u:+,.0f}" if abs(u) >= 1 else '—')
        show['value'] = show['value_delta'].apply(
            lambda v: rupees(v) if abs(v) >= 1 else '—')
        show['cost'] = show['est_cost'].apply(lambda v: rupees(v) if v > 0 else '—')
        view = show[['symbol', 'side', 'units', 'value', 'cost', 'price',
                     'weight_now', 'weight_target', 'drift', 'units_held']]
        st.dataframe(
            view, width='stretch', hide_index=True, height=560,
            column_config={
                'symbol': st.column_config.TextColumn('symbol', width='medium'),
                'side': st.column_config.TextColumn('action', width='small'),
                'price': st.column_config.NumberColumn('price', format='%.2f'),
                'weight_now': st.column_config.NumberColumn('now', format='%.2f%%'),
                'weight_target': st.column_config.NumberColumn('target', format='%.2f%%'),
                'drift': st.column_config.NumberColumn('drift', format='%.2f%%'),
                'units_held': st.column_config.NumberColumn('held', format='%.0f'),
            })
        st.caption('`weight_now`, `target` and `drift` are fractions of equity. '
                   'HOLD means the drift did not clear the no-trade band '
                   f'(max of {S.band_abs:.1%} absolute and {S.band_rel:.0%} of target) — '
                   'left alone on purpose, because correcting it costs more than it is worth.')

        act = st.columns([1, 1, 3])
        if act[0].button('Record these trades', type='primary',
                         disabled=plan['trade'].sum() == 0):
            nh, nc = positions.apply_trades(held, plan, cash_held)
            positions.save_holdings(nh, nc)
            st.success(f'Ledger updated: {len(nh)} positions, {rupees(nc)} cash. '
                       'Units are rounded down — ETFs trade whole.')
            st.rerun()
        if act[1].button('Clear ledger'):
            ledger = positions.holdings_path()
            if os.path.exists(ledger):
                os.remove(ledger)
            st.rerun()

    if not book.empty:
        with st.expander(f'Current book — {len(book)} positions'):
            st.dataframe(book, width='stretch', hide_index=True,
                         column_config={
                             'price': st.column_config.NumberColumn(format='%.2f'),
                             'value': st.column_config.NumberColumn(format='%.0f'),
                             'weight': st.column_config.NumberColumn(format='%.2f%%'),
                         })


# =================================================================== WHY ========
with tab_why:
    st.markdown('### How the weights are built')
    st.markdown(
        "Risk parity across blocks, then full breadth inside each one. Nothing here "
        "forecasts which block or which name will win — the allocation is structural. "
        "The research layer found that inside India this structure is worth nothing "
        "(3.8% CAGR, negative Sharpe); all of the measured gain came from allocating "
        "*across* blocks, so that is all this does.")

    rows = []
    for b, members in S.blocks.items():
        cols = [s for s in members if s in targets]
        w = sum(targets[s] for s in cols)
        vols = model._vols(asof, list(members))
        eq = {s: 1.0 / len(vols) for s in vols.index} if len(vols) else {}
        rows.append({
            'block': b, 'members': len(members), 'held': len(cols),
            'weight': w,
            'block vol (eq-wtd)': model._portfolio_vol(asof, eq) if eq else np.nan,
            'breadth (above own MA)': model._breadth(asof, list(members)),
        })
    bt = pd.DataFrame(rows).sort_values('weight', ascending=False)
    st.dataframe(bt, width='stretch', hide_index=True,
                 column_config={
                     'weight': st.column_config.NumberColumn('weight', format='%.2f%%'),
                     'block vol (eq-wtd)': st.column_config.NumberColumn(format='%.2f%%'),
                     'breadth (above own MA)': st.column_config.NumberColumn(format='%.0f%%'),
                 })
    st.caption(
        'Weight is inverse to the block\'s own equal-weighted portfolio volatility — '
        'not to the average volatility of its members, because a two-name block is '
        f'not as diversified as a twenty-name one. Capped at {S.max_block:.0%}. '
        'Breadth is shown for information: the gate that would use it is currently '
        'off (see Proof → the committed strategy).')

    unit_vol = model._portfolio_vol(
        asof, {s: w / gross for s, w in targets.items()}) if gross > 0 else 0.0
    c = st.columns(4)
    metric(c[0], 'fully-invested vol', f"{unit_vol:.1%}", 'trailing estimate')
    metric(c[1], 'target vol', f"{S.target_vol:.1%}", 'from config.py')
    metric(c[2], 'scale applied', f"{gross:.1%}",
           'scaled down only — never levered')
    metric(c[3], 'realised target vol', f"{unit_vol * gross:.1%}",
           'what the book should run at')

    st.markdown('### Every position, and why it is that size')
    pr = []
    for s, w in sorted(targets.items(), key=lambda x: -x[1]):
        v = model._vols(asof, [s])
        pr.append({'symbol': s,
                   'block': next((b for b, m in S.blocks.items() if s in m), '—'),
                   'weight': w,
                   'own vol': float(v.iloc[0]) if len(v) else np.nan,
                   'assumed spread (bps)': tiered_spread_bps(liquidity.get(s, np.nan)),
                   'ADV (₹ cr)': liquidity.get(s, np.nan) / 1e7})
    st.dataframe(pd.DataFrame(pr), width='stretch', hide_index=True,
                 height=520, column_config={
                     'weight': st.column_config.NumberColumn(format='%.2f%%'),
                     'own vol': st.column_config.NumberColumn(format='%.1f%%'),
                     'ADV (₹ cr)': st.column_config.NumberColumn(format='%.2f'),
                 })

    missing = sorted(set(symbols) - set(targets))
    if missing:
        st.markdown(f"<div class='note'><b>Not held:</b> {', '.join(missing)}. "
                    "Too little trailing history to size — these are young listings, "
                    "not a judgement about them.</div>", unsafe_allow_html=True)


# ================================================================= PROOF ========
with tab_proof:
    st.markdown('### The record, net of cost')

    start = st.session_state.get('proof_start', '2024-07-01')
    cfg = BacktestConfig(capital=2_500_000.0, rebalance=S.rebalance,
                         band_abs=S.band_abs, band_rel=S.band_rel,
                         min_open_weight=S.min_open_weight,
                         rf_annual=S.rf_annual, start=start)

    @st.cache_data(show_spinner='Running the walk-forward backtest...')
    def _record(start: str, _n: int):
        liqs = build_liquidity(bars)
        out = {}
        for label, m in (
                (S.name, TwoLayer(universe, **S.block_params())),
                ('EqualWeight (all 30)', EqualWeight(list(symbols))),
                ('NIFTY 50', BuyAndHold(datastore.BENCHMARK_SYMBOL))):
            r = run_backtest(m, bars, liqs, cfg, costs)
            out[label] = (r.returns, r.equity, r.summary, r.turnover,
                          r.cost_drag_annual)
        return out

    rec = _record(start, len(bars))
    base = rec['EqualWeight (all 30)'][0]
    rows = []
    for label, (rets, eq, summ, turn, drag) in rec.items():
        ir = information_ratio(rets, base)
        rows.append({'model': label, 'CAGR': summ.cagr, 'vol': summ.ann_vol,
                     'Sharpe': summ.sharpe, '± SE': summ.sharpe_se,
                     'max DD': summ.max_drawdown,
                     'turnover': float(turn.mean()) if len(turn) else 0.0,
                     'cost/yr': drag,
                     'IR vs equal weight': ir['info_ratio'],
                     't': ir['info_ratio_t']})
    rt = pd.DataFrame(rows)
    st.dataframe(rt, width='stretch', hide_index=True, column_config={
        'CAGR': st.column_config.NumberColumn(format='%.2f%%'),
        'vol': st.column_config.NumberColumn(format='%.2f%%'),
        'Sharpe': st.column_config.NumberColumn(format='%.2f'),
        '± SE': st.column_config.NumberColumn(format='%.2f'),
        'max DD': st.column_config.NumberColumn(format='%.2f%%'),
        'turnover': st.column_config.NumberColumn(format='%.2f%%'),
        'cost/yr': st.column_config.NumberColumn(format='%.2f%%'),
        'IR vs equal weight': st.column_config.NumberColumn(format='%.2f'),
        't': st.column_config.NumberColumn(format='%.1f'),
    })

    curves = pd.DataFrame({k: v[1] / v[1].iloc[0] for k, v in rec.items()})
    st.line_chart(curves, height=300)

    n_days = len(rec[S.name][0])
    se = sharpe_standard_error(1.0, n_days)
    st.markdown(
        f"<div class='note'><b>How much this establishes: less than it looks.</b><br>"
        f"{n_days / TRADING_DAYS:.2f} years of history. At a true Sharpe of 1.0 the "
        f"standard error over this window is {se:.2f}, so a 95% interval spans "
        f"roughly {1 - 1.96 * se:+.2f} to {1 + 1.96 * se:+.2f}. "
        "The universe is the binding constraint, not the model: only 8 of these 30 "
        "ETFs existed in early 2023 and 15 in early 2024, so no longer test is "
        "available at any price.<br><br>"
        "And the margin here is mostly one fact about this particular window — gold "
        "and US equity returned about 30% a year while Indian equity returned 3%. "
        "Risk parity was <i>positioned</i> for that structurally, not predictively. "
        "A window where India leads would invert the ranking. Treat the structure as "
        "the claim; do not treat the CAGR as an expectation.</div>",
        unsafe_allow_html=True)

    st.markdown('### Against portfolios picked at random')
    st.caption(
        'The benchmark that settles it. Random portfolios of the same size, sized '
        'and traded identically, paying the same costs. Below roughly the 95th '
        'percentile, a result is consistent with having picked names out of a hat.')
    n_boot = st.select_slider('draws', options=[100, 250, 500, 1000, 2000], value=250)
    if st.button('Run the null'):
        with st.spinner(f'{n_boot} random portfolios...'):
            bar = st.progress(0.0)
            dist = run_bootstrap(list(symbols), 15, bars, build_liquidity(bars),
                                 cfg, costs, n=n_boot,
                                 progress=lambda f, t: bar.progress(min(f, 1.0), text=t))
            bar.empty()
        mine = rec[S.name][2].sharpe
        pct = float((dist['sharpe'] < mine).mean()) * 100
        c = st.columns(4)
        metric(c[0], 'this strategy', f"{mine:.2f}", 'Sharpe')
        metric(c[1], 'random median', f"{dist.sharpe.median():.2f}", 'Sharpe')
        metric(c[2], 'random p95', f"{dist.sharpe.quantile(0.95):.2f}", 'Sharpe')
        metric(c[3], 'percentile', f"{pct:.1f}",
               'beats the null' if pct >= 95 else 'not significant')
        st.bar_chart(pd.cut(dist['sharpe'], bins=30).value_counts().sort_index()
                     .rename('count').reset_index(drop=True), height=180)

    st.markdown('### The committed strategy')
    st.caption('Read-only on purpose. Changed by a commit with a reason, not by a '
               'slider — so the book you see does not depend on where someone last '
               'left a widget.')
    d = S.as_dict()
    st.dataframe(pd.DataFrame(
        [{'parameter': k, 'value': str(v)} for k, v in d.items() if k != 'blocks']),
        width='stretch', hide_index=True)
    for date, what, why in config.CHANGELOG:
        with st.expander(f'{date} — {what}'):
            st.write(why)
