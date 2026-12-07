import os, sys, logging, importlib.util, harness, numpy as np, pandas as pd
harness.build(n_days=14, n_sym=12); os.chdir(harness.WORK)
# the tools load "app.py" from the cwd
for f in ("app.py","backtest.py","lookback.py","backdata.py"):
    tgt = os.path.join(harness.WORK, f)
    if os.path.islink(tgt) or os.path.exists(tgt): os.remove(tgt)
    os.symlink(os.path.join(harness.REPO, f), tgt)

def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(harness.WORK, name + ".py"))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m

P = load("app"); logging.disable(logging.CRITICAL)
data = P.load_historical_data()
hmap = {d.strftime('%Y-%m-%d'): df for d, df in data}
dates = sorted(hmap)
fails = []
def check(c, m):
    print(("  PASS  " if c else "  FAIL  ") + m)
    if not c: fails.append(m)

print("=== imports ===")
LB = load("lookback"); check(True, "lookback.py imports")
BT = load("backtest"); check(True, "backtest.py imports")
BD_spec = importlib.util.spec_from_file_location("backdata", os.path.join(harness.WORK,"backdata.py"))

print("\n=== shared config identity ===")
# lookback.py binds its handle inside main(); check its loader instead.
_lb_core = LB.load_app_as_module()
check(_lb_core is not None and hasattr(_lb_core, 'PORTFOLIO_STYLES') and hasattr(_lb_core, 'resolve_mix'),
      "lookback.py's loader returns the app module with the shared config")
check(_lb_core.PORTFOLIO_STYLES == P.PORTFOLIO_STYLES,
      "lookback.py uses app.py's PORTFOLIO_STYLES verbatim")
check(BT.PORTFOLIO_STYLES == P.PORTFOLIO_STYLES and list(BT.PORTFOLIO_STYLES) == list(P.PORTFOLIO_STYLES),
      "backtest.py uses app.py's PORTFOLIO_STYLES verbatim")

print("\n=== lookback.py sensitivity, A/D Ratio mode (dynamic mixes) ===")
picked = []
real_resolve = P.resolve_mix
def spy_resolve(style, mix):
    r = real_resolve(style, mix); picked.append(tuple(sorted(r))); return r
P.resolve_mix = spy_resolve
res = LB.run_lookback_sensitivity_analysis(
    core=P, full_historical_data=data, lookback_range=range(8, 13, 4),
    analysis_dates=dates[-2:], performance_metric='sharpe',
    historical_data_map=hmap, latest_prices_df=data[-1][1],
    analysis_mode="A/D Ratio Threshold", selected_style="🌍 All Weather",
    static_strategies_to_test=P.resolve_mix("🌍 All Weather", "Chop/Consolidate Mix"))
P.resolve_mix = real_resolve
print(res.to_string(index=False))
check(not res.empty, "sensitivity analysis returns results")
check(len(picked) > 0, f"dynamic mix resolution actually ran ({len(picked)} resolutions)")
print(f"  distinct mixes selected across dates: {len(set(picked))} -> {set(picked)}")

print("\n=== lookback.py sensitivity, Target Analysis Date mode ===")
res2 = LB.run_lookback_sensitivity_analysis(
    core=P, full_historical_data=data, lookback_range=range(8, 13, 4),
    analysis_dates=[dates[-1]], performance_metric='portfolio_return',
    historical_data_map=hmap, latest_prices_df=data[-1][1],
    analysis_mode="Target Analysis Date", selected_style="💰 SIP Investment",
    static_strategies_to_test=P.resolve_mix("💰 SIP Investment", "🐂 Bull Market Mix"))
print(res2.to_string(index=False))
check(not res2.empty, "target-date sensitivity returns results")

print("\n=== backtest.py sensitivity engine ===")
res3 = BT.run_lookback_sensitivity_analysis(
    full_historical_data=data, lookback_range=range(8, 13, 4), analysis_dates=dates[-2:],
    performance_metric='sharpe', historical_data_map=hmap, latest_prices_df=data[-1][1],
    selected_style="⚡ Swing Trading", analysis_mode="A/D Ratio Threshold")
print(res3.to_string(index=False))
check(not res3.empty, "backtest sensitivity engine returns results")

print("\n=== backtest.py simulation engines ===")
class Ph:
    def markdown(self, *a, **k): pass
    def empty(self, *a, **k): pass
trig = pd.DataFrame({'AD_RATIO': np.linspace(0.4, 1.9, len(data))},
                    index=pd.DatetimeIndex([d for d, _ in data]))
sd, ed = data[0][0].date(), data[-1][0].date()
for style in ("SIP (Systematic Investment)", "Lumpsum"):
    r = BT.run_pragati_system_backtest(
        start_date=sd, end_date=ed, buy_trigger_col='AD_RATIO', buy_trigger_threshold=0.9,
        sell_trigger_enabled=True, sell_trigger_col='AD_RATIO', sell_trigger_threshold=1.6,
        capital_amount=100000 if style.startswith("SIP") else 5_000_000,
        deployment_style=style, lookback_period=8, selected_style="🌍 All Weather",
        _status_placeholder=Ph(), _external_trigger_df=trig)
    m = r['metrics']
    print(f"  {style:<28} ret={m.get('Total Return %',0):+.4%} "
          f"sharpe={m.get('Sharpe Ratio',0):+.2f} mdd={m.get('Max Drawdown %',0):.2%} "
          f"events={m.get('Buy Events', m.get('Trade Events',0))}")
    ev = m.get("Buy Events", m.get("Trade Events", 0))
    check(r is not None and not r["daily_data"].empty and ev > 0,
          f"system backtest actually trades ({style}, {ev} events)")

ind = BT.run_individual_strategies_backtest(
    start_date=sd, end_date=ed, buy_trigger_col='AD_RATIO', buy_trigger_threshold=0.9,
    sell_trigger_enabled=False, sell_trigger_col=None, sell_trigger_threshold=0,
    capital_amount=100000, deployment_style="SIP (Systematic Investment)",
    _status_placeholder=Ph(), _external_trigger_df=trig)
print(f"  individual strategies evaluated: {sorted(ind)}")
check(set(ind) == set(P.STRATEGY_REGISTRY), "individual backtest covers exactly the registry names")

print("\n" + ("ALL INTEGRATION CHECKS PASSED" if not fails else f"{len(fails)} FAILURE(S): {fails}"))
