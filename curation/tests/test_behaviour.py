import os, logging, harness, numpy as np, pandas as pd
harness.build(); os.chdir(harness.WORK)
P = harness.load_app(); logging.disable(logging.CRITICAL)
data = P.load_historical_data(history_days=34)
df = data[-1][1]
fails = []
def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond: fails.append(msg)

print("=== 1) per-strategy allocation honours 1%/10% ===")
print(f"  {'strategy':<17}{'n':>4}{'sum%':>8}{'max%':>8}{'min%':>8}{'deployed%':>11}")
allok = True
for name, s in P.build_strategies().items():
    p = s.generate_portfolio(df.copy(), 2_500_000)
    wp = p['weightage_pct']
    ok = wp.max() <= 10.0001 and wp.min() >= 0.9999 and abs(wp.sum()-100) < 1e-6
    allok &= ok
    print(f"  {name:<17}{len(p):>4}{wp.sum():>8.2f}{wp.max():>8.2f}{wp.min():>8.2f}"
          f"{p['value'].sum()/2_500_000*100:>11.2f}  {'ok' if ok else 'BREACH'}")
check(allok, "all strategies inside [1%, 10%] and summing to 100%")

print("\n=== 2) CL1 no longer collapses to equal weight ===")
cl1 = P.CL1Strategy().generate_portfolio(df.copy(), 2_500_000)
u = cl1['weightage_pct'].round(6).nunique()
print(f"  distinct weights: {u} of {len(cl1)}  (1 == degenerate equal weight)")
check(u > 1, "CL1 weights vary with its composite score")

print("\n=== 3) strategy weights respond to Sharpe ===")
strats = P.build_strategies(['PR_v1','CL_v1','CL2','VolatilitySurfer','MOM_v1'])
perf = P.evaluate_historical_performance(strats, data[:20])
_, sw, _ = P.curate_final_portfolio(strats, perf, data[20][1], 2_500_000, 30, 1.0, 10.0)
print("  weights:", {k: round(v,4) for k,v in sw.items()})
print("  sharpes:", {k: round(v['metrics']['sharpe'],3) for k,v in perf['strategy'].items() if k!='System_Curated'})
check(len({round(v,9) for v in sw.values()}) > 1, "weights differentiate between strategies")
check('System_Curated' not in sw, "System_Curated excluded from the strategy blend")

print("\n=== 3b) blend weighting is scale-invariant ===")
# An absolute clip on Sharpe flattened the blend whenever the whole cohort sat outside
# the band, which short training windows produce routinely. Weights must depend on the
# shape of the cohort, not its absolute level.
base = [0.8, 1.2, 0.5, 1.5, 1.0]
ref = [round(float(v), 6) for v in
       P.calculate_strategy_weights({'strategy': {f's{i}': {'sharpe': v} for i, v in enumerate(base)}}).values()]
ok = True
for shift in (0.0, 5.0, 10.0, 40.0):
    got = [round(float(v), 6) for v in P.calculate_strategy_weights(
        {'strategy': {f's{i}': {'sharpe': v + shift} for i, v in enumerate(base)}}).values()]
    same = all(abs(a - b) < 1e-9 for a, b in zip(ref, got))
    ok &= same
    print(f"  sharpes +{shift:>4.0f} -> {got}  {'same' if same else 'DIFFERS'}")
check(ok, "a constant shift in Sharpe leaves the blend unchanged")
spread = P.calculate_strategy_weights({'strategy': {f's{i}': {'sharpe': v}
         for i, v in enumerate([5, 8, 3, 12, 6])}})
mx = max(float(v) for v in spread.values())
effn = 1 / sum(float(v) ** 2 for v in spread.values())
print(f"  wide spread [5,8,3,12,6] -> max={mx:.3f} effN={effn:.2f}")
check(mx < 0.80 and effn > 2.0, "a wide Sharpe spread does not collapse onto one strategy")

print("\n=== 4) curated portfolio honours min/max at every size ===")
ok = True
for npos in (5, 10, 20, 30):
    port, _, _ = P.curate_final_portfolio(strats, perf, data[20][1], 2_500_000, npos, 1.0, 10.0)
    wp = port['weightage_pct']
    eff_max = max(10.0, 100.0/len(port))   # cap relaxes to equal weight when n < 10
    good = wp.max() <= eff_max + 1e-6 and wp.min() >= min(1.0, 100.0/len(port)) - 1e-6
    ok &= good
    print(f"  n={len(port):>3} sum={wp.sum():7.2f} max={wp.max():6.2f}% min={wp.min():5.2f}% "
          f"{'ok' if good else 'BREACH'}")
check(ok, "curated portfolio respects position limits")

print("\n=== 5) regime bands centred on zero ===")
det = P.MarketRegimeDetectorV2()
fake = {'volatility':{'regime':'NORMAL'},'breadth':{'quality':'MIXED'}}
got = {s: det._classify_regime(s, fake)[0] for s in (-1.5,-0.7,-0.3,0.0,0.3,0.7,1.2,2.0)}
for s,r in got.items(): print(f"   {s:>6.2f} -> {r}")
check(got[0.0]=='CHOP', "neutral score 0.0 classifies as CHOP")
check(got[-1.5]=='CRISIS' and got[2.0]=='STRONG_BULL', "extremes map to CRISIS / STRONG_BULL")

print("\n=== 6) degenerate inputs no longer raise ===")
empty = pd.DataFrame(columns=df.columns); one = df.head(1).copy()
ok = True
for name, s in P.build_strategies().items():
    for label, frame in (('empty',empty),('1row',one)):
        try:
            r = s.generate_portfolio(frame.copy(), 100000)
            assert isinstance(r, pd.DataFrame)
        except Exception as e:
            ok = False; print(f"   {name} {label}: {type(e).__name__}: {str(e)[:50]}")
check(ok, "every strategy survives empty and single-row universes")
try:
    P.curate_final_portfolio({'PR_v1':P.PRStrategy()}, {}, df, 100000, 30, 1.0, 10.0)
    check(True, "curate_final_portfolio tolerates an empty performance dict")
except Exception as e:
    check(False, f"curate_final_portfolio raised {type(e).__name__}")

print("\n=== 7) shared config is consistent across the three apps ===")
mix, expl, conf, det2 = P.get_market_mix_suggestion_v3(data)
print(f"  suggested mix = {mix!r}")
ok = True
for style in P.PORTFOLIO_STYLES:
    try:
        r = P.resolve_mix(style, mix)                      # emoji label (as returned)
        b = P.resolve_mix(style, mix.split(' ',1)[1])      # bare label
        assert set(r) == set(b)
    except Exception as e:
        ok = False; print(f"   {style}: {type(e).__name__}: {e}")
check(ok, "resolve_mix accepts both emoji and bare mix labels for every style")

print("\n" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILURE(S): {fails}"))
