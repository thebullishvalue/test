# Verification suite

No network and no Streamlit server: `harness.py` stubs the `streamlit` module and
patches `market_data.fetch_ohlcv` with a synthetic OHLCV feed built from geometric
random-walk prices, so indicator values and period returns are realistic while the
tests stay offline and repeatable. One symbol is given zero volume throughout, which
is the case that used to drop symbols silently.

```bash
pip install -r ../requirements.txt
cd tests
python3 test_behaviour.py     # position limits, scoring, regime bands, degenerate inputs
python3 test_integration.py   # all three apps' engine functions, end to end
```

Each script prints PASS/FAIL per check and a summary line. They assert the invariants
the audit established: every holding sits inside 1%–10% and the book sums to 100%;
strategy blend weights track training Sharpe; a neutral regime score classifies as CHOP;
empty and single-row universes do not raise; blend weighting is invariant to the
absolute level of Sharpe; and the backtest engines actually trade.
