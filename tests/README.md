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

## test_research.py / test_app.py

`test_research.py` (49 checks) validates the measuring instrument itself, on the
principle that a wrong instrument is worse than none because it produces confident
numbers: a single-name buy-and-hold must reproduce that name's own return exactly,
truncating the future must not change any weight, cost and turnover must reconcile
against the trade log, an all-cash book must compound at exactly the short rate with
Sharpe 0.00, and normalisation must stay the model's decision rather than the
engine's.

`test_app.py` runs `app.py` through Streamlit's real `AppTest` rather than a stub, so
it catches widget misuse and column-config mismatches a stub cannot. It also asserts
the things the design depends on: that the no-trade rule is *imported* from
`positions.py` rather than reimplemented, that no return is displayed without its
error bar and its benchmark, that no strategy parameter is exposed as a slider, and
that a plan can never overdraw the account. The ledger is redirected through
`PORTFOLIO_FILE`, so a test run cannot write over a real book.
