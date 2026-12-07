# Verification suite

No network and no Streamlit server: `harness.py` stubs the `streamlit` module and
generates synthetic indicator snapshots from continuous geometric random-walk prices,
so period returns and indicator values are realistic.

```bash
pip install -r ../requirements.txt
cd tests
python3 test_behaviour.py     # position limits, scoring, regime bands, degenerate inputs
python3 test_integration.py   # all three apps' engine functions, end to end
```

Each script prints PASS/FAIL per check and a summary line. They assert the invariants
the audit established: every holding sits inside 1%–10% and the book sums to 100%;
strategy blend weights track training Sharpe; a neutral regime score classifies as CHOP;
empty and single-row universes do not raise; and the backtest engines actually trade.
