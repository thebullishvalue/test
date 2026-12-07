"""
Headless harness: stub Streamlit, synthesise OHLCV, exercise the engine offline.

The system now fetches live from Yahoo Finance, so these tests patch
`market_data.fetch_ohlcv` with a deterministic synthetic feed. That keeps them
offline, repeatable, and free of any dependency on what the market did today.
"""

import sys, os, types, tempfile, importlib.util
import numpy as np, pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(tempfile.gettempdir(), "pragati-test-work")

# ---- stub streamlit -------------------------------------------------
st = types.ModuleType("streamlit")
def _identity(f=None, **kw):
    if f is None: return lambda g: g
    return f
class _Prog:
    def progress(self, *a, **k): pass
    def empty(self, *a, **k): pass
class _SS(dict):
    def __getattr__(self, k): return self.get(k)
    def __setattr__(self, k, v): self[k] = v
def _noop(*a, **k): return None
st.cache_data = _identity
st.cache_resource = _identity
st.session_state = _SS()
st.progress = lambda *a, **k: _Prog()
for n in ("set_page_config","markdown","error","warning","info","success","title","header",
          "subheader","dataframe","plotly_chart","download_button","metric","stop","columns",
          "selectbox","number_input","slider","button","sidebar","tabs","expander","empty",
          "file_uploader","radio","checkbox","date_input","text_area","text_input","spinner",
          "json","container","write","caption","rerun"):
    setattr(st, n, _noop)
sys.modules["streamlit"] = st


def make_frames(n_sym: int = 15, n_days: int = 420, seed: int = 7):
    """
    Synthetic OHLCV per symbol: geometric random walk, so period returns and indicator
    values land in realistic ranges.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    symbols = [f"SYM{i:02d}" for i in range(n_sym)]
    frames = {}
    for i, sym in enumerate(symbols):
        shocks = rng.normal(0.0004, 0.012, n_days)
        close = float(rng.uniform(50, 800)) * np.exp(np.cumsum(shocks))
        openp = close * (1 + rng.normal(0, 0.003, n_days))
        high = np.maximum(openp, close) * (1 + np.abs(rng.normal(0, 0.004, n_days)))
        low = np.minimum(openp, close) * (1 - np.abs(rng.normal(0, 0.004, n_days)))
        vol = rng.integers(50_000, 2_000_000, n_days).astype(float)
        if i == 0:
            vol[:] = 0.0  # a zero-volume symbol: the old pd.NA bug dropped these
        frames[sym] = pd.DataFrame(
            {'open': openp, 'high': high, 'low': low, 'close': close, 'volume': vol},
            index=dates)
    return frames


def install_fake_market_data(frames):
    """Point market_data.fetch_ohlcv at `frames` and write a matching symbols.txt."""
    sys.path.insert(0, REPO)
    import market_data
    market_data.fetch_ohlcv = lambda symbols=None, period=None: {
        s: f.copy() for s, f in frames.items()
        if not symbols or s in set(symbols)}
    os.makedirs(WORK, exist_ok=True)
    with open(os.path.join(WORK, "symbols.txt"), "w") as fh:
        fh.write("\n".join(frames) + "\n")
    return market_data


def build(n_days: int = 40, n_sym: int = 15, seed: int = 7):
    """Install the fake feed and return the work directory."""
    install_fake_market_data(make_frames(n_sym=n_sym, seed=seed))
    os.makedirs(WORK, exist_ok=True)
    return WORK


def load_app():
    spec = importlib.util.spec_from_file_location("engine", os.path.join(REPO, "engine.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["engine"] = m
    spec.loader.exec_module(m)
    return m
