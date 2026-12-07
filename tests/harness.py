"""Headless harness: stub streamlit, generate synthetic snapshots, exercise pragati engine."""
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
          "json","container","write","caption"):
    setattr(st, n, _noop)
sys.modules["streamlit"] = st

# ---- synthetic snapshot data ---------------------------------------
COLS = ['date','symbol','price','rsi latest','rsi weekly','% change','osc latest','osc weekly',
        '9ema osc latest','9ema osc weekly','21ema osc latest','21ema osc weekly',
        'zscore latest','zscore weekly','ma20 latest','ma90 latest','ma200 latest',
        'ma20 weekly','ma90 weekly','ma200 weekly','dev20 latest','dev20 weekly']

def make_snapshot(rng, n, date_str, drift):
    price = rng.uniform(50, 800, n)
    d = {
        'date': date_str, 'symbol': [f"SYM{i:02d}" for i in range(n)], 'price': price,
        'rsi latest': np.clip(rng.normal(50 + drift*20, 15, n), 2, 98),
        'rsi weekly': np.clip(rng.normal(50 + drift*18, 13, n), 2, 98),
        '% change': rng.normal(drift, 1.5, n),
        'osc latest': np.clip(rng.normal(drift*40, 45, n), -100, 100),
        'osc weekly': np.clip(rng.normal(drift*35, 40, n), -100, 100),
        'zscore latest': rng.normal(drift, 1.2, n),
        'zscore weekly': rng.normal(drift, 1.0, n),
        'dev20 latest': price * rng.uniform(0.005, 0.05, n),
        'dev20 weekly': price * rng.uniform(0.008, 0.06, n),
    }
    d['9ema osc latest']  = np.clip(d['osc latest'] + rng.normal(0, 8, n), -100, 100)
    d['9ema osc weekly']  = np.clip(d['osc weekly'] + rng.normal(0, 8, n), -100, 100)
    d['21ema osc latest'] = np.clip(d['osc latest'] + rng.normal(0, 14, n), -100, 100)
    d['21ema osc weekly'] = np.clip(d['osc weekly'] + rng.normal(0, 14, n), -100, 100)
    for ma, sc in (('ma20', 0.02), ('ma90', 0.06), ('ma200', 0.12)):
        d[f'{ma} latest'] = price * (1 - drift*sc) * rng.uniform(0.97, 1.03, n)
        d[f'{ma} weekly'] = price * (1 - drift*sc) * rng.uniform(0.95, 1.05, n)
    return pd.DataFrame(d)[COLS]

def build(n_days=30, n_sym=30, seed=7):
    """Continuous geometric random-walk prices so period returns are realistic."""
    rng = np.random.default_rng(seed)
    hist = os.path.join(WORK, "data", "historical")
    os.makedirs(hist, exist_ok=True)
    for f in os.listdir(hist): os.remove(os.path.join(hist, f))
    dates = pd.bdate_range("2024-01-01", periods=n_days + 220)
    n_all = len(dates)
    # price paths: 1% daily vol, mild idiosyncratic drift
    shocks = rng.normal(0.0004, 0.01, (n_all, n_sym))
    paths = rng.uniform(50, 800, n_sym) * np.exp(np.cumsum(shocks, axis=0))
    px = pd.DataFrame(paths, index=dates, columns=[f"SYM{i:02d}" for i in range(n_sym)])

    def rsi(s, p=14):
        d = s.diff(); g = d.clip(lower=0); l = -d.clip(upper=0)
        ag = g.ewm(com=p-1, min_periods=p).mean(); al = l.ewm(com=p-1, min_periods=p).mean()
        return (100 - 100/(1 + ag/al.replace(0, np.nan))).fillna(50)

    rsi_d = px.apply(rsi)
    rsi_w = px.resample('W-FRI').last().apply(rsi).reindex(dates, method='ffill')
    ma = {p: px.rolling(p).mean() for p in (20, 90, 200)}
    dev20 = px.rolling(20).std()
    # oscillator: 20-day stochastic-style position, scaled to -100..100
    lo, hi = px.rolling(20).min(), px.rolling(20).max()
    osc_d = (200 * (px - lo) / (hi - lo).replace(0, np.nan) - 100).fillna(0)
    osc_w = osc_d.ewm(span=5).mean()
    z_d = ((px - ma[20]) / dev20.replace(0, np.nan)).fillna(0)
    z_w = z_d.ewm(span=5).mean()

    out_dates = dates[-n_days:]
    for dt in out_dates:
        ds = dt.strftime('%Y-%m-%d')
        d = {
            'date': ds, 'symbol': px.columns.tolist(), 'price': px.loc[dt].values,
            'rsi latest': rsi_d.loc[dt].values, 'rsi weekly': rsi_w.loc[dt].values,
            '% change': px.pct_change().loc[dt].values * 100,
            'osc latest': osc_d.loc[dt].values, 'osc weekly': osc_w.loc[dt].values,
            '9ema osc latest': osc_d.ewm(span=9).mean().loc[dt].values,
            '9ema osc weekly': osc_w.ewm(span=9).mean().loc[dt].values,
            '21ema osc latest': osc_d.ewm(span=21).mean().loc[dt].values,
            '21ema osc weekly': osc_w.ewm(span=21).mean().loc[dt].values,
            'zscore latest': z_d.loc[dt].values, 'zscore weekly': z_w.loc[dt].values,
            'dev20 latest': dev20.loc[dt].values, 'dev20 weekly': dev20.loc[dt].values * 1.3,
        }
        for p in (20, 90, 200):
            d[f'ma{p} latest'] = ma[p].loc[dt].values
            d[f'ma{p} weekly'] = ma[p].loc[dt].values * 1.005
        pd.DataFrame(d)[COLS].to_csv(os.path.join(hist, f"{ds}.csv"),
                                     index=False, float_format='%.4f')
    return hist

def load_pragati():
    spec = importlib.util.spec_from_file_location("pragati", os.path.join(REPO, "pragati.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["pragati"] = m
    spec.loader.exec_module(m)
    return m
