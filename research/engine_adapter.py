"""
Adapter that puts the live curation engine behind the `TargetModel` interface.

Two problems to solve.

Headless import. `engine.py` is a Streamlit script and touches `st.*` at import time,
so it is loaded here against a stub. That is a research convenience, not a
production path; nothing in the app imports this module.

Cost. The engine's own evaluator is O(n^2): it re-runs every strategy over an
expanding window at every step, which measured ~150s for 40 dates and is hopeless
over years. The fix uses a property of the engine rather than changing it:
`strategy.generate_portfolio(df, capital)` depends only on the snapshot `df`, and
the forward return of that portfolio depends only on the next snapshot. So each
(strategy, date) pair has exactly one answer, and it can be computed once up front
and sliced for any training window. That turns the evaluation from quadratic into
linear and preserves the engine's logic exactly -- the portfolios handed to
`curate_final_portfolio` are the ones the engine would have produced.

The rolling training window is a deliberate change from the engine's expanding one.
An expanding window weights 2024 as heavily as last month forever; a fixed window
is both more defensible and keeps the cost linear.
"""

from __future__ import annotations
import importlib.util
import os
import sys
import types
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _install_streamlit_stub() -> None:
    if isinstance(sys.modules.get('streamlit'), types.ModuleType) and \
            getattr(sys.modules['streamlit'], '_research_stub', False):
        return
    st = types.ModuleType('streamlit')
    st._research_stub = True

    def _identity(f=None, **kw):
        return f if f is not None else (lambda g: g)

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
    for n in ("set_page_config", "markdown", "error", "warning", "info", "success",
              "title", "header", "subheader", "dataframe", "plotly_chart",
              "download_button", "metric", "stop", "columns", "selectbox",
              "number_input", "slider", "button", "sidebar", "tabs", "expander",
              "empty", "file_uploader", "radio", "checkbox", "date_input",
              "text_area", "text_input", "spinner", "json", "container", "write",
              "caption", "rerun"):
        setattr(st, n, _noop)
    sys.modules['streamlit'] = st


def load_engine():
    """Import engine.py headlessly and return the module."""
    _install_streamlit_stub()
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    spec = importlib.util.spec_from_file_location('engine', os.path.join(REPO, 'engine.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules['engine'] = mod
    spec.loader.exec_module(mod)
    return mod


class EngineModel:
    """
    The live curation engine as a target-weight model.

    Point-in-time contract: at date `asof` it reads snapshots dated <= asof only,
    scores strategies on the `train_days` snapshots before it, and curates from the
    snapshot at asof. No forward information enters.
    """

    def __init__(self, engine, snapshots: List[Tuple[pd.Timestamp, pd.DataFrame]],
                 train_days: int = 250, num_positions: int = 15,
                 min_pos_pct: float = 1.0, max_pos_pct: float = 10.0,
                 capital: float = 2_500_000.0, name: str = 'Engine'):
        self.engine = engine
        self.snapshots = [(pd.Timestamp(d), df) for d, df in snapshots]
        self.dates = pd.DatetimeIndex([d for d, _ in self.snapshots])
        self.train_days = int(train_days)
        self.num_positions = int(num_positions)
        self.min_pos_pct = float(min_pos_pct)
        self.max_pos_pct = float(max_pos_pct)
        self.capital = float(capital)
        self.name = name
        self.strategies = engine.build_strategies()
        self._cache_built = False
        self._fwd: Dict[str, List[Optional[float]]] = {}
        self._tier_fwd: Dict[str, List[Dict[str, float]]] = {}

    # ---- one-time precompute -------------------------------------------------
    def build_cache(self, progress=None) -> None:
        """Forward return of each strategy's portfolio, and of each tier, per date."""
        if self._cache_built:
            return
        eng, n = self.engine, len(self.snapshots)
        self._fwd = {k: [None] * n for k in self.strategies}
        self._tier_fwd = {k: [dict() for _ in range(n)] for k in self.strategies}
        for i in range(n - 1):
            _, df = self.snapshots[i]
            _, nxt = self.snapshots[i + 1]
            for name, strat in self.strategies.items():
                try:
                    port = strat.generate_portfolio(df, self.capital)
                    if port is None or port.empty:
                        continue
                    self._fwd[name][i] = eng.compute_portfolio_return(port, nxt)
                    tiers = {}
                    for tier_name, lo, hi in eng.tier_slices(len(port)):
                        sub = port.iloc[lo:hi]
                        if not sub.empty:
                            tiers[tier_name] = eng.compute_portfolio_return(sub, nxt)
                    self._tier_fwd[name][i] = tiers
                except Exception:
                    continue
            if progress and (i % 25 == 0 or i == n - 2):
                progress((i + 1) / max(n - 1, 1), f"caching {i + 1}/{n - 1}")
        self._cache_built = True

    # ---- window performance from the cache ----------------------------------
    def _window_performance(self, end_i: int) -> dict:
        eng = self.engine
        lo = max(0, end_i - self.train_days)
        strat_perf, sub_perf = {}, {}
        for name in self.strategies:
            rets = [{'return': r, 'date': self.dates[j + 1]}
                    for j, r in enumerate(self._fwd[name][lo:end_i], start=lo)
                    if r is not None]
            metrics = eng.calculate_advanced_metrics(rets)[0]
            strat_perf[name] = {'metrics': metrics, 'sharpe': metrics['sharpe']}
            tiers: Dict[str, List[dict]] = {}
            for j in range(lo, end_i):
                for tier_name, val in (self._tier_fwd[name][j] or {}).items():
                    tiers.setdefault(tier_name, []).append(
                        {'return': val, 'date': self.dates[j + 1]})
            sub_perf[name] = {t: eng.calculate_advanced_metrics(v)[0]['sharpe']
                              for t, v in tiers.items() if v}
        return {'strategy': strat_perf, 'subset': sub_perf}

    # ---- TargetModel ---------------------------------------------------------
    def target_weights(self, asof) -> Dict[str, float]:
        self.build_cache()
        asof = pd.Timestamp(asof)
        pos = self.dates.searchsorted(asof, side='right') - 1
        if pos < 2:
            return {}
        _, df = self.snapshots[pos]
        try:
            perf = self._window_performance(pos)
            port, _, _ = self.engine.curate_final_portfolio(
                self.strategies, perf, df, self.capital, self.num_positions,
                self.min_pos_pct, self.max_pos_pct)
        except Exception:
            return {}
        if port is None or port.empty or 'weightage_pct' not in port.columns:
            return {}
        w = port.set_index('symbol')['weightage_pct'].astype(float) / 100.0
        return {s: float(v) for s, v in w.items() if np.isfinite(v) and v > 0}
