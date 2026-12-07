"""
Hedge-Fund Grade Portfolio Curation System

This version incorporates a new, professional UI/UX inspired by the design
aesthetic of pizzint.watch, featuring a "glowy matte" dark charcoal theme.
It uses subtle glows and a cohesive color palette for a production-grade feel.

**New in v12: Enhanced Market Regime Detection sensitivity to reduce "CHOP"
classifications and improve responsiveness to changing market dynamics.**
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Sequence, Tuple
import io
import re
from scipy import stats
import market_data
from market_data import DEFAULT_FETCH_PERIOD, DEFAULT_HISTORY_DAYS
from sklearn.preprocessing import StandardScaler

# --- System Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler('system.log'), logging.StreamHandler()])
st.set_page_config(page_title="Pragati : Quantitative Portfolio Curation System", page_icon="✨", layout="wide", initial_sidebar_state="expanded")

# "Glowy Matte" Gold/Yellow Inspired Dashboard CSS
st.markdown("""
<style>
    :root {
        --primary-color: #FFC300; /* Vibrant Gold/Yellow */
        --background-color: #0F0F0F; /* Near Black */
        --secondary-background-color: #1A1A1A; /* Charcoal */
        --text-color: #EAEAEA; /* Light Grey */
        --text-color-darker: #888888; /* Grey */
        --primary-rgb: 255, 195, 0; /* RGB for Gold/Yellow */
    }
    .main, [data-testid="stSidebar"] {
        background-color: var(--background-color);
        color: var(--text-color);
    }
    .stApp > header { background-color: transparent; }
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] {
        color: var(--text-color-darker);
        border-bottom: 2px solid transparent;
        transition: color 0.3s, border-bottom 0.3s;
    }
    .stTabs [aria-selected="true"] {
        color: var(--primary-color);
        border-bottom: 2px solid var(--primary-color);
    }
    .metric-card {
        background-color: var(--secondary-background-color);
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid var(--primary-color);
        box-shadow: 0 0 25px rgba(var(--primary-rgb), 0.2);
    }
    h1, h2, h3, h4, h5, h6 {
        color: var(--text-color);
        text-shadow: 0 0 10px rgba(var(--primary-rgb), 0.4);
    }
    h2 {
        border-bottom: 2px solid var(--secondary-background-color);
        padding-bottom: 10px;
    }
    .stPlotlyChart, .stDataFrame {
        border-radius: 8px;
        background-color: var(--secondary-background-color);
        padding: 10px;
        box-shadow: 0 0 25px rgba(var(--primary-rgb), 0.15);
    }
    .stButton>button {
        border: 2px solid var(--primary-color);
        background: transparent;
        color: var(--primary-color);
        transition: all 0.3s ease-in-out;
    }
    .stButton>button:hover {
        box-shadow: 0 0 25px rgba(var(--primary-rgb), 0.6);
        background: var(--primary-color);
        color: #1A1A1A; /* Dark text on hover for contrast */
        transform: scale(1.02);
    }
</style>
""", unsafe_allow_html=True)

# --- Session State Management ---
if 'performance' not in st.session_state: st.session_state.performance = None
if 'portfolio' not in st.session_state: st.session_state.portfolio = None
if 'current_df' not in st.session_state: st.session_state.current_df = None
if 'selected_date' not in st.session_state: st.session_state.selected_date = None
# Set fixed position size limits
if 'min_pos_pct' not in st.session_state: st.session_state.min_pos_pct = 1.0
if 'max_pos_pct' not in st.session_state: st.session_state.max_pos_pct = 10.0

# --- Base Classes and Utilities ---
def fix_csv_export(df: pd.DataFrame) -> bytes:
    output = io.BytesIO()
    df.to_csv(output, index=False, encoding='utf-8-sig')
    return output.getvalue()

def scores_to_weights(scores, floor_frac: float = 0.05) -> np.ndarray:
    """
    Turn raw conviction scores into non-negative weights that sum to 1.

    Scores that are already non-negative are used proportionally, exactly as before.
    Scores that straddle zero (standardised output, or a blend of cross-sectional
    z-scores) are the problem case: `score / score.sum()` divides by a sum near zero,
    and where that sum is non-positive the caller's `if total > 0` fallback threw the
    model away and equal-weighted everything. Those are shifted by the minimum, which
    preserves the ranking and the gaps between scores. `floor_frac` leaves the weakest
    name a sliver rather than exactly zero so it can still be ordered.
    """
    s = np.asarray(scores, dtype=float)
    n = s.size
    if n == 0:
        return s
    s = np.where(np.isfinite(s), s, np.nan)
    if np.all(np.isnan(s)):
        return np.full(n, 1.0 / n)
    s = np.where(np.isnan(s), np.nanmin(s), s)

    total = s.sum()
    if s.min() >= 0 and total > 0:
        return s / total  # unchanged: proportional weighting for non-negative scores

    spread = s.max() - s.min()
    if spread <= 0:
        return np.full(n, 1.0 / n)
    shifted = (s - s.min()) + floor_frac * spread / n
    shifted_total = shifted.sum()
    return shifted / shifted_total if shifted_total > 0 else np.full(n, 1.0 / n)


class BaseStrategy(ABC):
    @abstractmethod
    def generate_portfolio(self, df: pd.DataFrame, sip_amount: float = 100000.0) -> pd.DataFrame:
        pass

    def _clean_data(self, df: pd.DataFrame, required_columns: List[str]) -> pd.DataFrame:
        """A standardized data cleaning utility for strategies."""
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns for this strategy: {missing_cols}")

        df_copy = df.copy()
        
        rsi_columns = ['rsi latest', 'rsi weekly']
        for col in rsi_columns:
            if col in df_copy.columns:
                df_copy[col] = df_copy[col].fillna(50.0)

        ma_columns = ['ma90 latest', 'ma200 latest', 'ma90 weekly', 'ma200 weekly', 'ma20 latest', 'ma20 weekly']
        fallback_ma = df_copy['price'].median()
        for col in ma_columns:
            if col in df_copy.columns:
                invalid = (df_copy[col].isna()) | (df_copy[col] <= 0) | (df_copy[col] / df_copy['price'] > 10) | (df_copy[col] / df_copy['price'] < 0.1)
                df_copy[col] = np.where(invalid, fallback_ma, df_copy[col])

        df_copy = df_copy.replace([np.inf, -np.inf], 0).fillna(0)
        return df_copy

    # Position-size limits enforced by _allocate_portfolio, as fractions of capital.
    MIN_POSITION_WEIGHT = 0.01
    MAX_POSITION_WEIGHT = 0.10

    @staticmethod
    def _enforce_weight_limits(weights, min_w: float, max_w: float) -> np.ndarray:
        """
        Normalise `weights` to sum to 1 while keeping every position in [min_w, max_w].

        Clipping and re-normalising fight each other: rescaling a clipped vector back to
        sum 1 lifts the capped entries straight back above the cap. This iterates to a
        fixed point instead, pushing the leftover weight only onto positions that still
        have room, so the bounds actually hold. When the bounds cannot both be met for n
        positions (n * max_w < 1, or n * min_w > 1) the infeasible side is relaxed to
        equal weight, the nearest feasible allocation.
        """
        w = np.asarray(weights, dtype=float)
        n = w.size
        if n == 0:
            return w
        w = np.where(np.isfinite(w), w, 0.0)
        w = np.clip(w, 0.0, None)  # a negative score carries no allocation meaning
        total = w.sum()
        w = w / total if total > 0 else np.full(n, 1.0 / n)

        if n * max_w < 1.0:
            max_w = 1.0 / n
        if n * min_w > 1.0:
            min_w = 1.0 / n

        for _ in range(100):
            clipped = np.clip(w, min_w, max_w)
            excess = 1.0 - clipped.sum()
            if abs(excess) < 1e-12:
                return clipped
            free = (clipped < max_w - 1e-15) if excess > 0 else (clipped > min_w + 1e-15)
            if not free.any():
                break
            room = (max_w - clipped) if excess > 0 else (clipped - min_w)
            room_total = room[free].sum()
            share = room[free] / room_total if room_total > 0 else np.full(int(free.sum()), 1.0 / int(free.sum()))
            w = clipped.copy()
            w[free] = clipped[free] + share * excess
        final = np.clip(w, min_w, max_w)
        final_total = final.sum()
        return final / final_total if final_total > 0 else np.full(n, 1.0 / n)

    def _allocate_portfolio(self, df: pd.DataFrame, sip_amount: float) -> pd.DataFrame:
        """Standardized portfolio allocation and cash distribution logic."""
        empty = pd.DataFrame(columns=['symbol', 'price', 'weightage_pct', 'units', 'value'])
        if df is None or df.empty or 'weightage' not in df.columns:
            return empty

        df = df.copy()
        df['price'] = pd.to_numeric(df['price'], errors='coerce')
        df = df[df['price'].notna() & (df['price'] > 0)]
        if df.empty:
            return empty

        raw = pd.to_numeric(df['weightage'], errors='coerce').to_numpy(dtype=float)
        if not np.isfinite(raw).any() or np.nansum(np.clip(raw, 0.0, None)) <= 0:
            raw = np.full(len(df), 1.0 / len(df))
        df['weightage'] = self._enforce_weight_limits(
            raw, self.MIN_POSITION_WEIGHT, self.MAX_POSITION_WEIGHT)
        df['weightage_pct'] = df['weightage'] * 100
        df = df.sort_values('weightage', ascending=False).reset_index(drop=True)

        df['units'] = np.floor((sip_amount * df['weightage']) / df['price'])
        remaining_cash = sip_amount - (df['units'] * df['price']).sum()

        # Deploy the leftover cash, highest weight first. Skip a name that is simply too
        # expensive for the cash on hand instead of stopping at it, and never let a top-up
        # push a position past its cap.
        cap_value = max(self.MAX_POSITION_WEIGHT, 1.0 / len(df)) * sip_amount
        for _ in range(len(df)):
            bought = False
            for idx in df.index:
                price = df.at[idx, 'price']
                if price <= remaining_cash and (df.at[idx, 'units'] + 1) * price <= cap_value:
                    df.at[idx, 'units'] += 1
                    remaining_cash -= price
                    bought = True
            if not bought:
                break

        df['value'] = df['units'] * df['price']
        return df[['symbol', 'price', 'weightage_pct', 'units', 'value']].reset_index(drop=True)

# =====================================
# PR_v1 Strategy Implementation
# =====================================

class PRStrategy(BaseStrategy):
    def generate_portfolio(self, df: pd.DataFrame, sip_amount: float = 100000.0) -> pd.DataFrame:
        """
        PR_v1 Strategy: Original Pragati Logic with Full Multiplier Fidelity
        - Fixed weightings (no regime adaptation)
        - 10% max position, 1% min position
        - Intelligent cash allocation based on weekly oversold signals
        """
        # --- Data Validation & NaN Handling (aligned with PR_v1) ---
        required_columns = [
            'symbol', 'price', 'rsi latest', 'rsi weekly', 'osc latest', 'osc weekly',
            '9ema osc latest', '9ema osc weekly', '21ema osc latest', '21ema osc weekly',
            'zscore latest', 'zscore weekly', 'ma90 latest', 'ma200 latest',
            'ma90 weekly', 'ma200 weekly', 'dev20 latest', 'dev20 weekly',
            'ma20 latest', 'ma20 weekly'
        ]
        df = self._clean_data(df, required_columns)


        # --- Multiplier Calculations (Vectorized, PR_v1 Exact Logic) ---

        # RSI Multiplier
        weighted_rsi = df['rsi weekly'] * 0.55 + df['rsi latest'] * 0.45
        df['rsi_mult'] = np.select(
            [weighted_rsi < 30, (weighted_rsi >= 30) & (weighted_rsi < 50),
             (weighted_rsi >= 50) & (weighted_rsi < 70), weighted_rsi >= 70],
            [3.5 - (weighted_rsi / 30) * 1.5,
             2 - (weighted_rsi - 30) / 20,
             1 - (weighted_rsi - 50) / 20,
             0.3 + (100 - weighted_rsi) / 30],
            default=1.0
        )

        # OSC Multiplier (12-tier, corrected order)
        osc_w, osc_d = df['osc weekly'], df['osc latest']
        df['osc_mult'] = np.select(
            [(osc_w < -80) & (osc_d < -95), (osc_w < -80) & (osc_d >= -95),
             (osc_w < -70) & (osc_d < -90), (osc_w < -70) & (osc_d >= -90),
             (osc_w < -60) & (osc_d < -85),
             (osc_w < -50) & (osc_d < -80),
             (osc_w < -40) & (osc_d < -70),
             (osc_w < -30) & (osc_d < -60),
             (osc_w < -20) & (osc_d < -50),
             (osc_w < -10) & (osc_d < -40),
             (osc_w < 0) & (osc_d < -30),
             osc_d < -95,
             (osc_d > 80) & (osc_w > 70)],
            [3.5, 3.2, 2.8, 2.5, 2.3, 2.0, 1.8, 1.6, 1.5, 1.4, 1.3, 2.0, 0.2],
            default=1.0
        )

        # 9EMA OSC Multiplier
        ema9_w, ema9_d = df['9ema osc weekly'], df['9ema osc latest']
        df['ema_osc_mult'] = np.select(
            [(ema9_w < -80) & (ema9_d < -90), (ema9_w < -80) & (ema9_d >= -90),
             (ema9_w < -70) & (ema9_d < -80), (ema9_w < -70) & (ema9_d >= -80),
             (ema9_w < -60) & (ema9_d < -70),
             (ema9_w < -50) & (ema9_d < -60),
             (ema9_w < -40) & (ema9_d < -50),
             (ema9_w < -30) & (ema9_d < -40),
             ema9_d < -90],
            [3.5, 3.2, 2.8, 2.5, 2.3, 2.0, 1.8, 1.6, 2.0],
            default=1.0
        )

        # 21EMA OSC Multiplier
        ema21_w, ema21_d = df['21ema osc weekly'], df['21ema osc latest']
        df['21ema_osc_mult'] = np.select(
            [(ema21_w < -80) & (ema21_d < -90), (ema21_w < -80) & (ema21_d >= -90),
             (ema21_w < -70) & (ema21_d < -80), (ema21_w < -70) & (ema21_d >= -80),
             (ema21_w < -60) & (ema21_d < -70),
             (ema21_w < -50) & (ema21_d < -60),
             (ema21_w < -40) & (ema21_d < -50),
             (ema21_w < -30) & (ema21_d < -40),
             ema21_d < -90],
            [3.5, 3.2, 2.8, 2.5, 2.3, 2.0, 1.8, 1.6, 2.0],
            default=1.0
        )

        # Z-Score Multiplier
        z_w, z_d = df['zscore weekly'], df['zscore latest']
        df['zscore_mult'] = np.select(
            [(z_w < -2.5) & (z_d < -2.5), (z_w < -2.5) & (z_d >= -2.5),
             (z_w < -2.0) & (z_d < -2.0),
             (z_w < -1.5) & (z_d < -1.5),
             (z_w < -1.2) & (z_d < -1.2),
             (z_w < -1.0) & (z_d < -1.0),
             z_d < -2.5],
            [3.5, 3.2, 2.8, 2.5, 2.2, 2.0, 2.0],
            default=1.0
        )

        # Spread Multiplier
        eps = 1e-6
        safe_div = lambda num, den: np.clip(num * 100 / np.where(den > eps, den, eps), -100, 100)
        s90d = safe_div(df['ma90 latest'] - df['price'], df['ma90 latest'])
        s200d = safe_div(df['ma200 latest'] - df['price'], df['ma200 latest'])
        s90w = safe_div(df['ma90 weekly'] - df['price'], df['ma90 weekly'])
        s200w = safe_div(df['ma200 weekly'] - df['price'], df['ma200 weekly'])
        ws90 = s90d * 0.6 + s90w * 0.4
        ws200 = s200d * 0.6 + s200w * 0.4
        df['spread_mult'] = np.select(
            [(ws90 > 1.5) & (ws200 > 1.5) & (df['rsi latest'] < 40),
             (ws90 < -1.5) & (ws200 < -1.5) & (df['rsi latest'] > 70)],
            [3.5, 0.5],
            default=1.0
        )

        # Bollinger Multiplier (using MA20/dev20)
        bd, bw = df['ma20 latest'], df['ma20 weekly']
        dd, dw = 2 * df['dev20 latest'], 2 * df['dev20 weekly']
        lb_d, lb_w = bd - dd, bw - dw
        ub_d, ub_w = bd + dd, bw + dw
        w_lb = lb_d * 0.6 + lb_w * 0.4
        w_ub = ub_d * 0.6 + ub_w * 0.4
        w_dev = dd * 0.6 + dw * 0.4
        std_below = (w_lb - df['price']) / np.maximum(w_dev, eps)
        std_above = (df['price'] - w_ub) / np.maximum(w_dev, eps)
        df['bollinger_mult'] = np.select(
            [(df['price'] < w_lb) & (df['rsi latest'] < 40) & (std_below > 3.0),
             (df['price'] < w_lb) & (df['rsi latest'] < 40) & (std_below > 2.0),
             (df['price'] < w_lb) & (df['rsi latest'] < 40) & (std_below > 1.0),
             (df['price'] < w_lb) & (df['rsi latest'] < 40),
             (df['price'] > w_ub) & (df['rsi latest'] > 70) & (std_above > 3.0),
             (df['price'] > w_ub) & (df['rsi latest'] > 70) & (std_above > 2.0),
             (df['price'] > w_ub) & (df['rsi latest'] > 70) & (std_above > 1.0),
             (df['price'] > w_ub) & (df['rsi latest'] > 70)],
            [2.8, 2.5, 2.0, 1.5, 0.5, 0.6, 0.7, 0.8],
            default=1.0
        )

        # Trend Strength & Weekly Boost
        df['trend_strength'] = np.select(
            [(df['osc latest'] < -50), (df['osc weekly'] < -50),
             (df['9ema osc latest'] > 0) & (df['21ema osc latest'] > 0) & (df['osc latest'] > 0) & (df['rsi latest'] > 60)],
            [1.3, 1.5, 0.8],
            default=1.0
        )
        df['weekly_oversold_boost'] = np.where(df['osc weekly'] < -20, 1.2, 1.0)

        # --- Final Weighting (Fixed Weights) ---
        weights = {'rsi': 0.15, 'osc': 0.20, 'ema_osc': 0.15, '21ema_osc': 0.10,
                   'zscore': 0.15, 'spread': 0.15, 'bollinger': 0.10}
        df['base_mult'] = (
            df['rsi_mult'] * weights['rsi'] +
            df['osc_mult'] * weights['osc'] +
            df['ema_osc_mult'] * weights['ema_osc'] +
            df['21ema_osc_mult'] * weights['21ema_osc'] +
            df['zscore_mult'] * weights['zscore'] +
            df['spread_mult'] * weights['spread'] +
            df['bollinger_mult'] * weights['bollinger']
        )
        df['final_mult'] = df['base_mult'] * df['trend_strength'] * df['weekly_oversold_boost']

        # Normalize to weights
        df['weightage'] = scores_to_weights(df['final_mult'].to_numpy())

        return self._allocate_portfolio(df, sip_amount)

# =====================================
# CL_v1 Strategy Implementation
# =====================================

class CL1Strategy(BaseStrategy):
    def generate_portfolio(self, df: pd.DataFrame, sip_amount: float = 100000.0) -> pd.DataFrame:
        # Extracted from CL_v1.py: QuantitativeETFAnalyzer class
        class QuantitativeETFAnalyzer:
            """
            Advanced Quantitative ETF Analysis Engine

            Implements sophisticated multi-factor models for ETF selection based on:
            1. Statistical Anomaly Detection
            2. Multi-Timeframe Momentum Convergence
            3. Volatility-Adjusted Risk Assessment
            4. Cross-Asset Correlation Analysis
            5. Regime-Aware Factor Rotation
            """

            def __init__(self):
                self.factor_weights = {}
                self.regime_indicators = {}
                self.quality_threshold = 0.6  # Minimum quality score for selection

            def validate_and_prepare_data(self, df):
                """Enhanced data validation with quality scoring"""
                required_columns = ['symbol', 'price', 'rsi latest', 'rsi weekly',
                                'osc latest', 'osc weekly', '9ema osc latest', '9ema osc weekly',
                                '21ema osc latest', '21ema osc weekly', 'zscore latest', 'zscore weekly',
                                'date', 'ma90 latest', 'ma200 latest', 'ma90 weekly', 'ma200 weekly',
                                'dev20 latest', 'dev20 weekly']

                missing_columns = [col for col in required_columns if col not in df.columns]
                if missing_columns:
                    raise ValueError(f"Missing required columns: {missing_columns}")

                # Handle NaN values intelligently
                df = self._intelligent_nan_handling(df)

                # Calculate data quality score for each ETF
                df['data_quality_score'] = self._calculate_data_quality(df)

                # Filter out low-quality data points
                df = df[df['data_quality_score'] >= self.quality_threshold]

                return df

            def _intelligent_nan_handling(self, df):
                """Intelligent NaN handling preserving statistical properties"""
                # RSI columns: use neutral 50 for missing values
                rsi_columns = ['rsi latest', 'rsi weekly']
                for col in rsi_columns:
                    df[col] = df[col].fillna(50)

                # Oscillator columns: use sector/market median if available, otherwise 0
                osc_columns = [col for col in df.columns if 'osc' in col.lower()]
                for col in osc_columns:
                    df[col] = df[col].fillna(df[col].median())

                # Z-score: use 0 (neutral) for missing values
                zscore_columns = [col for col in df.columns if 'zscore' in col.lower()]
                for col in zscore_columns:
                    df[col] = df[col].fillna(0)

                # Moving averages: use price if available
                ma_columns = [col for col in df.columns if col.startswith('ma')]
                for col in ma_columns:
                    df[col] = df[col].fillna(df['price'])

                # Other columns: forward fill then backward fill
                for col in df.columns:
                    if col not in rsi_columns + osc_columns + zscore_columns + ma_columns:
                        df[col] = df[col].ffill().bfill().fillna(0)

                return df

            def _calculate_data_quality(self, df):
                """Calculate comprehensive data quality score"""
                quality_factors = []

                # Completeness factor (penalize excessive zeros/NaNs)
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                completeness = 1 - (df[numeric_cols] == 0).sum(axis=1) / len(numeric_cols)
                quality_factors.append(completeness)

                # Consistency factor (check for outliers in key metrics)
                key_metrics = ['rsi latest', 'rsi weekly', 'osc latest', 'osc weekly']
                for metric in key_metrics:
                    if metric in df.columns:
                        z_scores = np.abs(stats.zscore(df[metric].fillna(0)))
                        consistency = np.clip(1 - z_scores / 5, 0, 1)  # Penalize extreme outliers
                        quality_factors.append(consistency)

                # Average all quality factors
                return np.mean(quality_factors, axis=0)

            def detect_market_regime(self, df):
                """Advanced regime detection using multiple indicators"""
                # Calculate aggregate market indicators
                avg_rsi = df['rsi latest'].mean()
                avg_osc = df['osc latest'].mean()
                volatility_regime = df['dev20 latest'].mean() / df['price'].mean()

                # Cross-timeframe momentum consistency
                momentum_consistency = np.corrcoef(df['osc latest'], df['osc weekly'])[0, 1]

                # Regime classification with confidence score
                if avg_rsi < 35 and avg_osc < -40 and volatility_regime > 0.02:
                    regime = "CRISIS"
                    confidence = 0.9
                elif avg_rsi < 45 and avg_osc < -20 and momentum_consistency > 0.7:
                    regime = "BEAR_TREND"
                    confidence = 0.8
                elif avg_rsi > 65 and avg_osc > 30 and volatility_regime < 0.015:
                    regime = "BULL_EUPHORIA"
                    confidence = 0.85
                elif avg_rsi > 55 and avg_osc > 10 and momentum_consistency > 0.6:
                    regime = "BULL_TREND"
                    confidence = 0.75
                else:
                    regime = "NEUTRAL_RANGE"
                    confidence = 0.6

                self.regime_indicators = {
                    'regime': regime,
                    'confidence': confidence,
                    'avg_rsi': avg_rsi,
                    'avg_osc': avg_osc,
                    'volatility': volatility_regime,
                    'momentum_consistency': momentum_consistency
                }

                return regime, confidence

            def calculate_statistical_anomaly_score(self, df):
                """Identify statistical anomalies across multiple dimensions"""
                anomaly_components = []

                # 1. Multi-timeframe RSI divergence
                rsi_divergence = np.abs(df['rsi latest'] - df['rsi weekly']) / (df['rsi latest'] + df['rsi weekly'] + 1e-6)
                rsi_anomaly = np.where((df['rsi latest'] < 30) & (df['rsi weekly'] < 35) & (rsi_divergence < 0.2),
                                    3.0 - (df['rsi latest'] + df['rsi weekly']) / 20, 0)
                anomaly_components.append(rsi_anomaly)

                # 2. Oscillator cascade effect (multiple timeframes aligned)
                osc_cascade = np.where((df['osc latest'] < -70) & (df['osc weekly'] < -60) &
                                    (df['9ema osc latest'] < df['21ema osc latest']),
                                    2.5 + np.abs(df['osc latest'] + df['osc weekly']) / 100, 0)
                anomaly_components.append(osc_cascade)

                # 3. Z-score statistical significance
                zscore_significance = np.where((df['zscore latest'] < -2.0) & (df['zscore weekly'] < -1.5),
                                            np.minimum(np.abs(df['zscore latest']) + np.abs(df['zscore weekly']), 5.0), 0)
                anomaly_components.append(zscore_significance)

                # Combine anomaly scores
                df['anomaly_score'] = np.sum(anomaly_components, axis=0)
                return df

            def calculate_momentum_score(self, df):
                """Calculate momentum convergence score"""
                momentum_score = (
                    (df['rsi latest'] < 40).astype(int) * 1.5 +
                    (df['rsi weekly'] < 45).astype(int) * 1.0 +
                    (df['osc latest'] < -50).astype(int) * 1.2 +
                    (df['osc weekly'] < -40).astype(int) * 0.8
                )
                df['momentum_score'] = momentum_score
                return df

            def calculate_risk_adjusted_score(self, df):
                """Calculate risk-adjusted score using volatility and z-scores"""
                df['risk_score'] = np.where(
                    (df['dev20 latest'] / df['price'] < 0.015) & (np.abs(df['zscore latest']) < 2.0),
                    2.0,
                    np.where((df['dev20 latest'] / df['price'] < 0.03) & (np.abs(df['zscore latest']) < 3.0), 1.0, 0.5)
                )
                return df

            def calculate_composite_score(self, df):
                """Combine all factors into a composite score"""
                # Dynamic factor weights based on regime
                regime, _ = self.detect_market_regime(df)
                if regime == "CRISIS":
                    self.factor_weights = {'anomaly': 0.4, 'momentum': 0.2, 'risk_adjusted': 0.2, 'consistency': 0.1, 'quality': 0.1}
                elif regime == "BEAR_TREND":
                    self.factor_weights = {'anomaly': 0.3, 'momentum': 0.3, 'risk_adjusted': 0.2, 'consistency': 0.1, 'quality': 0.1}
                else:
                    self.factor_weights = {'anomaly': 0.25, 'momentum': 0.25, 'risk_adjusted': 0.2, 'consistency': 0.15, 'quality': 0.15}

                # Calculate consistency score
                df['consistency_score'] = np.where(
                    np.abs(df['rsi latest'] - df['rsi weekly']) < 10,
                    2.0,
                    np.where(np.abs(df['rsi latest'] - df['rsi weekly']) < 20, 1.0, 0.5)
                )

                # Normalize scores
                scaler = StandardScaler()
                score_columns = ['anomaly_score', 'momentum_score', 'risk_score', 'consistency_score', 'data_quality_score']
                normalized_scores = scaler.fit_transform(df[score_columns])

                # Apply weights
                df['composite_score'] = np.sum(normalized_scores * list(self.factor_weights.values()), axis=1)

                return df

            def allocate_portfolio(self, df, sip_amount):
                """Allocate portfolio based on composite scores"""
                df = df.sort_values('composite_score', ascending=False)
                # composite_score is a weighted sum of StandardScaler output, so it is
                # centred on zero and sums to ~1e-15. Dividing by that sum made
                # 'total_score > 0' false and collapsed every position to 1/n, i.e. the
                # whole multi-factor model had no effect on allocation. Shift instead.
                df['weightage'] = scores_to_weights(df['composite_score'].to_numpy())

                # The parent class's _allocate_portfolio handles capping and unit calculation
                return df

        if df is None or df.empty:
            return pd.DataFrame()
        try:
            analyzer = QuantitativeETFAnalyzer()
            df_prepared = analyzer.validate_and_prepare_data(df.copy())
            if df_prepared.empty:
                return pd.DataFrame()
            regime, confidence = analyzer.detect_market_regime(df_prepared)
            df_prepared = analyzer.calculate_statistical_anomaly_score(df_prepared)
            df_prepared = analyzer.calculate_momentum_score(df_prepared)
            df_prepared = analyzer.calculate_risk_adjusted_score(df_prepared)
            df_prepared = analyzer.calculate_composite_score(df_prepared)
            portfolio_df = analyzer.allocate_portfolio(df_prepared, sip_amount)
            return self._allocate_portfolio(portfolio_df, sip_amount)
        except Exception as e:
            logging.error(f"Error in CL1Strategy portfolio generation: {str(e)}")
            raise
# =====================================
# CL_v2 Strategy Implementation
# =====================================

class CL2Strategy(BaseStrategy):
    def generate_portfolio(self, df: pd.DataFrame, sip_amount: float = 100000.0) -> pd.DataFrame:
        """
        CL_v2 Strategy: Hybrid Pragati + Advanced Enhancements
        Analyzes all entries and allocates with intelligent tiered weighting.
        """
        class QuantitativeETFAnalyzer:
            """
            Advanced Quantitative ETF Analysis Engine
            Implements sophisticated multi-factor models for ETF selection based on:
            1. Statistical Anomaly Detection
            2. Multi-Timeframe Momentum Convergence
            3. Volatility-Adjusted Risk Assessment
            4. Cross-Asset Correlation Analysis
            5. Regime-Aware Factor Rotation
            """
            def __init__(self):
                self.factor_weights = {}
                self.regime_indicators = {}
                self.quality_threshold = 0.6

            def validate_and_prepare_data(self, df):
                required_columns = ['symbol', 'price', 'rsi latest', 'rsi weekly',
                                   'osc latest', 'osc weekly', '9ema osc latest', '9ema osc weekly',
                                   '21ema osc latest', '21ema osc weekly', 'zscore latest', 'zscore weekly',
                                   'date', 'ma90 latest', 'ma200 latest', 'ma90 weekly', 'ma200 weekly',
                                   'dev20 latest', 'dev20 weekly']
                missing_columns = [col for col in required_columns if col not in df.columns]
                if missing_columns:
                    raise ValueError(f"Missing required columns: {missing_columns}")
                df = self._intelligent_nan_handling(df)
                df['data_quality_score'] = self._calculate_data_quality(df)
                return df

            def _intelligent_nan_handling(self, df):
                rsi_columns = ['rsi latest', 'rsi weekly']
                for col in rsi_columns:
                    df[col] = df[col].fillna(50)
                osc_columns = [col for col in df.columns if 'osc' in col.lower()]
                for col in osc_columns:
                    df[col] = df[col].fillna(df[col].median())
                zscore_columns = [col for col in df.columns if 'zscore' in col.lower()]
                for col in zscore_columns:
                    df[col] = df[col].fillna(0)
                ma_columns = [col for col in df.columns if col.startswith('ma')]
                for col in ma_columns:
                    df[col] = df[col].fillna(df['price'])
                for col in df.columns:
                    if col not in rsi_columns + osc_columns + zscore_columns + ma_columns:
                        df[col] = df[col].ffill().bfill().fillna(0)
                return df

            def _calculate_data_quality(self, df):
                quality_factors = []
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                completeness = 1 - (df[numeric_cols] == 0).sum(axis=1) / len(numeric_cols)
                quality_factors.append(completeness)
                key_metrics = ['rsi latest', 'rsi weekly', 'osc latest', 'osc weekly']
                for metric in key_metrics:
                    if metric in df.columns:
                        z_scores = np.abs(stats.zscore(df[metric].fillna(0)))
                        consistency = np.clip(1 - z_scores / 5, 0, 1)
                        quality_factors.append(consistency)
                return np.mean(quality_factors, axis=0)

            def detect_market_regime(self, df):
                avg_rsi = df['rsi latest'].mean()
                avg_osc = df['osc latest'].mean()
                volatility_regime = df['dev20 latest'].mean() / df['price'].mean()
                momentum_consistency = np.corrcoef(df['osc latest'], df['osc weekly'])[0, 1]
                if avg_rsi < 35 and avg_osc < -40 and volatility_regime > 0.02:
                    regime, confidence = "CRISIS", 0.9
                elif avg_rsi < 45 and avg_osc < -20 and momentum_consistency > 0.7:
                    regime, confidence = "BEAR_TREND", 0.8
                elif avg_rsi > 65 and avg_osc > 30 and volatility_regime < 0.015:
                    regime, confidence = "BULL_EUPHORIA", 0.85
                elif avg_rsi > 55 and avg_osc > 10 and momentum_consistency > 0.6:
                    regime, confidence = "BULL_TREND", 0.75
                else:
                    regime, confidence = "NEUTRAL_RANGE", 0.6
                self.regime_indicators = {
                    'regime': regime,
                    'confidence': confidence,
                    'avg_rsi': avg_rsi,
                    'avg_osc': avg_osc,
                    'volatility': volatility_regime,
                    'momentum_consistency': momentum_consistency
                }
                return regime, confidence

            def calculate_enhanced_technical_multipliers(self, df):
                df['rsi_mult'] = df.apply(self._calculate_rsi_mult_enhanced, axis=1)
                df['osc_mult'] = df.apply(self._calculate_osc_mult_enhanced, axis=1)
                df['ema9_osc_mult'] = df.apply(self._calculate_9ema_osc_mult_enhanced, axis=1)
                df['ema21_osc_mult'] = df.apply(self._calculate_21ema_osc_mult_enhanced, axis=1)
                df['zscore_mult'] = df.apply(self._calculate_zscore_mult_enhanced, axis=1)
                df['trend_strength'] = df.apply(self._calculate_trend_strength_enhanced, axis=1)
                df['spread_mult'] = df.apply(self._calculate_spread_mult_enhanced, axis=1)
                df['bollinger_mult'] = df.apply(self._calculate_bollinger_mult_enhanced, axis=1)
                return df

            def _calculate_rsi_mult_enhanced(self, row):
                weighted_rsi = (row['rsi weekly'] * 0.55 + row['rsi latest'] * 0.45)
                if weighted_rsi < 30:
                    base_mult = 3.5 - (weighted_rsi / 30) * 1.5
                elif weighted_rsi < 50:
                    base_mult = 2 - (weighted_rsi - 30) / 20
                elif weighted_rsi < 70:
                    base_mult = 1 - (weighted_rsi - 50) / 20
                else:
                    base_mult = 0.3 + (100 - weighted_rsi) / 30
                timeframe_consistency = 1.1 if abs(row['rsi latest'] - row['rsi weekly']) < 10 else 1.0
                return base_mult * timeframe_consistency

            def _calculate_osc_mult_enhanced(self, row):
                osc_weekly, osc_latest = row['osc weekly'], row['osc latest']
                if osc_weekly < -80 and osc_latest < -95: return 3.5
                elif osc_weekly < -80: return 3.2
                elif osc_weekly < -70 and osc_latest < -90: return 2.8
                elif osc_weekly < -70: return 2.5
                elif osc_weekly < -60 and osc_latest < -85: return 2.3
                elif osc_weekly < -50 and osc_latest < -80: return 2.0
                elif osc_weekly < -40 and osc_latest < -70: return 1.8
                elif osc_weekly < -30 and osc_latest < -60: return 1.6
                elif osc_weekly < -20 and osc_latest < -50: return 1.5
                elif osc_weekly < -10 and osc_latest < -40: return 1.4
                elif osc_weekly < 0 and osc_latest < -30: return 1.3
                elif osc_latest < -95: return 2.0
                elif osc_latest > 80 and osc_weekly > 70: return 0.2
                else: return 0.1

            def _calculate_9ema_osc_mult_enhanced(self, row):
                ema_weekly, ema_latest = row['9ema osc weekly'], row['9ema osc latest']
                if ema_weekly < -80 and ema_latest < -90: return 3.5
                elif ema_weekly < -80: return 3.2
                elif ema_weekly < -70 and ema_latest < -80: return 2.8
                elif ema_weekly < -70: return 2.5
                elif ema_weekly < -60 and ema_latest < -70: return 2.3
                elif ema_weekly < -50 and ema_latest < -60: return 2.0
                elif ema_weekly < -40 and ema_latest < -50: return 1.8
                elif ema_weekly < -30 and ema_latest < -40: return 1.6
                elif ema_latest < -90: return 2.0
                else: return 0.1

            def _calculate_21ema_osc_mult_enhanced(self, row):
                ema_21_weekly, ema_21_latest = row['21ema osc weekly'], row['21ema osc latest']
                if ema_21_weekly < -80 and ema_21_latest < -90: return 3.5
                elif ema_21_weekly < -80: return 3.2
                elif ema_21_weekly < -70 and ema_21_latest < -80: return 2.8
                elif ema_21_weekly < -70: return 2.5
                elif ema_21_weekly < -60 and ema_21_latest < -70: return 2.3
                elif ema_21_weekly < -50 and ema_21_latest < -60: return 2.0
                elif ema_21_weekly < -40 and ema_21_latest < -50: return 1.8
                elif ema_21_weekly < -30 and ema_21_latest < -40: return 1.6
                elif ema_21_latest < -90: return 2.0
                else: return 0.1

            def _calculate_zscore_mult_enhanced(self, row):
                zscore_weekly, zscore_latest = row['zscore weekly'], row['zscore latest']
                if zscore_weekly < -2.5 and zscore_latest < -3: return 3.5
                elif zscore_weekly < -2.5: return 3.2
                elif zscore_weekly < -2 and zscore_latest < -2.5: return 2.8
                elif zscore_weekly < -1.5 and zscore_latest < -2: return 2.5
                elif zscore_weekly < -1.2 and zscore_latest < -1.8: return 2.2
                elif zscore_weekly < -1 and zscore_latest < -1.5: return 2.0
                elif zscore_latest < -3: return 2.0
                else: return 0.1

            def _calculate_trend_strength_enhanced(self, row):
                if row['9ema osc latest'] > row['21ema osc latest'] and row['osc latest'] < -50:
                    return 1.3
                elif row['9ema osc weekly'] > row['21ema osc weekly'] and row['osc weekly'] < -50:
                    return 1.5
                elif row['9ema osc latest'] > 0 and row['21ema osc latest'] > 0 and row['osc latest'] > 0:
                    return 0.7
                else:
                    return 1.0

            def _calculate_spread_mult_enhanced(self, row, spreadup=1.5, spreadown=-1.5, lower_thres=40, higher_thres=70):
                epsilon = 1e-6
                def safe_div(n, d): return n * 100 / (d if d != 0 else epsilon)
                spread90_latest = safe_div(row['ma90 latest'] - row['price'], row['ma90 latest'])
                spread200_latest = safe_div(row['ma200 latest'] - row['price'], row['ma200 latest'])
                spread90_weekly = safe_div(row['ma90 weekly'] - row['price'], row['ma90 weekly'])
                spread200_weekly = safe_div(row['ma200 weekly'] - row['price'], row['ma200 weekly'])
                weighted_spread90 = spread90_latest * 0.60 + spread90_weekly * 0.40
                weighted_spread200 = spread200_latest * 0.60 + spread200_weekly * 0.40
                if weighted_spread90 > spreadup and weighted_spread200 > spreadup and row['rsi latest'] < lower_thres:
                    return 3.5
                elif weighted_spread90 < spreadown and weighted_spread200 < spreadown and row['rsi latest'] > higher_thres:
                    return 0.5
                else:
                    return 1.0

            def _calculate_bollinger_mult_enhanced(self, row, mult=2.0, lower_thres=40, higher_thres=70):
                basis_latest = row['ma90 latest']
                dev_latest = mult * row['dev20 latest']
                upper_s_latest = basis_latest + dev_latest
                lower1_latest = basis_latest - dev_latest
                basis_weekly = row['ma90 weekly']
                dev_weekly = mult * row['dev20 weekly']
                upper_s_weekly = basis_weekly + dev_weekly
                lower1_weekly = basis_weekly - dev_weekly
                weighted_upper_s = upper_s_latest * 0.60 + upper_s_weekly * 0.40
                weighted_lower1 = lower1_latest * 0.60 + lower1_weekly * 0.40
                if row['price'] < weighted_lower1 and row['rsi latest'] < lower_thres:
                    return 3.0
                elif row['price'] > weighted_upper_s and row['rsi latest'] > higher_thres:
                    return 0.5
                else:
                    return 1.0

            def calculate_momentum_convergence(self, df):
                ema_9_21_latest = df['9ema osc latest'] - df['21ema osc latest']
                ema_9_21_weekly = df['9ema osc weekly'] - df['21ema osc weekly']
                momentum_strength = np.abs(ema_9_21_latest) + np.abs(ema_9_21_weekly)
                convergence_quality = np.where(
                    (np.sign(ema_9_21_latest) == np.sign(ema_9_21_weekly)) & (momentum_strength > 10),
                    np.minimum(momentum_strength / 50, 2.0), 0
                )
                trend_exhaustion = np.where(
                    ((df['osc latest'] < -90) & (ema_9_21_latest > 0)) |
                    ((df['osc weekly'] < -80) & (ema_9_21_weekly > 0)),
                    2.0 + np.abs(df['osc latest']) / 100, 0
                )
                momentum_persistence = np.where(
                    (convergence_quality > 0) & (trend_exhaustion > 0),
                    np.minimum(convergence_quality + trend_exhaustion, 3.0),
                    convergence_quality + trend_exhaustion
                )
                df['momentum_score'] = momentum_persistence
                return df

            def calculate_risk_adjusted_attractiveness(self, df):
                vol_latest = df['dev20 latest'] / (df['price'] + 1e-6)
                vol_weekly = df['dev20 weekly'] / (df['price'] + 1e-6)
                avg_volatility = (vol_latest + vol_weekly) / 2
                risk_adj_factor = np.where(
                    avg_volatility < 0.01, 0.8,
                    np.where(avg_volatility < 0.03, 1.2,
                            np.where(avg_volatility < 0.05, 1.0,
                                    np.maximum(0.5, 1 - (avg_volatility - 0.05) * 10)))
                )
                ma_spread_90 = (df['ma90 latest'] - df['price']) / (df['ma90 latest'] + 1e-6)
                ma_spread_200 = (df['ma200 latest'] - df['price']) / (df['ma200 latest'] + 1e-6)
                mean_reversion_prob = np.where(
                    (ma_spread_90 > 0.1) & (ma_spread_200 > 0.15) & (df['rsi latest'] < 40),
                    np.minimum((ma_spread_90 + ma_spread_200) * 5, 2.5), 0
                )
                bb_basis = (df['ma90 latest'] + df['ma200 latest']) / 2
                bb_lower = bb_basis - 2 * df['dev20 latest']
                bb_position = (df['price'] - bb_lower) / (bb_basis - bb_lower + 1e-6)
                bb_score = np.where(
                    bb_position < 0.2, 2.0,
                    np.where(bb_position < 0.4, 1.5,
                            np.where(bb_position < 0.6, 1.0, 0.5))
                )
                df['risk_adjusted_score'] = (mean_reversion_prob + bb_score) * risk_adj_factor
                return df

            def calculate_adaptive_factor_weights(self, regime, confidence):
                base_weights = {'anomaly': 0.25, 'momentum': 0.20, 'risk_adjusted': 0.25, 'quality': 0.15, 'consistency': 0.15}
                if regime == "CRISIS":
                    self.factor_weights = {'anomaly': 0.35, 'momentum': 0.15, 'risk_adjusted': 0.30, 'quality': 0.15, 'consistency': 0.05}
                elif regime == "BEAR_TREND":
                    self.factor_weights = {'anomaly': 0.25, 'momentum': 0.30, 'risk_adjusted': 0.25, 'quality': 0.10, 'consistency': 0.10}
                elif regime in ["BULL_TREND", "BULL_EUPHORIA"]:
                    self.factor_weights = {'anomaly': 0.15, 'momentum': 0.20, 'risk_adjusted': 0.20, 'quality': 0.25, 'consistency': 0.20}
                else:
                    self.factor_weights = base_weights
                confidence_factor = 0.7 + 0.3 * confidence
                for k in self.factor_weights:
                    self.factor_weights[k] *= confidence_factor

            def calculate_consistency_score(self, df):
                latest_weekly_corr = []
                metrics_pairs = [('rsi latest', 'rsi weekly'), ('osc latest', 'osc weekly'),
                                ('9ema osc latest', '9ema osc weekly'), ('21ema osc latest', '21ema osc weekly')]
                for latest_col, weekly_col in metrics_pairs:
                    if len(df) > 1:
                        corr = np.corrcoef(df[latest_col], df[weekly_col])[0, 1]
                        latest_weekly_corr.append(max(0, corr))
                avg_correlation = np.mean(latest_weekly_corr) if latest_weekly_corr else 0
                oversold_signals = (
                    (df['rsi latest'] < 35).astype(int) +
                    (df['osc latest'] < -60).astype(int) +
                    (df['zscore latest'] < -1.5).astype(int) +
                    (df['rsi weekly'] < 40).astype(int) +
                    (df['osc weekly'] < -50).astype(int)
                )
                signal_coherence = oversold_signals / 5
                temporal_stability = 1 - np.minimum(np.abs(df['rsi latest'] - df['rsi weekly']) / 100, 1)
                df['consistency_score'] = avg_correlation * 0.4 + signal_coherence * 0.4 + temporal_stability * 0.2
                return df

            def calculate_original_base_score(self, df):
                original_weights = {'rsi': 0.15, 'osc': 0.20, 'ema_osc': 0.15, '21ema_osc': 0.10, 'zscore': 0.15, 'spread': 0.15, 'bollinger': 0.10}
                df['original_base_mult'] = (
                    df['rsi_mult'] * original_weights['rsi'] +
                    df['osc_mult'] * original_weights['osc'] +
                    df['ema9_osc_mult'] * original_weights['ema_osc'] +
                    df['ema21_osc_mult'] * original_weights['21ema_osc'] +
                    df['zscore_mult'] * original_weights['zscore'] +
                    df['spread_mult'] * original_weights['spread'] +
                    df['bollinger_mult'] * original_weights['bollinger']
                )
                df['original_final_mult'] = df['original_base_mult'] * df['trend_strength']
                df['weekly_oversold_boost'] = df['osc weekly'].apply(lambda x: 1.2 if x < -20 else 0.8)
                df['original_final_mult'] = df['original_final_mult'] * df['weekly_oversold_boost']
                return df

            def generate_hybrid_composite_score(self, df):
                if 'momentum_score' not in df.columns: df['momentum_score'] = 1.0
                if 'risk_adjusted_score' not in df.columns: df['risk_adjusted_score'] = 1.0
                if 'consistency_score' not in df.columns: df['consistency_score'] = 1.0
                max_original = df['original_final_mult'].max()
                df['normalized_original'] = (df['original_final_mult'] / max_original) * 5.0 if max_original > 0 else 0
                df['composite_score'] = (
                    df['normalized_original'] * 0.70 +
                    (df['momentum_score'] + df['risk_adjusted_score'] + df['consistency_score']) / 3 * 1.5 * 0.30
                )
                return df

            def intelligent_portfolio_construction(self, df, concentration_limit=0.10):
                selected_etfs = df.sort_values('composite_score', ascending=False).reset_index(drop=True)
                selected_etfs = self._calculate_dynamic_weights(selected_etfs, concentration_limit)
                return selected_etfs

            def _calculate_dynamic_weights(self, df, max_weight=0.10):
                n_etfs = len(df)
                equal_weight = 1.0 / n_etfs
                min_weight = 0.01 # Fixed minimum weight
                max_weight_limit = 0.10 # Fixed maximum weight
                scores = df['composite_score'].values
                if n_etfs == 1:
                    df['tier_multiplier'] = [1.0]
                else:
                    percentile_80 = np.percentile(scores, 80)
                    percentile_60 = np.percentile(scores, 60)
                    percentile_40 = np.percentile(scores, 40)
                    percentile_20 = np.percentile(scores, 20)
                    tier_multipliers = []
                    for score in scores:
                        if score >= percentile_80:
                            multiplier = 2.5 + (score - percentile_80) / max(scores.max() - percentile_80, 1e-6) * 0.5
                        elif score >= percentile_60:
                            multiplier = 1.8 + (score - percentile_60) / max(percentile_80 - percentile_60, 1e-6) * 0.7
                        elif score >= percentile_40:
                            multiplier = 1.2 + (score - percentile_40) / max(percentile_60 - percentile_40, 1e-6) * 0.6
                        elif score >= percentile_20:
                            multiplier = 0.8 + (score - percentile_20) / max(percentile_40 - percentile_20, 1e-6) * 0.4
                        else:
                            multiplier = 0.5 + (score - scores.min()) / max(percentile_20 - scores.min(), 1e-6) * 0.3
                        tier_multipliers.append(multiplier)
                    df['tier_multiplier'] = tier_multipliers
                raw_weights = np.array(df['tier_multiplier']) * equal_weight
                df['raw_weight'] = raw_weights / raw_weights.sum() if raw_weights.sum() > 0 else raw_weights
                df = self._apply_concentration_limits(df, max_weight_limit, min_weight)
                df['optimized_weight'] = df['final_weight']
                df['weightage_pct'] = df['optimized_weight'] * 100
                return df

            def _apply_concentration_limits(self, df, max_weight, min_weight):
                max_iterations = 20
                iteration = 0
                df['final_weight'] = df['raw_weight'].copy()
                while iteration < max_iterations:
                    over_weight_mask = df['final_weight'] > max_weight
                    under_weight_mask = df['final_weight'] < min_weight
                    if not (over_weight_mask.any() or under_weight_mask.any()):
                        break
                    if under_weight_mask.any():
                        shortfall = (min_weight - df.loc[under_weight_mask, 'final_weight']).sum()
                        df.loc[under_weight_mask, 'final_weight'] = min_weight
                        eligible_for_reduction = df['final_weight'] > min_weight
                        if eligible_for_reduction.sum() > 0:
                            reduction_capacity = (df.loc[eligible_for_reduction, 'final_weight'] - min_weight).sum()
                            if reduction_capacity > shortfall:
                                excess_weights = df.loc[eligible_for_reduction, 'final_weight'] - min_weight
                                reduction_factors = excess_weights / excess_weights.sum() * shortfall
                                df.loc[eligible_for_reduction, 'final_weight'] -= reduction_factors
                    if over_weight_mask.any():
                        excess = (df.loc[over_weight_mask, 'final_weight'] - max_weight).sum()
                        df.loc[over_weight_mask, 'final_weight'] = max_weight
                        eligible_for_increase = (df['final_weight'] < max_weight) & (df['final_weight'] >= min_weight)
                        if eligible_for_increase.sum() > 0:
                            available_capacity = max_weight - df.loc[eligible_for_increase, 'final_weight']
                            score_weights = df.loc[eligible_for_increase, 'composite_score'] / df.loc[eligible_for_increase, 'composite_score'].sum()
                            capacity_weights = available_capacity / available_capacity.sum()
                            allocation_factors = (score_weights * 0.5 + capacity_weights * 0.5)
                            allocation_factors = allocation_factors / allocation_factors.sum()
                            additional_weights = allocation_factors * excess
                            new_weights = df.loc[eligible_for_increase, 'final_weight'] + additional_weights
                            new_weights = np.minimum(new_weights, max_weight)
                            df.loc[eligible_for_increase, 'final_weight'] = new_weights
                    iteration += 1
                total = df['final_weight'].sum()
                if total > 0:
                    df['final_weight'] = df['final_weight'] / total
                return df

            def _allocate_remaining_cash(self, portfolio_df, remaining_cash):
                allocation_priority = portfolio_df.sort_values('composite_score', ascending=False)
                max_iterations = 100
                iteration = 0
                while remaining_cash > 0 and iteration < max_iterations:
                    allocated = False
                    for idx in allocation_priority.index:
                        etf_price = portfolio_df.at[idx, 'price']
                        total_value = (portfolio_df['units'] * portfolio_df['price']).sum()
                        if total_value == 0:
                            current_weight = 0
                        else:
                            current_weight = (portfolio_df.at[idx, 'units'] * etf_price) / total_value
                        if remaining_cash >= etf_price and current_weight < 0.12:
                            portfolio_df.at[idx, 'units'] += 1
                            remaining_cash -= etf_price
                            allocated = True
                            break
                    iteration += 1
                    if not allocated:
                        break
                return portfolio_df

        if df is None or df.empty:
            return pd.DataFrame()
        try:
            analyzer = QuantitativeETFAnalyzer()
            df_prepared = analyzer.validate_and_prepare_data(df.copy())
            if df_prepared.empty:
                return pd.DataFrame()

            regime, confidence = analyzer.detect_market_regime(df_prepared)
            analyzer.calculate_adaptive_factor_weights(regime, confidence)
            df_prepared = analyzer.calculate_enhanced_technical_multipliers(df_prepared)
            df_prepared = analyzer.calculate_original_base_score(df_prepared)
            df_prepared = analyzer.calculate_momentum_convergence(df_prepared)
            df_prepared = analyzer.calculate_risk_adjusted_attractiveness(df_prepared)
            df_prepared = analyzer.calculate_consistency_score(df_prepared)
            df_prepared = analyzer.generate_hybrid_composite_score(df_prepared)
            portfolio_df = analyzer.intelligent_portfolio_construction(df_prepared, concentration_limit=0.10)

            # intelligent_portfolio_construction already solved for tiered weights under
            # the 1%/10% concentration limits and stored them in 'optimized_weight'.
            # Recomputing weights from composite_score here discarded all of that work,
            # leaving _apply_concentration_limits as dead code. Use what it produced.
            if 'optimized_weight' in portfolio_df.columns:
                portfolio_df['weightage'] = portfolio_df['optimized_weight']
            else:
                portfolio_df['weightage'] = scores_to_weights(portfolio_df['composite_score'].to_numpy())

            return self._allocate_portfolio(portfolio_df, sip_amount)

        except Exception as e:
            logging.error(f"Error in CL2Strategy portfolio generation: {str(e)}")
            raise

# =====================================
# CL_v3 Strategy Implementation
# =====================================

class CL3Strategy(BaseStrategy):
    def generate_portfolio(self, df: pd.DataFrame, sip_amount: float = 100000.0) -> pd.DataFrame:
        """
        CL_v3 Strategy: Pragati Ultimate – Renaissance-Grade Quantitative Engine
        Always selects top 30 ETFs (or all if <30) with conviction-based dynamic allocation.
        """
        class UltimateETFAnalyzer:
            """
            Ultimate ETF Analysis Engine - Renaissance Technologies Grade
            Architecture:
            - Layer 1: Original Pragati Technical Indicators (60% weight)
            - Layer 2: Statistical Validation & Conviction Scoring (25% weight)
            - Layer 3: Market Regime & Risk Management (15% weight)
            """
            def __init__(self):
                self.market_regime = None
                self.regime_confidence = 0.5
                self.conviction_threshold = 0.65
                self.position_limits = {'min': 0.01, 'max': 0.10}

            def prepare_and_validate_data(self, df):
                required_columns = [
                    'symbol', 'price', 'date',
                    'rsi latest', 'rsi weekly',
                    'osc latest', 'osc weekly',
                    '9ema osc latest', '9ema osc weekly',
                    '21ema osc latest', '21ema osc weekly',
                    'zscore latest', 'zscore weekly',
                    'ma90 latest', 'ma200 latest',
                    'ma90 weekly', 'ma200 weekly',
                    'dev20 latest', 'dev20 weekly'
                ]
                missing = [col for col in required_columns if col not in df.columns]
                if missing:
                    raise ValueError(f"Missing columns: {missing}")
                df = self._handle_missing_values(df)
                df['data_quality'] = self._calculate_data_quality(df)
                df = self._handle_outliers(df)
                return df

            def _handle_missing_values(self, df):
                for col in ['rsi latest', 'rsi weekly']:
                    df[col] = df[col].fillna(50)
                osc_cols = [c for c in df.columns if 'osc' in c.lower()]
                for col in osc_cols:
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val if not np.isnan(median_val) else 0)
                zscore_cols = [c for c in df.columns if 'zscore' in c.lower()]
                for col in zscore_cols:
                    df[col] = df[col].fillna(0)
                ma_cols = [c for c in df.columns if c.startswith('ma')]
                for col in ma_cols:
                    df[col] = df[col].fillna(df['price'])
                dev_cols = [c for c in df.columns if 'dev' in c.lower()]
                for col in dev_cols:
                    df[col] = df[col].fillna(df['price'] * 0.01)
                return df

            def _calculate_data_quality(self, df):
                quality_scores = []
                for idx, row in df.iterrows():
                    score = 1.0
                    if row['rsi latest'] == 50 and row['rsi weekly'] == 50:
                        score -= 0.2
                    if row['osc latest'] == 0 or row['osc weekly'] == 0:
                        score -= 0.1
                    if row['price'] <= 0 or row['price'] > 10000:
                        score -= 0.3
                    quality_scores.append(max(0.3, score))
                return quality_scores

            def _handle_outliers(self, df):
                numerical_cols = df.select_dtypes(include=[np.number]).columns
                for col in numerical_cols:
                    if col not in ['price', 'symbol', 'data_quality']:
                        mean = df[col].mean()
                        std = df[col].std()
                        if std > 0:
                            df[col] = df[col].clip(mean - 3*std, mean + 3*std)
                return df

            def detect_market_regime(self, df):
                metrics = {
                    'avg_rsi': df['rsi latest'].mean(),
                    'avg_osc': df['osc latest'].mean(),
                    'volatility': df['dev20 latest'].mean() / df['price'].mean(),
                    'breadth': len(df[df['rsi latest'] < 50]) / len(df),
                    'momentum_consistency': np.corrcoef(df['osc latest'], df['osc weekly'])[0, 1]
                }
                if metrics['avg_rsi'] < 35 and metrics['avg_osc'] < -40:
                    self.market_regime, self.regime_confidence = "OVERSOLD_EXTREME", 0.9
                elif metrics['avg_rsi'] < 45 and metrics['breadth'] > 0.6:
                    self.market_regime, self.regime_confidence = "BEARISH", 0.8
                elif metrics['avg_rsi'] > 65 and metrics['avg_osc'] > 30:
                    self.market_regime, self.regime_confidence = "OVERBOUGHT", 0.85
                elif metrics['avg_rsi'] > 55 and metrics['breadth'] < 0.4:
                    self.market_regime, self.regime_confidence = "BULLISH", 0.75
                else:
                    self.market_regime, self.regime_confidence = "NEUTRAL", 0.6
                return self.market_regime, self.regime_confidence, metrics

            def calculate_technical_suite(self, df):
                df['rsi_mult'] = df.apply(self._calc_rsi_mult, axis=1)
                df['osc_mult'] = df.apply(self._calc_osc_mult, axis=1)
                df['ema9_mult'] = df.apply(self._calc_ema9_mult, axis=1)
                df['ema21_mult'] = df.apply(self._calc_ema21_mult, axis=1)
                df['zscore_mult'] = df.apply(self._calc_zscore_mult, axis=1)
                df['trend_strength'] = df.apply(self._calc_trend_strength, axis=1)
                df['spread_mult'] = df.apply(self._calc_spread_mult, axis=1)
                df['bollinger_mult'] = df.apply(self._calc_bollinger_mult, axis=1)
                df['weekly_boost'] = df['osc weekly'].apply(lambda x: 1.2 if x < -20 else 0.8)
                return df

            def _calc_rsi_mult(self, row):
                weighted_rsi = row['rsi weekly'] * 0.55 + row['rsi latest'] * 0.45
                if weighted_rsi < 30:
                    return 3.5 - (weighted_rsi / 30) * 1.5
                elif weighted_rsi < 50:
                    return 2 - (weighted_rsi - 30) / 20
                elif weighted_rsi < 70:
                    return 1 - (weighted_rsi - 50) / 20
                else:
                    return 0.3 + (100 - weighted_rsi) / 30

            def _calc_osc_mult(self, row):
                w, d = row['osc weekly'], row['osc latest']
                if w < -80 and d < -95: return 3.5
                elif w < -80: return 3.2
                elif w < -70 and d < -90: return 2.8
                elif w < -70: return 2.5
                elif w < -60 and d < -85: return 2.3
                elif w < -50 and d < -80: return 2.0
                elif w < -40 and d < -70: return 1.8
                elif w < -30 and d < -60: return 1.6
                elif w < -20 and d < -50: return 1.5
                elif w < -10 and d < -40: return 1.4
                elif w < 0 and d < -30: return 1.3
                elif d < -95: return 2.0
                elif d > 80 and w > 70: return 0.2
                else: return 0.1

            def _calc_ema9_mult(self, row):
                w, d = row['9ema osc weekly'], row['9ema osc latest']
                if w < -80 and d < -90: return 3.5
                elif w < -80: return 3.2
                elif w < -70 and d < -80: return 2.8
                elif w < -70: return 2.5
                elif w < -60 and d < -70: return 2.3
                elif w < -50 and d < -60: return 2.0
                elif w < -40 and d < -50: return 1.8
                elif w < -30 and d < -40: return 1.6
                elif d < -90: return 2.0
                else: return 0.1

            def _calc_ema21_mult(self, row):
                w, d = row['21ema osc weekly'], row['21ema osc latest']
                if w < -80 and d < -90: return 3.5
                elif w < -80: return 3.2
                elif w < -70 and d < -80: return 2.8
                elif w < -70: return 2.5
                elif w < -60 and d < -70: return 2.3
                elif w < -50 and d < -60: return 2.0
                elif w < -40 and d < -50: return 1.8
                elif w < -30 and d < -40: return 1.6
                elif d < -90: return 2.0
                else: return 0.1

            def _calc_zscore_mult(self, row):
                w, d = row['zscore weekly'], row['zscore latest']
                if w < -2.5 and d < -3: return 3.5
                elif w < -2.5: return 3.2
                elif w < -2 and d < -2.5: return 2.8
                elif w < -1.5 and d < -2: return 2.5
                elif w < -1.2 and d < -1.8: return 2.2
                elif w < -1 and d < -1.5: return 2.0
                elif d < -3: return 2.0
                else: return 0.1

            def _calc_trend_strength(self, row):
                if row['9ema osc latest'] > row['21ema osc latest'] and row['osc latest'] < -50:
                    return 1.3
                elif row['9ema osc weekly'] > row['21ema osc weekly'] and row['osc weekly'] < -50:
                    return 1.5
                elif row['9ema osc latest'] > 0 and row['21ema osc latest'] > 0 and row['osc latest'] > 0:
                    return 0.7
                else:
                    return 1.0

            def _calc_spread_mult(self, row):
                def safe_pct(val, base):
                    return val * 100 / (base if base != 0 else 1e-6)
                s90d = safe_pct(row['ma90 latest'] - row['price'], row['ma90 latest'])
                s200d = safe_pct(row['ma200 latest'] - row['price'], row['ma200 latest'])
                s90w = safe_pct(row['ma90 weekly'] - row['price'], row['ma90 weekly'])
                s200w = safe_pct(row['ma200 weekly'] - row['price'], row['ma200 weekly'])
                ws90 = s90d * 0.6 + s90w * 0.4
                ws200 = s200d * 0.6 + s200w * 0.4
                if ws90 > 1.5 and ws200 > 1.5 and row['rsi latest'] < 40:
                    return 3.5
                elif ws90 < -1.5 and ws200 < -1.5 and row['rsi latest'] > 70:
                    return 0.5
                else:
                    return 1.0

            def _calc_bollinger_mult(self, row):
                bd = row['ma90 latest']
                dd = 2 * row['dev20 latest']
                bw = row['ma90 weekly']
                dw = 2 * row['dev20 weekly']
                lower_d = bd - dd
                lower_w = bw - dw
                upper_d = bd + dd
                upper_w = bw + dw
                wl = lower_d * 0.6 + lower_w * 0.4
                wu = upper_d * 0.6 + upper_w * 0.4
                if row['price'] < wl and row['rsi latest'] < 40:
                    return 3.0
                elif row['price'] > wu and row['rsi latest'] > 70:
                    return 0.5
                else:
                    return 1.0

            def calculate_conviction_scores(self, df):
                df['signal_alignment'] = df.apply(self._calc_signal_alignment, axis=1)
                df['divergence_score'] = df.apply(self._detect_divergence, axis=1)
                df['mean_reversion'] = df.apply(self._calc_mean_reversion, axis=1)
                df['vol_quality'] = df.apply(self._calc_vol_quality, axis=1)
                df['conviction'] = (
                    df['signal_alignment'] * 0.35 +
                    df['divergence_score'] * 0.25 +
                    df['mean_reversion'] * 0.25 +
                    df['vol_quality'] * 0.15
                )
                return df

            def _calc_signal_alignment(self, row):
                signals = 0
                if row['rsi latest'] < 30 and row['rsi weekly'] < 35:
                    signals += 2
                elif row['rsi latest'] < 35 or row['rsi weekly'] < 40:
                    signals += 1
                if row['osc latest'] < -80 and row['osc weekly'] < -60:
                    signals += 2
                elif row['osc latest'] < -60 or row['osc weekly'] < -40:
                    signals += 1
                if row['zscore latest'] < -2 and row['zscore weekly'] < -1.5:
                    signals += 2
                elif row['zscore latest'] < -1.5 or row['zscore weekly'] < -1:
                    signals += 1
                return min(2.0, signals / 3)

            def _detect_divergence(self, row):
                price_low = row['price'] < row['ma90 latest'] * 0.95
                osc_improving = row['9ema osc latest'] > row['21ema osc latest']
                if price_low and osc_improving and row['osc latest'] < -50:
                    return 2.0
                elif price_low and osc_improving:
                    return 1.5
                elif osc_improving and row['osc latest'] < -30:
                    return 1.2
                else:
                    return 1.0

            def _calc_mean_reversion(self, row):
                if row['ma200 latest'] > 0:
                    dist = (row['ma200 latest'] - row['price']) / row['ma200 latest']
                else:
                    dist = 0
                if dist > 0.2 and row['zscore latest'] < -2:
                    return 2.5
                elif dist > 0.15 and row['zscore latest'] < -1.5:
                    return 2.0
                elif dist > 0.1:
                    return 1.5
                else:
                    return 1.0

            def _calc_vol_quality(self, row):
                if row['price'] > 0:
                    avg_vol = (row['dev20 latest'] + row['dev20 weekly']) / (2 * row['price'])
                else:
                    avg_vol = 0.05
                if 0.01 < avg_vol < 0.03:
                    return 1.5
                elif avg_vol < 0.01:
                    return 0.8
                elif avg_vol < 0.05:
                    return 1.0
                else:
                    return 0.7

            def calculate_composite_scores(self, df):
                weights = {'rsi': 0.15, 'osc': 0.20, 'ema9': 0.15, 'ema21': 0.10, 'zscore': 0.15, 'spread': 0.15, 'bollinger': 0.10}
                df['base_score'] = (
                    df['rsi_mult'] * weights['rsi'] +
                    df['osc_mult'] * weights['osc'] +
                    df['ema9_mult'] * weights['ema9'] +
                    df['ema21_mult'] * weights['ema21'] +
                    df['zscore_mult'] * weights['zscore'] +
                    df['spread_mult'] * weights['spread'] +
                    df['bollinger_mult'] * weights['bollinger']
                )
                df['base_score'] = df['base_score'] * df['trend_strength'] * df['weekly_boost']
                max_base = df['base_score'].max()
                df['base_score_norm'] = (df['base_score'] / max_base * 5) if max_base > 0 else df['base_score']
                df['composite_score'] = (
                    df['base_score_norm'] * 0.60 +
                    df['conviction'] * 1.5 * 0.25 +
                    df['data_quality'] * 2 * 0.15
                )
                if self.market_regime == "OVERSOLD_EXTREME":
                    df['composite_score'] *= 1.2
                elif self.market_regime == "BEARISH":
                    df['composite_score'] *= 1.1
                elif self.market_regime == "OVERBOUGHT":
                    df['composite_score'] *= 0.8
                return df

            def construct_portfolio(self, df, capital):
                portfolio = df.sort_values('composite_score', ascending=False).reset_index(drop=True)
                
                portfolio['weightage'] = scores_to_weights(portfolio['composite_score'].to_numpy())
                return portfolio

        if df is None or df.empty:
            return pd.DataFrame()
        try:
            analyzer = UltimateETFAnalyzer()
            df_prepared = analyzer.prepare_and_validate_data(df.copy())
            if df_prepared.empty:
                return pd.DataFrame()
                
            regime, confidence, regime_metrics = analyzer.detect_market_regime(df_prepared)
            df_prepared = analyzer.calculate_technical_suite(df_prepared)
            df_prepared = analyzer.calculate_conviction_scores(df_prepared)
            df_prepared = analyzer.calculate_composite_scores(df_prepared)
            portfolio_df = analyzer.construct_portfolio(df_prepared, sip_amount)

            return self._allocate_portfolio(portfolio_df, sip_amount)

        except Exception as e:
            logging.error(f"Error in CL3Strategy portfolio generation: {str(e)}")
            raise

# =====================================
# MOM_v1 Strategy: Multi-Factor Momentum Regime
# =====================================

class MOM1Strategy(BaseStrategy):
    """
    MOM_v1: Adaptive Multi-Factor Momentum with Regime Detection
    
    Core Philosophy:
    - Identifies momentum persistence across multiple timeframes
    - Uses cross-sectional momentum ranking with volatility adjustment
    - Implements momentum decay functions for optimal entry timing
    - Applies regime-specific factor tilts
    
    Key Features:
    1. Dual-timeframe momentum scoring (weekly dominance)
    2. Volatility-adjusted momentum strength
    3. Momentum acceleration detection
    4. Mean reversion overlay for extreme conditions
    5. Cross-asset momentum correlation filters
    """
    
    def generate_portfolio(self, df: pd.DataFrame, sip_amount: float = 100000.0) -> pd.DataFrame:
        # Data validation
        required_columns = [
            'symbol', 'price', 'rsi latest', 'rsi weekly', 'osc latest', 'osc weekly',
            '9ema osc latest', '9ema osc weekly', '21ema osc latest', '21ema osc weekly',
            'zscore latest', 'zscore weekly', 'ma90 latest', 'ma200 latest',
            'ma90 weekly', 'ma200 weekly', 'dev20 latest', 'dev20 weekly',
            'ma20 latest', 'ma20 weekly'
        ]
        df = self._clean_data(df, required_columns)
        
        df = self._detect_market_regime(df)
        df = self._calculate_momentum_scores(df)
        df = self._calculate_acceleration_factor(df)
        df = self._calculate_volatility_adjustment(df)
        df = self._calculate_mean_reversion_overlay(df)
        df = self._calculate_composite_momentum(df)
        
        # Convert final scores to weights for the allocation function
        df['weightage'] = scores_to_weights(df['final_momentum_score'].to_numpy())

        return self._allocate_portfolio(df, sip_amount)
    
    def _detect_market_regime(self, df):
        """Detect market regime for adaptive weighting"""
        avg_rsi = df['rsi latest'].mean()
        avg_osc = df['osc latest'].mean()
        avg_vol = (df['dev20 latest'] / df['price']).mean()
        
        # Regime classification
        if avg_rsi < 40 and avg_osc < -30:
            df['regime'] = 'OVERSOLD'
            df['regime_factor'] = 0.7  # Reduce momentum bias in oversold
        elif avg_rsi > 60 and avg_osc > 20:
            df['regime'] = 'MOMENTUM'
            df['regime_factor'] = 1.3  # Amplify momentum in trending
        elif avg_vol > 0.03:
            df['regime'] = 'VOLATILE'
            df['regime_factor'] = 0.8  # Dampen in high volatility
        else:
            df['regime'] = 'NEUTRAL'
            df['regime_factor'] = 1.0
        
        return df
    
    def _calculate_momentum_scores(self, df):
        """Calculate multi-factor momentum scores"""
        
        # 1. Price Momentum (relative to moving averages)
        df['price_mom_90'] = (df['price'] / df['ma90 latest'] - 1) * 100
        df['price_mom_200'] = (df['price'] / df['ma200 latest'] - 1) * 100
        df['price_mom_score'] = (df['price_mom_90'] * 0.6 + df['price_mom_200'] * 0.4)
        
        # 2. Oscillator Momentum (trend strength)
        # Positive when above zero, negative when below
        df['osc_momentum'] = (
            df['osc latest'] * 0.4 + 
            df['osc weekly'] * 0.6  # Weekly gets more weight
        )
        
        # 3. EMA Slope Momentum (acceleration)
        df['ema_slope'] = (
            (df['9ema osc latest'] - df['21ema osc latest']) * 0.5 +
            (df['9ema osc weekly'] - df['21ema osc weekly']) * 0.5
        )
        
        # 4. RSI Momentum (relative strength)
        # Transform RSI into momentum signal (50 is neutral)
        df['rsi_momentum'] = (
            (df['rsi latest'] - 50) * 0.4 +
            (df['rsi weekly'] - 50) * 0.6
        )
        
        # 5. Z-Score Momentum (statistical extremes)
        # Negative z-score = oversold = potential momentum reversal
        df['zscore_momentum'] = -(df['zscore latest'] * 0.45 + df['zscore weekly'] * 0.55)
        
        return df
    
    def _calculate_acceleration_factor(self, df):
        """Detect momentum acceleration (second derivative)"""
        
        # Timeframe alignment score (both daily and weekly agreeing)
        df['timeframe_alignment'] = np.where(
            (np.sign(df['osc latest']) == np.sign(df['osc weekly'])) &
            (np.sign(df['9ema osc latest']) == np.sign(df['9ema osc weekly'])),
            1.5,  # Strong alignment
            np.where(
                np.sign(df['osc latest']) == np.sign(df['osc weekly']),
                1.2,  # Moderate alignment
                1.0   # No alignment
            )
        )
        
        # EMA crossover momentum (bullish when 9 > 21)
        df['ema_crossover_strength'] = np.where(
            (df['9ema osc latest'] > df['21ema osc latest']) &
            (df['9ema osc weekly'] > df['21ema osc weekly']),
            1.4,  # Strong bullish
            np.where(
                (df['9ema osc latest'] > df['21ema osc latest']),
                1.2,  # Moderate bullish
                0.8   # Bearish
            )
        )
        
        # Acceleration score
        df['acceleration'] = df['timeframe_alignment'] * df['ema_crossover_strength']
        
        return df
    
    def _calculate_volatility_adjustment(self, df):
        """Adjust momentum for volatility (reward low-vol momentum)"""
        
        # Calculate normalized volatility
        df['volatility'] = (
            df['dev20 latest'] / df['price'] * 0.6 +
            df['dev20 weekly'] / df['price'] * 0.4
        )
        
        # Volatility-adjusted momentum (prefer low-vol high-momentum)
        # Sharpe-style ratio: momentum per unit of volatility
        epsilon = 1e-6
        df['vol_adj_factor'] = np.where(
            df['volatility'] < 0.015,
            1.3,  # Low volatility boost
            np.where(
                df['volatility'] < 0.025,
                1.0,  # Normal volatility
                np.maximum(0.7, 1 - (df['volatility'] - 0.025) * 10)  # High vol penalty
            )
        )
        
        return df
    
    def _calculate_mean_reversion_overlay(self, df):
        """Add mean reversion signal for extreme oversold in strong momentum"""
        
        # Identify extreme oversold conditions with potential momentum reversal
        df['mean_reversion_boost'] = np.where(
            (df['zscore latest'] < -2.0) &
            (df['zscore weekly'] < -1.8) &
            (df['rsi latest'] < 35) &
            (df['osc latest'] < -60) &
            (df['9ema osc latest'] > df['21ema osc latest']),  # But showing turn
            1.5,  # Strong reversal setup
            np.where(
                (df['zscore latest'] < -1.5) &
                (df['rsi latest'] < 40) &
                (df['9ema osc latest'] > df['21ema osc latest']),
                1.2,  # Moderate reversal setup
                1.0
            )
        )
        
        return df
    
    def _calculate_composite_momentum(self, df):
        """Combine all momentum factors with regime-aware weighting"""
        
        regime_weights = df['regime_factor'].iloc[0] if len(df) else 1.0
        
        # Normalize individual scores to 0-1 range for combining
        def normalize_score(series):
            min_val, max_val = series.min(), series.max()
            if max_val == min_val:
                return pd.Series([0.5] * len(series), index=series.index)
            return (series - min_val) / (max_val - min_val)
        
        df['norm_price_mom'] = normalize_score(df['price_mom_score'])
        df['norm_osc_mom'] = normalize_score(df['osc_momentum'])
        df['norm_ema_slope'] = normalize_score(df['ema_slope'])
        df['norm_rsi_mom'] = normalize_score(df['rsi_momentum'])
        df['norm_zscore_mom'] = normalize_score(df['zscore_momentum'])
        
        # Weighted composite (adjust weights based on regime)
        df['raw_momentum_score'] = (
            df['norm_price_mom'] * 0.25 +
            df['norm_osc_mom'] * 0.25 +
            df['norm_ema_slope'] * 0.20 +
            df['norm_rsi_mom'] * 0.15 +
            df['norm_zscore_mom'] * 0.15
        )
        
        # Apply multipliers
        df['final_momentum_score'] = (
            df['raw_momentum_score'] *
            df['acceleration'] *
            df['vol_adj_factor'] *
            df['mean_reversion_boost'] *
            regime_weights
        )
        
        return df

# =====================================
# MOM_v2 Strategy: Statistical Arbitrage Momentum
# =====================================

class MOM2Strategy(BaseStrategy):
    """
    MOM_v2: Statistical Arbitrage with Momentum Clustering
    
    Core Philosophy:
    - Uses statistical co-movement and divergence detection
    - Implements momentum factor decomposition
    - Applies pair-wise momentum correlation
    - Uses ensemble learning principles for signal aggregation
    
    Key Features:
    1. Z-score normalized momentum across all stocks
    2. Cluster-based relative momentum
    3. Multi-horizon momentum consistency scoring
    4. Statistical edge detection (momentum vs. mean reversion)
    5. Dynamic factor exposure management
    """
    
    def generate_portfolio(self, df: pd.DataFrame, sip_amount: float = 100000.0) -> pd.DataFrame:
        required_columns = [
            'symbol', 'price', 'rsi latest', 'rsi weekly', 'osc latest', 'osc weekly',
            '9ema osc latest', '9ema osc weekly', '21ema osc latest', '21ema osc weekly',
            'zscore latest', 'zscore weekly', 'ma90 latest', 'ma200 latest',
            'ma90 weekly', 'ma200 weekly', 'dev20 latest', 'dev20 weekly',
            'ma20 latest', 'ma20 weekly'
        ]
        df = self._clean_data(df, required_columns)
        
        df = self._calculate_statistical_factors(df)
        df = self._calculate_momentum_persistence(df)
        df = self._calculate_relative_momentum(df)
        df = self._detect_momentum_clusters(df)
        df = self._calculate_edge_score(df)
        df = self._construct_optimal_portfolio(df)
        
        # final_composite_score mixes cross-sectional z-scores with positive multipliers,
        # so it can go negative; dividing by its sum would hand those names negative
        # weights that the allocator then silently floors.
        df['weightage'] = scores_to_weights(df['final_composite_score'].to_numpy())

        return self._allocate_portfolio(df, sip_amount)
    
    def _calculate_statistical_factors(self, df):
        """Calculate cross-sectional statistical factors"""
        
        # Factor 1: Cross-sectional RSI z-score
        df['rsi_zscore'] = (df['rsi latest'] - df['rsi latest'].mean()) / (df['rsi latest'].std() + 1e-6)
        
        # Factor 2: Cross-sectional Oscillator z-score
        df['osc_zscore'] = (df['osc latest'] - df['osc latest'].mean()) / (df['osc latest'].std() + 1e-6)
        
        # Factor 3: Price momentum z-score (relative to MA)
        df['price_ma_ratio'] = df['price'] / df['ma90 latest']
        df['price_mom_zscore'] = (df['price_ma_ratio'] - df['price_ma_ratio'].mean()) / (df['price_ma_ratio'].std() + 1e-6)
        
        # Factor 4: Volatility-adjusted returns z-score
        df['vol_adj_ret'] = (df['price'] / df['ma20 latest'] - 1) / (df['dev20 latest'] / df['price'] + 1e-6)
        df['vol_adj_ret_zscore'] = (df['vol_adj_ret'] - df['vol_adj_ret'].mean()) / (df['vol_adj_ret'].std() + 1e-6)
        
        # Factor 5: Time-series z-score momentum
        # Using the existing z-scores as momentum indicators
        df['ts_mom_score'] = -(df['zscore latest'] * 0.6 + df['zscore weekly'] * 0.4)  # Negative because low z-score = momentum opportunity
        
        return df
    
    def _calculate_momentum_persistence(self, df):
        """Calculate momentum consistency across timeframes"""
        
        # Consistency score: how aligned are different timeframes?
        df['daily_weekly_consistency'] = np.where(
            (np.sign(df['osc latest']) == np.sign(df['osc weekly'])) &
            (np.abs(df['osc latest'] - df['osc weekly']) < 30),
            2.0,  # High consistency
            np.where(
                np.sign(df['osc latest']) == np.sign(df['osc weekly']),
                1.5,  # Moderate consistency
                0.8   # Low consistency (potential reversal)
            )
        )
        
        # EMA trend persistence
        df['ema_trend_strength'] = np.where(
            (df['9ema osc latest'] > df['21ema osc latest']) &
            (df['9ema osc weekly'] > df['21ema osc weekly']) &
            (df['osc latest'] < -40),  # But oversold
            2.5,  # Strong persistent downtrend with momentum building
            np.where(
                (df['9ema osc latest'] > df['21ema osc latest']) &
                (df['osc latest'] < -20),
                1.8,  # Moderate momentum build
                np.where(
                    (df['9ema osc latest'] < df['21ema osc latest']) &
                    (df['osc latest'] > 20),
                    0.5,  # Weak/bearish
                    1.0
                )
            )
        )
        
        # Multi-horizon RSI persistence
        df['rsi_persistence'] = np.where(
            (df['rsi latest'] < 35) & (df['rsi weekly'] < 40),
            1.5,  # Persistent oversold
            np.where(
                (df['rsi latest'] < 40) | (df['rsi weekly'] < 45),
                1.2,  # Moderately oversold
                np.where(
                    (df['rsi latest'] > 60) & (df['rsi weekly'] > 55),
                    0.7,  # Overbought
                    1.0
                )
            )
        )
        
        return df
    
    def _calculate_relative_momentum(self, df):
        """Calculate momentum relative to universe"""
        
        # Percentile ranking of key momentum metrics
        df['rsi_percentile'] = df['rsi latest'].rank(pct=True)
        df['osc_percentile'] = df['osc latest'].rank(pct=True)
        df['price_mom_percentile'] = df['price_ma_ratio'].rank(pct=True)
        
        # Relative momentum score (prefer bottom quintile for mean reversion)
        df['relative_momentum'] = (
            (1 - df['rsi_percentile']) * 0.30 +  # Lower RSI = better
            (1 - df['osc_percentile']) * 0.35 +  # Lower OSC = better
            df['price_mom_percentile'] * 0.35    # Higher price momentum = better (for continuation)
        )
        
        # Normalize to 0-2 range
        df['relative_momentum'] = df['relative_momentum'] * 2
        
        return df
    
    def _detect_momentum_clusters(self, df):
        """Identify statistical momentum clusters"""
        
        # Create composite momentum signal for clustering
        df['momentum_composite'] = (
            df['osc latest'] * 0.3 +
            df['osc weekly'] * 0.3 +
            df['rsi latest'] * 0.2 +
            df['9ema osc latest'] * 0.2
        )
        
        # --- FIX START: Use numeric labels to avoid Categorical type error ---
        # Use labels=False to get integer bin identifiers (e.g., 0, 1, 2, 3, 4)
        # This creates a numeric series, preventing the TypeError during multiplication.
        try:
            bin_labels = pd.qcut(df['momentum_composite'], q=5, labels=False, duplicates='drop')
        except ValueError: # Fallback if qcut fails
            bin_labels = pd.Series(2, index=df.index) # Assign neutral middle bin

        # Map the numeric bin identifiers to the desired float weights
        weight_map = {
            0: 2.0,  # Bin 0 (Most oversold - Q1)
            1: 1.3,  # Bin 1 (Q2)
            2: 1.0,  # Bin 2 (Q3)
            3: 0.8,  # Bin 3 (Q4)
            4: 0.6   # Bin 4 (Most overbought - Q5)
        }
        df['cluster_weight'] = bin_labels.map(weight_map)
        
        # Handle any NaN values that might result from the mapping
        df['cluster_weight'] = df['cluster_weight'].fillna(1.0)
        # --- FIX END ---
        
        return df
    
    def _calculate_edge_score(self, df):
        """Calculate statistical edge score (probability of momentum continuation)"""
        
        # Edge Factor 1: Momentum + Mean Reversion combo
        df['momentum_reversion_edge'] = np.where(
            (df['zscore latest'] < -1.8) &  # Oversold
            (df['9ema osc latest'] > df['21ema osc latest']) &  # But momentum turning
            (df['osc latest'] < -50),
            2.5,  # High edge
            np.where(
                (df['zscore latest'] < -1.2) &
                (df['osc latest'] < -40),
                1.8,  # Moderate edge
                1.0
            )
        )
        
        # Edge Factor 2: Volatility regime edge
        df['vol_regime_edge'] = np.where(
            (df['dev20 latest'] / df['price'] < 0.02) &  # Low volatility
            (df['osc latest'] < -30),  # But oversold
            1.5,  # Low vol + oversold = potential breakout
            np.where(
                (df['dev20 latest'] / df['price'] > 0.04) &  # High volatility
                (df['osc latest'] < -60),  # Deep oversold
                1.3,  # High vol panic = potential reversal
                1.0
            )
        )
        
        # Edge Factor 3: Bollinger position edge
        bb_lower = df['ma20 latest'] - 2 * df['dev20 latest']
        bb_upper = df['ma20 latest'] + 2 * df['dev20 latest']
        df['bb_position'] = (df['price'] - bb_lower) / (bb_upper - bb_lower + 1e-6)
        
        df['bb_edge'] = np.where(
            (df['bb_position'] < 0.2) & (df['rsi latest'] < 40),
            1.8,  # Strong edge at lower band
            np.where(
                (df['bb_position'] < 0.4) & (df['rsi latest'] < 45),
                1.3,  # Moderate edge
                np.where(
                    df['bb_position'] > 0.8,
                    0.7,  # Weak edge at upper band
                    1.0
                )
            )
        )
        
        # Combine all edge factors
        df['total_edge_score'] = (
            df['momentum_reversion_edge'] * 0.35 +
            df['vol_regime_edge'] * 0.30 +
            df['bb_edge'] * 0.35
        )
        
        return df
    
    def _construct_optimal_portfolio(self, df):
        """Construct portfolio using ensemble scoring"""
        
        # Combine all signals into final composite
        df['final_composite_score'] = (
            df['rsi_zscore'] * -0.10 +  # Negative because low RSI is good
            df['osc_zscore'] * -0.10 +
            df['price_mom_zscore'] * 0.10 +
            df['vol_adj_ret_zscore'] * 0.10 +
            df['ts_mom_score'] * 0.15 +
            df['daily_weekly_consistency'] * 0.10 +
            df['ema_trend_strength'] * 0.10 +
            df['relative_momentum'] * 0.10 +
            df['cluster_weight'] * 0.05 +
            df['total_edge_score'] * 0.10
        )
        return df

# =====================================
# NEW: MomentumMasters Strategy
# =====================================
class MomentumMasters(BaseStrategy):
    def generate_portfolio(self, df: pd.DataFrame, sip_amount: float = 100000.0) -> pd.DataFrame:
        """
        Sophisticated High-Momentum Strategy (Trend Following).
        - Identifies stocks in a strong, established uptrend.
        - Scores based on a blend of RSI strength, positive oscillator momentum, and statistical velocity.
        - Filters out stocks not in a confirmed uptrend.
        """
        required_columns = [
            'symbol', 'price', 'rsi latest', 'rsi weekly', 'osc latest', 'osc weekly',
            '9ema osc latest', '21ema osc latest', 'zscore latest', 'ma90 latest', 'ma200 latest'
        ]
        df = self._clean_data(df, required_columns)

        # 1. Trend Conviction Multiplier (Soft Filter)
        # Instead of a hard filter, we'll assign a multiplier based on trend strength.
        conditions = [
            (df['price'] > df['ma90 latest']) & (df['ma90 latest'] > df['ma200 latest']), # Golden Cross (Ideal)
            (df['price'] > df['ma90 latest']) & (df['price'] > df['ma200 latest']),   # Strong Uptrend
            (df['price'] > df['ma200 latest']),                                       # General Uptrend
        ]
        multipliers = [1.5, 1.0, 0.5]
        df['trend_conviction'] = np.select(conditions, multipliers, default=0.1) # Penalize if below MA200

        # 2. Multi-Factor Momentum Scoring
        # RSI Strength Score: Rewards RSI above 50, indicating positive momentum.
        rsi_score = np.clip((df['rsi latest'] - 50) / 30, 0, 2.0)
        
        # Oscillator Score: Rewards positive values and accelerating momentum (9EMA > 21EMA).
        osc_score = (
            (df['osc latest'] > 20).astype(int) * 0.5 +
            (df['osc weekly'] > 0).astype(int) * 0.5 +
            (df['9ema osc latest'] > df['21ema osc latest']).astype(int) * 1.0
        )
        
        # Velocity Score: Rewards high positive Z-scores, indicating statistically significant upward moves.
        velocity_score = np.clip(df['zscore latest'], 0, 3.0)

        # 3. Composite Score Calculation with weighted factors
        df['composite_score'] = (
            (rsi_score * 0.4 +
             osc_score * 0.3 +
             velocity_score * 0.3)
            * df['trend_conviction'] # Apply the soft trend filter
        )
        
        # Ensure all stocks get a non-zero score to be fully inclusive
        df['composite_score'] = df['composite_score'] + 1e-6
        
        # Rank all stocks based on the composite score
        eligible_stocks = df.sort_values('composite_score', ascending=False).copy()

        # 5. Normalize scores to create portfolio weights
        eligible_stocks['weightage'] = scores_to_weights(eligible_stocks['composite_score'].to_numpy())
        
        return self._allocate_portfolio(eligible_stocks, sip_amount)

# =====================================
# NEW: VolatilitySurfer Strategy
# =====================================
class VolatilitySurfer(BaseStrategy):
    def generate_portfolio(self, df: pd.DataFrame, sip_amount: float = 100000.0) -> pd.DataFrame:
        """
        Sophisticated High-Momentum Strategy (Breakout & Expansion).
        - Identifies stocks breaking out of low-volatility ranges.
        - Scores based on Bollinger Band breakouts, expansion in volatility, and confirmation from oscillators.
        - Aims to capture the beginning of powerful new trends.
        """
        required_columns = [
            'symbol', 'price', 'osc latest', 'zscore latest', 
            'ma90 weekly', 'ma20 latest', 'dev20 latest'
        ]
        df = self._clean_data(df, required_columns)

        # 1. Trend Conviction Multiplier (Soft Filter)
        conditions = [
            (df['price'] > df['ma90 weekly']),   # Primary condition: above weekly MA
            (df['price'] > df['ma20 latest']),   # Secondary: above daily MA
        ]
        multipliers = [1.0, 0.5]
        df['trend_conviction'] = np.select(conditions, multipliers, default=0.1)

        # 2. Calculate Bollinger Bands to identify breakouts.
        upper_band = df['ma20 latest'] + 2 * df['dev20 latest']
        
        # Breakout Proximity Score: Rewards stocks breaking out AND those approaching a breakout.
        proximity = (df['price'] - upper_band) / (df['ma20 latest'] + 1e-6) # Normalized distance to band
        # Scores are highest for breakouts, decay for stocks further away, but still considers close ones.
        breakout_score = np.clip(1 + (proximity * 10), 0, 3.0)


        # 3. Volatility Squeeze Multiplier: Rewards breakouts from low volatility.
        # Bollinger Band Width (BBW) indicates how tight the range was.
        band_width = (2 * 2 * df['dev20 latest']) / (df['ma20 latest'] + 1e-6)
        # Give a bonus to stocks breaking out from a tight squeeze (low band width).
        squeeze_multiplier = np.select(
            [band_width < 0.05, band_width < 0.10],
            [1.5, 1.2],
            default=1.0
        )

        # 4. Confirmation Score: Ensure the breakout has underlying strength.
        # We want strong, positive oscillator and z-score values.
        osc_confirmation = np.clip(df['osc latest'] / 50, 0, 2.0)
        zscore_confirmation = np.clip(df['zscore latest'], 0, 3.0)
        confirmation_score = (osc_confirmation * 0.5 + zscore_confirmation * 0.5)

        # 5. Composite Score Calculation
        df['composite_score'] = (
            breakout_score * squeeze_multiplier * confirmation_score * df['trend_conviction']
        )
        
        # Ensure all stocks get a non-zero score to be fully inclusive
        df['composite_score'] = df['composite_score'] + 1e-6
        
        # Rank all stocks based on the composite score
        eligible_stocks = df.sort_values('composite_score', ascending=False).copy()

        # 7. Normalize scores to create portfolio weights
        eligible_stocks['weightage'] = scores_to_weights(eligible_stocks['composite_score'].to_numpy())
        
        return self._allocate_portfolio(eligible_stocks, sip_amount)

# --- Core Backtesting & Curation Engine (Optimized) ---
@st.cache_data(ttl=900, show_spinner=False)
def load_market_snapshots(symbols: Tuple[str, ...], history_days: int, period: str):
    """
    Fetch live OHLCV and build indicator snapshots. Cached for 15 minutes, keyed on the
    arguments, so the strategies, backtests and sensitivity sweeps all reuse one fetch.
    """
    frames = market_data.fetch_ohlcv(symbols, period)
    if not frames:
        return [], pd.DataFrame()
    bar = st.progress(0.0, text="Building indicator snapshots...")
    try:
        snapshots = market_data.build_snapshots(
            frames=frames, history_days=history_days,
            progress=lambda frac, text: bar.progress(frac, text=text))
    finally:
        bar.empty()
    return snapshots, market_data.coverage_report(frames)


def load_historical_data(symbols: Optional[Sequence[str]] = None,
                         history_days: int = DEFAULT_HISTORY_DAYS,
                         period: str = DEFAULT_FETCH_PERIOD) -> List[Tuple[datetime, pd.DataFrame]]:
    """
    Indicator snapshots, newest last, fetched live from Yahoo Finance.

    Keeps the name and return shape of the old CSV reader so every caller - the
    strategies, backtest.py and lookback.py - is unaffected by the change of source.
    """
    resolved = tuple(symbols) if symbols else tuple(market_data.load_symbols())
    if not resolved:
        return []
    snapshots, _ = load_market_snapshots(resolved, int(history_days), period)
    return snapshots

TIER_SIZE = 10


def tier_slices(n: int, tier_size: int = TIER_SIZE) -> List[Tuple[str, int, int]]:
    """
    Split n ranked holdings into (tier_name, start, end) blocks.

    Uses ceiling division so the last, partial block is still a tier. Floor division
    dropped the final n % tier_size holdings outright, and gave a universe of fewer than
    tier_size holdings no tiers at all, which silently excluded that strategy from the
    curated portfolio entirely.
    """
    if n <= 0 or tier_size <= 0:
        return []
    count = -(-n // tier_size)  # ceiling
    return [(f'tier_{j + 1}', j * tier_size, min((j + 1) * tier_size, n)) for j in range(count)]


def compute_portfolio_return(portfolio: pd.DataFrame, next_prices: pd.DataFrame) -> float:
    if portfolio.empty or 'value' not in portfolio.columns or portfolio['value'].sum() == 0: return 0.0
    merged = portfolio.merge(next_prices[['symbol', 'price']], on='symbol', how='inner', suffixes=('_prev', '_next'))
    if merged.empty: return 0.0
    returns = (merged['price_next'] - merged['price_prev']) / merged['price_prev']
    return np.average(returns, weights=merged['value'])

def calculate_advanced_metrics(returns_with_dates: List[Dict]) -> Tuple[Dict, float]:
    default_metrics = {'total_return': 0, 'annual_return': 0, 'volatility': 0, 'sharpe': 0, 'sortino': 0, 'max_drawdown': 0, 'calmar': 0, 'win_rate': 0, 'kelly_criterion': 0}
    if len(returns_with_dates) < 2: return default_metrics, 52

    returns_df = pd.DataFrame(returns_with_dates).sort_values('date').set_index('date')
    time_deltas = returns_df.index.to_series().diff().dt.days
    avg_period_days = time_deltas.mean()
    periods_per_year = 365.25 / avg_period_days if pd.notna(avg_period_days) and avg_period_days > 0 else 1

    returns = returns_df['return']
    total_return = (1 + returns).prod() - 1
    annual_return = (1 + total_return) ** (periods_per_year / len(returns)) - 1
    volatility = returns.std() * np.sqrt(periods_per_year)
    sharpe = annual_return / volatility if volatility != 0 else 0

    downside_returns = returns[returns < 0]
    downside_vol = downside_returns.std() * np.sqrt(periods_per_year) if not downside_returns.empty else 0
    sortino = annual_return / downside_vol if downside_vol != 0 else 0

    cumulative = (1 + returns).cumprod()
    max_drawdown = (cumulative / cumulative.expanding(min_periods=1).max() - 1).min()
    calmar = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
    win_rate = (returns > 0).mean()

    avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0
    avg_loss = abs(returns[returns < 0].mean()) if (returns < 0).any() else 0
    win_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 0
    kelly = win_rate - ((1 - win_rate) / win_loss_ratio) if win_loss_ratio > 0 else 0

    metrics = {'total_return': total_return, 'annual_return': annual_return, 'volatility': volatility, 'sharpe': sharpe, 'sortino': sortino, 'max_drawdown': max_drawdown, 'calmar': calmar, 'win_rate': win_rate, 'kelly_criterion': kelly}
    return metrics, periods_per_year

# Temperature for the Sharpe softmax. Scores are standardised first (see
# _softmax_weights), so this is in units of cross-sectional standard deviations:
# higher concentrates the blend on the leaders, lower flattens it toward equal weight.
SHARPE_SOFTMAX_BETA = 1.0


def _softmax_weights(values, beta: float = SHARPE_SOFTMAX_BETA) -> np.ndarray:
    """
    Softmax over scores, standardised first so the result does not depend on their scale.

    A plain softmax over raw annualised Sharpe is scale-sensitive in both directions.
    Where the spread is wide it collapses onto one strategy; and clipping the inputs to a
    fixed band - the previous guard here - destroys all differentiation whenever the whole
    cohort sits outside that band, which short training windows do routinely (annualising
    ~30 daily periods lifts every Sharpe into the high single digits). Standardising
    keeps the ordering and the relative gaps while bounding concentration, because z
    itself is bounded by the cohort's own shape.
    """
    v = np.asarray(values, dtype=float)
    v = np.where(np.isfinite(v), v, 0.0)
    n = v.size
    if n == 0:
        return v
    if n == 1:
        return np.ones(1)
    sd = float(v.std())
    if sd <= 1e-12:
        return np.full(n, 1.0 / n)
    z = (v - v.mean()) / sd
    exp_z = np.exp(beta * (z - z.max()))
    total = exp_z.sum()
    if total <= 0 or not np.isfinite(total):
        return np.full(n, 1.0 / n)
    return exp_z / total


def _strategy_sharpe(entry: Dict) -> float:
    """
    Sharpe for one strategy, read from either performance shape this module produces.

    `_calculate_performance_on_window` puts 'sharpe' at the top level, while
    `evaluate_historical_performance` only nests it under 'metrics'. Reading one shape
    silently scored every strategy 0 when fed the other, which flattened the blend to
    equal weight.
    """
    if not isinstance(entry, dict):
        return 0.0
    value = entry.get('sharpe') if 'sharpe' in entry else entry.get('metrics', {}).get('sharpe', 0.0)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return value if np.isfinite(value) else 0.0


def calculate_strategy_weights(performance: Dict) -> Dict[str, float]:
    strat_perf = (performance or {}).get('strategy', {}) or {}
    # 'System_Curated' is the blend's own return series, not a candidate for the blend.
    strat_names = [name for name in strat_perf if name != 'System_Curated']
    if not strat_names:
        return {}

    sharpe_values = np.array([_strategy_sharpe(strat_perf[name]) for name in strat_names],
                             dtype=float)
    weights = _softmax_weights(sharpe_values)
    return {name: float(weights[i]) for i, name in enumerate(strat_names)}

def _calculate_performance_on_window(window_data: List[Tuple[datetime, pd.DataFrame]], strategies: Dict[str, BaseStrategy], training_capital: float) -> Dict:
    performance = {name: {'returns': []} for name in strategies}
    subset_performance = {name: {} for name in strategies}
    for i in range(len(window_data) - 1):
        date, df = window_data[i]
        next_date, next_df = window_data[i+1]
        for name, strategy in strategies.items():
            try:
                portfolio = strategy.generate_portfolio(df, training_capital)
                if portfolio.empty: continue
                performance[name]['returns'].append({'return': compute_portfolio_return(portfolio, next_df), 'date': next_date})
                for tier_name, lo, hi in tier_slices(len(portfolio)):
                    if tier_name not in subset_performance[name]: subset_performance[name][tier_name] = []
                    sub_df = portfolio.iloc[lo:hi]
                    if not sub_df.empty:
                        sub_ret = compute_portfolio_return(sub_df, next_df)
                        subset_performance[name][tier_name].append({'return': sub_ret, 'date': next_date})
            except Exception as e: logging.error(f"Window Calc Error ({name}, {date}): {e}")
    final_performance = {}
    for name, perf in performance.items():
        metrics = calculate_advanced_metrics(perf['returns'])[0]
        final_performance[name] = {'metrics': metrics, 'sharpe': metrics['sharpe']}
    final_sub_performance = {name: {sub: calculate_advanced_metrics(sub_perf)[0]['sharpe'] for sub, sub_perf in data.items() if sub_perf} for name, data in subset_performance.items()}
    return {'strategy': final_performance, 'subset': final_sub_performance}

def evaluate_historical_performance(_strategies: Dict[str, BaseStrategy], historical_data: List[Tuple[datetime, pd.DataFrame]]) -> Dict:
    MIN_TRAIN_FILES = 2
    TRAINING_CAPITAL = 2500000.0  # Set to a robust value for the given universe
    if len(historical_data) < MIN_TRAIN_FILES + 1:
        st.error(f"Not enough historical data for the selected period. Need at least {MIN_TRAIN_FILES + 1} files to run a backtest.")
        return {}

    all_names = list(_strategies.keys()) + ['System_Curated']
    oos_perf = {name: {'returns': []} for name in all_names}
    weight_entropies = []
    strategy_weights_history = []
    subset_weights_history = []

    progress_bar = st.progress(0, text="Initializing backtest...")
    total_steps = len(historical_data) - MIN_TRAIN_FILES - 1

    for i in range(MIN_TRAIN_FILES, len(historical_data) - 1):
        train_window = historical_data[:i]
        test_date, test_df = historical_data[i]
        next_date, next_df = historical_data[i+1]

        progress_text = f"Processing period {i - MIN_TRAIN_FILES + 1}/{total_steps}: Training on {len(train_window)} files..."
        progress_bar.progress((i - MIN_TRAIN_FILES + 1) / total_steps, text=progress_text)
        logging.info(f"Backtest Step {i - MIN_TRAIN_FILES + 1}/{total_steps}: Training on {len(train_window)} files (until {train_window[-1][0].date()})")

        in_sample_perf = _calculate_performance_on_window(train_window, _strategies, TRAINING_CAPITAL)

        try:
            logging.info(f"  - STARTING: Curating out-of-sample portfolio for {test_date.date()}")
            curated_port, strategy_weights, subset_weights = curate_final_portfolio(_strategies, in_sample_perf, test_df, TRAINING_CAPITAL, 30, 1.0, 10.0)
            
            # Store weight history
            strategy_weights_history.append({'date': test_date, **strategy_weights})
            subset_weights_history.append({'date': test_date, **subset_weights})

            oos_perf['System_Curated']['returns'].append({'return': compute_portfolio_return(curated_port, next_df), 'date': next_date})
            logging.info(f"  - COMPLETED: Curating out-of-sample portfolio for {test_date.date()}")

            weights = curated_port['weightage_pct'] / 100
            entropy = -np.sum(weights * np.log2(weights))
            weight_entropies.append(entropy)
        except Exception as e:
            logging.error(f"OOS Curation Error ({test_date.date()}): {e}")
            oos_perf['System_Curated']['returns'].append({'return': 0, 'date': next_date})

        for name, strategy in _strategies.items():
            try:
                logging.info(f"  - STARTING: OOS portfolio for {name} on {test_date.date()}")
                portfolio = strategy.generate_portfolio(test_df, TRAINING_CAPITAL)
                oos_perf[name]['returns'].append({'return': compute_portfolio_return(portfolio, next_df), 'date': next_date})
                logging.info(f"  - COMPLETED: OOS portfolio for {name} on {test_date.date()}")
            except Exception as e:
                logging.error(f"OOS Strategy Error ({name}, {test_date.date()}): {e}")
                oos_perf[name]['returns'].append({'return': 0, 'date': next_date})

    progress_bar.empty()
    final_oos_perf = {name: {**data, 'metrics': calculate_advanced_metrics(data['returns'])[0]} for name, data in oos_perf.items()}

    if weight_entropies:
        final_oos_perf['System_Curated']['metrics']['avg_weight_entropy'] = np.mean(weight_entropies)

    full_history_subset_perf = _calculate_performance_on_window(historical_data, _strategies, TRAINING_CAPITAL)['subset']
    return {
        'strategy': final_oos_perf, 
        'subset': full_history_subset_perf,
        'strategy_weights_history': strategy_weights_history,
        'subset_weights_history': subset_weights_history
    }


def curate_final_portfolio(strategies: Dict[str, BaseStrategy], performance: Dict, current_df: pd.DataFrame, sip_amount: float, num_positions: int, min_pos_pct: float, max_pos_pct: float) -> Tuple[pd.DataFrame, Dict, Dict]:
    # `evaluate_historical_performance` returns {} when it has too little history; treat
    # that as "no information" and fall back to equal strategy weights rather than raising.
    performance = performance or {}
    strategy_weights = calculate_strategy_weights(performance)
    if not strategy_weights and strategies:
        strategy_weights = {name: 1.0 / len(strategies) for name in strategies}
    subset_weights = {}
    for name in strategies:
        sub_perfs = performance.get('subset', {}).get(name, {})
        tier_names = sorted(sub_perfs.keys())
        if not tier_names:
            subset_weights[name] = {}
            continue

        tier_sharpes = np.array(
            [sub_perfs.get(tier, 1.0 - (int(tier.split('_')[1]) * 0.05)) for tier in tier_names],
            dtype=float)
        tier_w = _softmax_weights(tier_sharpes)
        subset_weights[name] = {tier: float(tier_w[i]) for i, tier in enumerate(tier_names)}

    aggregated_holdings = {}
    for name, strategy in strategies.items():
        port = strategy.generate_portfolio(current_df, sip_amount)
        if port.empty: continue
        tiers = tier_slices(len(port))
        if not tiers: continue
        # Skipping tiers with no recorded history meant that whenever subset history was
        # missing - too little data, a short lookback, a universe under one tier - every
        # tier was skipped, the portfolio came back empty and the system quietly refused
        # to trade. Treat a missing tier as uninformative and weight the tiers equally.
        name_tier_weights = subset_weights.get(name) or {}
        default_tier_weight = 1.0 / len(tiers)
        for tier_name, lo, hi in tiers:
            sub_df = port.iloc[lo:hi]
            tier_weight = name_tier_weights.get(tier_name, default_tier_weight)
            for _, row in sub_df.iterrows():
                symbol, price, weight_pct = row['symbol'], row['price'], row['weightage_pct']
                final_weight = (weight_pct / 100) * tier_weight * strategy_weights.get(name, 0)
                if symbol in aggregated_holdings: aggregated_holdings[symbol]['weight'] += final_weight
                else: aggregated_holdings[symbol] = {'price': price, 'weight': final_weight}
    if not aggregated_holdings: 
        return pd.DataFrame(), {}, {} # Return empty objects if no holdings
        
    final_port = pd.DataFrame([{'symbol': s, **d} for s, d in aggregated_holdings.items()]).sort_values('weight', ascending=False).head(num_positions)
    final_port = final_port[pd.to_numeric(final_port['price'], errors='coerce').notna()]
    final_port = final_port[final_port['price'] > 0]
    if final_port.empty:
        return pd.DataFrame(), strategy_weights, subset_weights

    # Clipping and then re-normalising to 100% puts the capped names back above the cap,
    # so the stated min/max were never actually enforced here. Solve for the limits instead.
    final_port['weightage_pct'] = BaseStrategy._enforce_weight_limits(
        final_port['weight'].to_numpy(dtype=float),
        min_pos_pct / 100.0, max_pos_pct / 100.0) * 100
    final_port['units'] = np.floor((sip_amount * final_port['weightage_pct'] / 100) / final_port['price'])
    final_port['value'] = final_port['units'] * final_port['price']
    
    final_port_df = final_port.sort_values('weightage_pct', ascending=False).reset_index(drop=True)
    return final_port_df, strategy_weights, subset_weights

# --- NEW: Production-Grade Market Regime Detection System (v2 - Corrected Logic) ---
class MarketRegimeDetectorV2:
    """
    Institutional-grade market regime detection (v2) with corrected scoring and
    classification logic.
    """
    
    def __init__(self):
        # --- GRANULARITY V3: Increased sensitivity to reduce "CHOP" classification. ---
        self.regime_thresholds = {
            'CRISIS': {'score': -1.0, 'confidence': 0.85},
            'BEAR': {'score': -0.5, 'confidence': 0.75},
            'WEAK_BEAR': {'score': -0.1, 'confidence': 0.65},
            'CHOP': {'score': 0.1, 'confidence': 0.60},
            'WEAK_BULL': {'score': 0.5, 'confidence': 0.65},
            'BULL': {'score': 1.0, 'confidence': 0.75},
            'STRONG_BULL': {'score': 1.5, 'confidence': 0.85},
        }
    
    def detect_regime(self, historical_data: list) -> Tuple[str, str, float, Dict]:
        if len(historical_data) < 10:
            return "INSUFFICIENT_DATA", "🐂 Bull Market Mix", 0.3, {}
        
        analysis_window = historical_data[-10:]
        latest_date, latest_df = analysis_window[-1]
        
        metrics = {
            'momentum': self._analyze_momentum_regime(analysis_window),
            'trend': self._analyze_trend_quality(analysis_window),
            'breadth': self._analyze_market_breadth(latest_df),
            'volatility': self._analyze_volatility_regime(analysis_window),
            'extremes': self._analyze_statistical_extremes(latest_df),
            'correlation': self._analyze_correlation_regime(latest_df),
            'velocity': self._analyze_velocity(analysis_window)
        }
        
        regime_score = self._calculate_composite_score(metrics)
        regime_name, confidence = self._classify_regime(regime_score, metrics)
        mix_name = self._map_regime_to_mix(regime_name)
        explanation = self._generate_explanation(regime_name, confidence, metrics, regime_score)
        
        return regime_name, mix_name, confidence, {
            'score': regime_score,
            'metrics': metrics,
            'explanation': explanation,
            'analysis_date': latest_date.strftime('%Y-%m-%d')
        }

    def _analyze_momentum_regime(self, window: list) -> Dict:
        """Track momentum evolution over time"""
        rsi_values = [df['rsi latest'].mean() for _, df in window]
        osc_values = [df['osc latest'].mean() for _, df in window]
        
        current_rsi = rsi_values[-1]
        rsi_trend = np.polyfit(range(len(rsi_values)), rsi_values, 1)[0]
        current_osc = osc_values[-1]
        osc_trend = np.polyfit(range(len(osc_values)), osc_values, 1)[0]
        
        if current_rsi > 65 and rsi_trend > 0.5:
            strength, score = 'STRONG_BULLISH', 2.0
        elif current_rsi > 55 and rsi_trend >= 0:
            strength, score = 'BULLISH', 1.0
        elif current_rsi < 35 and rsi_trend < -0.5:
            strength, score = 'STRONG_BEARISH', -2.0
        elif current_rsi < 45 and rsi_trend <= 0:
            strength, score = 'BEARISH', -1.0
        else:
            strength, score = 'NEUTRAL', 0.0
            
        return {'strength': strength, 'score': score, 'current_rsi': current_rsi, 'rsi_trend': rsi_trend, 'current_osc': current_osc, 'osc_trend': osc_trend}

    def _analyze_trend_quality(self, window: list) -> Dict:
        """Assess trend quality and persistence"""
        above_ma200_pct = [(df['price'] > df['ma200 latest']).mean() for _, df in window]
        ma_alignment = [(df['ma90 latest'] > df['ma200 latest']).mean() for _, df in window]
        
        current_above_200 = above_ma200_pct[-1]
        current_alignment = ma_alignment[-1]
        trend_consistency = np.polyfit(range(len(above_ma200_pct)), above_ma200_pct, 1)[0]
        
        if current_above_200 > 0.75 and current_alignment > 0.70 and trend_consistency >= 0:
            quality, score = 'STRONG_UPTREND', 2.0
        elif current_above_200 > 0.60 and current_alignment > 0.55:
            quality, score = 'UPTREND', 1.0
        elif current_above_200 < 0.30 and current_alignment < 0.30 and trend_consistency < 0:
            quality, score = 'STRONG_DOWNTREND', -2.0
        elif current_above_200 < 0.45 and current_alignment < 0.45:
            quality, score = 'DOWNTREND', -1.0
        else:
            quality, score = 'TRENDLESS', 0.0
            
        return {'quality': quality, 'score': score, 'above_200dma': current_above_200, 'ma_alignment': current_alignment, 'trend_consistency': trend_consistency}

    def _analyze_market_breadth(self, df: pd.DataFrame) -> Dict:
        """Analyze participation and breadth indicators"""
        rsi_bullish = (df['rsi latest'] > 50).mean()
        osc_positive = (df['osc latest'] > 0).mean()
        rsi_weak = (df['rsi latest'] < 40).mean()
        osc_oversold = (df['osc latest'] < -50).mean()
        divergence = abs(rsi_bullish - osc_positive)
        
        if rsi_bullish > 0.70 and osc_positive > 0.60 and divergence < 0.15:
            quality, score = 'STRONG_BROAD', 2.0
        elif rsi_bullish > 0.55 and osc_positive > 0.45:
            quality, score = 'HEALTHY', 1.0
        elif rsi_weak > 0.60 and osc_oversold > 0.50:
            quality, score = 'CAPITULATION', -2.0
        elif rsi_weak > 0.45 and osc_oversold > 0.35:
            quality, score = 'WEAK', -1.0
        elif divergence > 0.25:
            quality, score = 'DIVERGENT', -0.5
        else:
            quality, score = 'MIXED', 0.0
            
        return {'quality': quality, 'score': score, 'rsi_bullish_pct': rsi_bullish, 'osc_positive_pct': osc_positive, 'divergence': divergence}

    def _analyze_volatility_regime(self, window: list) -> Dict:
        """Classify volatility regime and its implications"""
        bb_widths = [((4 * df['dev20 latest']) / (df['ma20 latest'] + 1e-6)).mean() for _, df in window]
        current_bbw = bb_widths[-1]
        vol_trend = np.polyfit(range(len(bb_widths)), bb_widths, 1)[0]
        
        # --- GRANULARITY V3: Panic is now a bearish signal ---
        if current_bbw < 0.08 and vol_trend < 0:
            regime, score = 'SQUEEZE', 0.5  # Slightly positive, anticipates breakout
        elif current_bbw > 0.15 and vol_trend > 0:
            regime, score = 'PANIC', -1.0  # Bearish signal
        elif current_bbw > 0.12:
            regime, score = 'ELEVATED', -0.5
        else:
            regime, score = 'NORMAL', 0.0
            
        return {'regime': regime, 'score': score, 'current_bbw': current_bbw, 'vol_trend': vol_trend}

    def _analyze_statistical_extremes(self, df: pd.DataFrame) -> Dict:
        """Detect statistical extreme conditions"""
        extreme_oversold = (df['zscore latest'] < -2.0).mean()
        extreme_overbought = (df['zscore latest'] > 2.0).mean()
        
        # --- FIX: Inverted scoring logic ---
        if extreme_oversold > 0.40:
            extreme_type, score = 'DEEPLY_OVERSOLD', 1.5  # Contrarian BULLISH signal
        elif extreme_overbought > 0.40:
            extreme_type, score = 'DEEPLY_OVERBOUGHT', -1.5 # Contrarian BEARISH signal
        elif extreme_oversold > 0.20:
            extreme_type, score = 'OVERSOLD', 0.75
        elif extreme_overbought > 0.20:
            extreme_type, score = 'OVERBOUGHT', -0.75
        else:
            extreme_type, score = 'NORMAL', 0.0
            
        return {'type': extreme_type, 'score': score, 'zscore_extreme_oversold_pct': extreme_oversold, 'zscore_extreme_overbought_pct': extreme_overbought}

    def _analyze_correlation_regime(self, df: pd.DataFrame) -> Dict:
        """Analyze cross-sectional correlation (systemic risk)"""
        avg_std = (df['rsi latest'].std() / 100 + df['osc latest'].std() / 100 + df['zscore latest'].std() / 5) / 3
        
        if avg_std < 0.15:
            regime, score = 'HIGH_CORRELATION', -0.5  # Risk-off
        elif avg_std > 0.30:
            regime, score = 'LOW_CORRELATION', 0.5   # Risk-on, stock picking
        else:
            regime, score = 'NORMAL', 0.0
            
        return {'regime': regime, 'score': score, 'dispersion': avg_std}

    def _analyze_velocity(self, window: list) -> Dict:
        """Measure rate of change in key metrics"""
        if len(window) < 5: return {'acceleration': 'UNKNOWN', 'score': 0.0}
        
        recent_rsis = [w[1]['rsi latest'].mean() for w in window[-5:]]
        rsi_changes = np.diff(recent_rsis)
        avg_velocity = np.mean(rsi_changes)
        acceleration = rsi_changes[-1] - rsi_changes[0]
        
        if avg_velocity > 2 and acceleration > 0:
            velocity, score = 'ACCELERATING_UP', 1.0
        elif avg_velocity > 1:
            velocity, score = 'RISING', 0.5
        elif avg_velocity < -2 and acceleration < 0:
            velocity, score = 'ACCELERATING_DOWN', -1.0
        elif avg_velocity < -1:
            velocity, score = 'FALLING', -0.5
        else:
            velocity, score = 'STABLE', 0.0
            
        return {'acceleration': velocity, 'score': score, 'avg_velocity': avg_velocity}

    def _calculate_composite_score(self, metrics: Dict) -> float:
        # --- GRANULARITY V3: Increased weight on momentum and velocity, removed correlation ---
        weights = { 'momentum': 0.30, 'trend': 0.25, 'breadth': 0.15, 'volatility': 0.05, 'extremes': 0.10, 'correlation': 0.0, 'velocity': 0.15 }
        return sum(metrics[factor]['score'] * weight for factor, weight in weights.items())
    
    def _classify_regime(self, score: float, metrics: Dict) -> Tuple[str, float]:
        """Map composite score to regime with confidence"""
        if metrics['volatility']['regime'] == 'PANIC' and score < -0.5 and metrics['breadth']['quality'] == 'CAPITULATION':
            return 'CRISIS', 0.90
            
        # Each threshold is the UPPER bound of its band: CRISIS <= -1.0, BEAR (-1.0, -0.5],
        # WEAK_BEAR (-0.5, -0.1], CHOP (-0.1, 0.1], WEAK_BULL (0.1, 0.5], BULL (0.5, 1.0],
        # STRONG_BULL above that. Walking the bands downwards instead treated them as lower
        # bounds, which shifted every label one band bearish: a neutral score of 0.0 came
        # out as WEAK_BEAR and CRISIS fired at -0.5, so the wrong mix was selected.
        sorted_thresholds = sorted(self.regime_thresholds.items(), key=lambda item: item[1]['score'])

        for regime, threshold in sorted_thresholds:
            if score <= threshold['score']:
                # Downgrade confidence if breadth is divergent
                confidence = threshold['confidence'] * 0.75 if metrics['breadth']['quality'] == 'DIVERGENT' else threshold['confidence']
                return regime, confidence

        strongest = sorted_thresholds[-1]
        confidence = strongest[1]['confidence'] * 0.75 if metrics['breadth']['quality'] == 'DIVERGENT' else strongest[1]['confidence']
        return strongest[0], confidence  # above the top band: most bullish regime
    
    def _map_regime_to_mix(self, regime: str) -> str:
        mapping = {
            'STRONG_BULL': '🐂 Bull Market Mix', 'BULL': '🐂 Bull Market Mix',
            'WEAK_BULL': '📊 Chop/Consolidate Mix', 'CHOP': '📊 Chop/Consolidate Mix',
            'WEAK_BEAR': '📊 Chop/Consolidate Mix', 'BEAR': '🐻 Bear Market Mix',
            'CRISIS': '🐻 Bear Market Mix'
        }
        return mapping.get(regime, '📊 Chop/Consolidate Mix')
    
    def _generate_explanation(self, regime: str, confidence: float, metrics: Dict, score: float) -> str:
        lines = [f"**Detected Regime:** {regime} (Score: {score:.2f}, Confidence: {confidence:.0%})", ""]
        rationales = {
            'STRONG_BULL': "Strong upward momentum with broad participation. Favor momentum strategies.",
            'BULL': "Positive trend with healthy breadth. Conditions support growth strategies.",
            'WEAK_BULL': "Uptrend showing signs of fatigue or divergence. Rotate to defensive positions.",
            'CHOP': "No clear directional bias. Favors mean reversion and relative value strategies.",
            'WEAK_BEAR': "Downtrend developing. Begin defensive positioning.",
            'BEAR': "Established downtrend with weak breadth. Favor defensive strategies.",
            'CRISIS': "Severe market stress. Focus on capital preservation and oversold opportunities."
        }
        lines.append(f"**Rationale:** {rationales.get(regime, 'Market conditions unclear.')}")
        if metrics['breadth']['quality'] == 'DIVERGENT':
            lines.append("⚠️ **Warning:** Breadth divergence detected - narrow leadership may not be sustainable.")
        lines.append("\n**Key Factors:**")
        lines.append(f"• **Momentum:** {metrics['momentum']['strength']} (RSI: {metrics['momentum']['current_rsi']:.1f})")
        lines.append(f"• **Trend:** {metrics['trend']['quality']} ({metrics['trend']['above_200dma']:.0%} > 200DMA)")
        lines.append(f"• **Breadth:** {metrics['breadth']['quality']} ({metrics['breadth']['rsi_bullish_pct']:.0%} bullish)")
        lines.append(f"• **Volatility:** {metrics['volatility']['regime']} (BBW: {metrics['volatility']['current_bbw']:.3f})")
        if metrics['extremes']['type'] != 'NORMAL':
            lines.append(f"• **Extremes:** {metrics['extremes']['type']} detected")
        return "\n".join(lines)

def get_market_mix_suggestion_v3(historical_data: list) -> Tuple[str, str, float, Dict]:
    detector = MarketRegimeDetectorV2()
    if len(historical_data) < 10:
        return (
            "🐂 Bull Market Mix",
            "⚠️ Insufficient historical data (< 10 periods). Defaulting to Bull Mix.",
            0.30, {}
        )
    regime_name, mix_name, confidence, details = detector.detect_regime(historical_data)
    return mix_name, details['explanation'], confidence, details

# --- UI & Visualization Functions ---
def plot_weight_evolution(weight_history: List[Dict], title: str, y_axis_title: str):
    """Generic function to plot weight evolution over time."""
    if not weight_history:
        st.warning(f"No data available for {title}.")
        return

    df = pd.DataFrame(weight_history)
    if 'date' not in df.columns: return

    id_vars = ['date']
    value_vars = [col for col in df.columns if col not in id_vars]
    df_melted = df.melt(id_vars=id_vars, value_vars=value_vars, var_name='Category', value_name='Weight')

    fig = px.area(df_melted, x='date', y='Weight', color='Category', title=title,
                  labels={'Weight': y_axis_title, 'date': 'Date', 'Category': 'Category'})
    fig.update_layout(template='plotly_dark', yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

def display_performance_metrics(performance: Dict):
    """
    Renders the full performance dashboard for the backtest results.
    This includes cumulative metrics, equity curve, risk metrics, and advanced analytics.
    """
    if not performance:
        st.warning("Performance data not available. Please run an analysis.")
        return

    st.header("Out-of-Sample Performance Analysis")

    # Section for key cumulative performance indicators
    st.subheader("Cumulative Performance")
    curated_metrics = performance.get('strategy', {}).get('System_Curated', {}).get('metrics', {})

    # Display metrics in 5 columns for better layout
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Annual Return", f"{curated_metrics.get('annual_return', 0):.2%}",
                help="The geometric average return on an annualized basis. Higher is better.")
    col2.metric("Total Return", f"{curated_metrics.get('total_return', 0):.2%}",
                help="The total compounded return over the entire backtest period. Higher is better.")
    col3.metric("Sharpe Ratio", f"{curated_metrics.get('sharpe', 0):.2f}",
                help="Measures return per unit of total risk (volatility). Good > 1, Excellent > 2.")
    col4.metric("Calmar Ratio", f"{curated_metrics.get('calmar', 0):.2f}",
                help="Annualized return divided by the max drawdown. Good > 1, Excellent > 3.")
    col5.metric("Win Rate", f"{curated_metrics.get('win_rate', 0):.2%}",
                help="The percentage of periods with a positive return. Good > 50%.")

    # Section for Risk and other System-level metrics
    st.subheader("Risk & System Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Annual Volatility", f"{curated_metrics.get('volatility', 0):.2%}",
                help="The annualized standard deviation of returns (risk). Lower is better.")
    col2.metric("Max Drawdown", f"{curated_metrics.get('max_drawdown', 0):.2%}",
                help="The largest peak-to-trough decline in value. Closer to 0 is better.")
    col3.metric("Sortino Ratio", f"{curated_metrics.get('sortino', 0):.2f}",
                help="Measures return per unit of downside risk. Good > 1, Excellent > 2.")
    col4.metric("Kelly Criterion", f"{curated_metrics.get('kelly_criterion', 0):.2%}",
                help="Theoretical optimal fraction of capital to allocate. Prone to estimation error; use with caution.")
    st.metric("Average Weight Entropy", f"{curated_metrics.get('avg_weight_entropy', 0):.3f}",
              help="Measures portfolio diversification. Higher values indicate a more diversified, less concentrated portfolio.")

    st.markdown("---")

    # Section for the Equity Curve visualization
    st.subheader("Growth of Investment (Equity Curve)")
    equity_curves = []
    for name, perf in performance.get('strategy', {}).items():
        if perf.get('returns'):
            df = pd.DataFrame(perf['returns']).sort_values('date')
            df['equity'] = (1 + df['return']).cumprod() # Calculate cumulative growth
            df['strategy'] = name
            equity_curves.append(df)

    if equity_curves:
        full_equity_df = pd.concat(equity_curves)
        fig_equity = px.line(full_equity_df, x='date', y='equity', color='strategy',
                             title="Growth of ₹1 Investment Over Time",
                             labels={'equity': 'Growth of ₹1', 'date': 'Date', 'strategy': 'Strategy'})
        fig_equity.update_layout(template='plotly_dark', legend_title_text='Strategy')
        st.plotly_chart(fig_equity, use_container_width=True)

    # --- NEW: Strategy Weight Evolution Chart ---
    plot_weight_evolution(
        performance.get('strategy_weights_history', []),
        title="Strategy Weight Evolution Over Time",
        y_axis_title="Strategy Weight"
    )

    # Section for the Rolling Sharpe Ratio analysis
    st.subheader("Rolling Sharpe Ratio (3-Period Window)")
    df_list = []
    for name, perf in performance.get('strategy', {}).items():
        if perf.get('returns'):
            df = pd.DataFrame(perf['returns']).sort_values('date')
            # Calculate rolling metrics over a 3-period window
            rolling_mean = df['return'].rolling(window=3).mean()
            rolling_std = df['return'].rolling(window=3).std()
            periods_per_year = 52 # Assuming weekly data for annualization
            df['rolling_sharpe'] = (rolling_mean / rolling_std.replace(0, np.nan)) * np.sqrt(periods_per_year)
            df['strategy'] = name
            df_list.append(df)

    if df_list:
        full_df = pd.concat(df_list)
        fig_sharpe = px.line(full_df, x='date', y='rolling_sharpe', color='strategy', title="Strategy Rolling Sharpe Ratio (3-Period)")
        fig_sharpe.update_layout(template='plotly_dark', legend_title_text='Strategy', yaxis_title="Sharpe Ratio")
        st.plotly_chart(fig_sharpe, use_container_width=True)

    # Section for the Strategy Correlation Matrix
    st.subheader("Strategy Correlation Matrix")
    returns_df = pd.DataFrame()
    for name, perf in performance.get('strategy', {}).items():
        if perf.get('returns'):
            df = pd.DataFrame(perf['returns']).set_index('date')
            returns_df[name] = df['return']

    corr_matrix = returns_df.corr()
    fig_corr = px.imshow(corr_matrix, text_auto=".2f", color_continuous_scale='Portland', aspect="auto")
    fig_corr.update_layout(title="Correlation of Strategy Returns", template='plotly_dark')
    st.plotly_chart(fig_corr, use_container_width=True)


def create_subset_heatmap(subset_perf: Dict, strategy_options: list):
    if not subset_perf: return

    heatmap_data = {}
    max_tier_num = 0
    for strat in strategy_options:
        if strat in subset_perf and subset_perf[strat]:
            tier_nums = [int(tier.split('_')[1]) for tier in subset_perf[strat].keys()]
            if tier_nums:
                max_tier_num = max(max_tier_num, max(tier_nums))

    if max_tier_num == 0:
        st.warning("No subset data available to display.", icon="⚠️")
        return

    for strat in strategy_options:
        row = [subset_perf.get(strat, {}).get(f'tier_{i+1}', np.nan) for i in range(max_tier_num)]
        heatmap_data[strat] = row

    df = pd.DataFrame(heatmap_data).transpose()
    df.columns = [f'Tier {i+1}' for i in range(df.shape[1])]

    fig = px.imshow(df, text_auto=".2f", aspect="auto",
                    color_continuous_scale='RdYlGn',
                    labels=dict(x="10-Stock Tier", y="Strategy", color="Sharpe Ratio"),
                    title="<b>Sharpe Ratio by 10-Stock Tier</b>")
    fig.update_layout(template='plotly_dark')
    st.plotly_chart(fig, use_container_width=True)

def display_subset_weight_evolution(subset_weights_history: List[Dict], strategies: List[str]):
    """Displays an interactive chart for subset weight evolution."""
    st.markdown("---")
    st.subheader("Subset Tier Weight Evolution")

    if not subset_weights_history:
        st.warning("No subset weight history available.")
        return
        
    selected_strategy = st.selectbox("Select Strategy to View Tier Weights", options=strategies)

    if selected_strategy:
        strategy_tier_history = []
        for record in subset_weights_history:
            date = record['date']
            tier_weights = record.get(selected_strategy, {})
            if tier_weights:
                row = {'date': date, **tier_weights}
                strategy_tier_history.append(row)
        
        plot_weight_evolution(
            strategy_tier_history,
            title=f"Tier Weight Evolution for {selected_strategy}",
            y_axis_title="Tier Weight"
        )


def create_conviction_heatmap(strategies, current_df):
    all_signals = []
    for name, s in strategies.items():
        port = s.generate_portfolio(current_df.copy())
        
        if port.empty:
            continue

        if 'composite_score' not in port.columns:
            port['composite_score'] = port['weightage_pct']
            
        for _, row in port.head(20).iterrows():
            all_signals.append({'symbol': row['symbol'], 'strategy': name, 'conviction': row['composite_score']})

    if not all_signals: return go.Figure()

    df = pd.DataFrame(all_signals)
    heatmap_df = df.pivot(index='symbol', columns='strategy', values='conviction').fillna(0)

    fig = px.imshow(heatmap_df, text_auto=".2f", aspect="auto",
                    color_continuous_scale='RdBu',
                    labels=dict(x="Strategy", y="Symbol", color="Conviction Score"),
                    title="<b>Strategy Conviction Scores (Top Symbols)</b>")
    fig.update_layout(template='plotly_dark', height=600)
    return fig

# =====================================================================
# Shared configuration: the single source of truth for strategy names and
# portfolio mixes. backtest.py and lookback.py import these rather than
# redefining them, which is what let the three apps drift apart.
# =====================================================================

STRATEGY_REGISTRY = {
    'PR_v1': PRStrategy, 
    'CL_v1': CL1Strategy, 
    'CL2': CL2Strategy, 
    'CL3': CL3Strategy,
    'MomentumMasters': MomentumMasters,
    'VolatilitySurfer': VolatilitySurfer,
    'MOM_v1': MOM1Strategy,
    'MOM_v2': MOM2Strategy 
}

PORTFOLIO_STYLES = {
    "⚡ Swing Trading": {
        "description": "Short-term (3-21 day) holds to capture rapid momentum and volatility.",
        "mixes": {
            "🐂 Bull Market Mix": {
                "strategies": ['CL2', 'CL3', 'VolatilitySurfer', 'PR_v1'],
                "rationale": "Counter-intuitive smooth-trend specialists. CL2/CL3 dominate bull swings (14.4-14.6% returns) by avoiding momentum whipsaw in strong trends. VolatilitySurfer provides superior risk management (Calmar 141.93). PR_v1 captures pullbacks within uptrend. MomentumMasters deliberately EXCLUDED - performs worst in bull swings (9.24% vs 14.55% for CL2) due to premature stop-outs."
            },
            
            "🐻 Bear Market Mix": {
                "strategies": ['VolatilitySurfer', 'MOM_v1', 'MomentumMasters'],
                "rationale": "Volatility-first defense with measured aggression. VolatilitySurfer dominates bear swings (-1.21% loss vs -4.71% average) through superior drawdown control (-4.61% vs -5.54% average). MOM_v1 provides 38% win rate (best in bears) through adaptive positioning. MomentumMasters limited to 20% - surprisingly resilient in bears (-2.53%) despite failing in bulls."
            },
            
            "📊 Chop/Consolidate Mix": {
                "strategies": ['VolatilitySurfer', 'MomentumMasters', 'MOM_v1'],
                "rationale": "Range masters with breakout validation. VolatilitySurfer dominates chop swings (12.53% vs 7.96% for worst) with exceptional Calmar (20.42). MomentumMasters surprisingly effective in chop (11.60%, #2) - volatility enables quick pivots. MOM_v1 stabilizes with consistent middle performance (10.59%). CL strategies completely excluded - fail in choppy conditions (bottom 4 positions consistently)."
            }
        }
    },
    
    "💰 SIP Investment": {
        "description": "Systematic long-term (3-12+ months) wealth accumulation. Focus on consistency and drawdown protection.",
        "mixes": {
            "🐂 Bull Market Mix": {
                "strategies": ['CL_v1', 'CL2', 'VolatilitySurfer', 'MOM_v1'],
                "rationale": "Regime-specific reversion: CL strategies excel. CL_v1/CL2 deliver highest returns in bull SIPs (13.12% vs 11.57% for MomentumMasters) through low-volatility trend capture. VolatilitySurfer provides best risk-adjusted returns (Calmar 13.19) despite lower absolute performance. MOM_v1 stabilizes with adaptive allocation. MomentumMasters deliberately EXCLUDED despite 65% win rate - absolute returns lag (11.57%, dead last)."
            },
            
            "🐻 Bear Market Mix": {
                "strategies": ['VolatilitySurfer', 'MomentumMasters', 'MOM_v1'],
                "rationale": "Damage control with VolatilitySurfer anchor. VolatilitySurfer loses least in bear SIPs (-4.12% vs -5.86% average) with shallowest drawdown (-6.07% vs -8.97% average). MomentumMasters at 25% for measured participation (-4.80%, #2 overall). MOM_v1 provides adaptive defense (37% win rate, highest in bears). All CL strategies excluded - catastrophic bear SIP performance (bottom 4 positions, losses -5.54% to -5.86%)."
            },
            
            "📊 Chop/Consolidate Mix": {
                "strategies": ['VolatilitySurfer', 'MomentumMasters', 'MOM_v1'],
                "rationale": "Range extraction specialists. VolatilitySurfer dominates chop SIPs (9.95% vs 4.33% for worst) with superior Calmar (12.17). MomentumMasters surprisingly effective (#2, 8.91%) through volatility-enabled range navigation. MOM_v1 provides steady extraction (7.92%, #3). CL strategies systematically fail in chop (4.33-5.39%, bottom 4) - excluded entirely."
            }
        }
    },
    
    "🌍 All Weather": {
        "description": "Balanced, long-term (6-18 months) portfolio for all market regimes. Dynamic regime-aware allocation.",
        "mixes": {
            "🐂 Bull Market Mix": {
                "strategies": ['CL_v1', 'CL2', 'VolatilitySurfer', 'MOM_v1', 'PR_v1'],
                "rationale": "Bull-optimized multi-factor ensemble. CL_v1/CL2 (combined 40%) capture smooth bull trends with highest returns (13.12% in SIP, 14.4-14.6% in Swing). VolatilitySurfer (25%) provides risk management with best Calmar ratios across bull regimes (13.19 SIP, 141.93 Swing). MOM_v1 (20%) stabilizes through adaptive factors. PR_v1 (15%) captures tactical pullbacks. MomentumMasters excluded - consistently worst in both bull SIP (11.57%, #8) and bull Swing (9.24%, #8)."
            },
            
            "🐻 Bear Market Mix": {
                "strategies": ['VolatilitySurfer', 'MOM_v1', 'MomentumMasters', 'CL_v1'],
                "rationale": "Drawdown minimization with VolatilitySurfer leadership. VolatilitySurfer (40%) anchors with best bear performance across SIP (-4.12%, #1) and Swing (-1.21%, #1) while maintaining shallowest drawdowns. MOM_v1 (25%) provides highest bear win rates (37-38%) through adaptive defensive positioning. MomentumMasters (20%) contributes measured participation - surprisingly resilient in bears. CL_v1 (15%) limited to crisis monitoring - most CL strategies fail bears (bottom 4 positions)."
            },
            
            "📊 Chop/Consolidate Mix": {
                "strategies": ['VolatilitySurfer', 'MomentumMasters', 'MOM_v1', 'MOM_v2', 'PR_v1'],
                "rationale": "Range dominance architecture. VolatilitySurfer (35%) leads with exceptional chop performance (9.95% SIP #1, 12.53% Swing #1) and Calmar ratios (12.17 SIP, 20.42 Swing). MomentumMasters (25%) surprisingly effective in chop (#2 in both SIP 8.91% and Swing 11.60%) - high volatility enables range pivots. MOM_v1 (20%) provides consistent middle ground. MOM_v2 (10%) adds statistical arbitrage. PR_v1 (10%) tactical fades. All CL strategies excluded - systematic chop failure (bottom 4 in both SIP and Swing)."
            }
        }
    }
}

def build_strategies(names=None) -> Dict[str, BaseStrategy]:
    """Instantiate strategies by registry name; all of them when `names` is None."""
    if names is None:
        names = list(STRATEGY_REGISTRY)
    missing = [n for n in names if n not in STRATEGY_REGISTRY]
    if missing:
        raise KeyError(f"Unknown strategy name(s): {missing}. "
                       f"Known: {sorted(STRATEGY_REGISTRY)}")
    return {name: STRATEGY_REGISTRY[name]() for name in names}


def _bare_mix_label(label: str) -> str:
    """'\U0001F42C Bull Market Mix' -> 'bull market mix'. Splitting on the first space instead
    would turn a label that is already bare into just its last word."""
    return re.sub(r'^[^\w]+', '', str(label)).strip().lower()


def resolve_mix(style: str, mix_name: str) -> Dict[str, BaseStrategy]:
    """
    Strategies for a (style, mix) pair, accepting mix labels with or without their emoji.

    `get_market_mix_suggestion_v3` returns labels like '\U0001F42C Bull Market Mix'; callers
    that stored bare labels used to strip the prefix by hand and silently fall back when
    the shape changed.
    """
    mixes = PORTFOLIO_STYLES[style]["mixes"]
    if mix_name in mixes:
        return build_strategies(mixes[mix_name]['strategies'])
    wanted = _bare_mix_label(mix_name)
    for label, info in mixes.items():
        if _bare_mix_label(label) == wanted:
            return build_strategies(info['strategies'])
    raise KeyError(f"Unknown mix {mix_name!r} for style {style!r}. Known: {list(mixes)}")


# --- Main Application ---
def main():
    strategies = build_strategies()

    # Data controls come first: the universe and history depth decide what gets fetched.
    with st.sidebar:
        st.markdown("# \u2699\ufe0f Configuration")
        st.markdown("### Live Market Data")
        symbols_text = st.text_area(
            "Universe (one symbol per line)",
            value="\n".join(market_data.load_symbols()),
            height=150,
            help="Yahoo Finance tickers. Indian listings need the '.NS' suffix.")
        symbols = tuple(dict.fromkeys(
            s.strip().upper() for s in symbols_text.splitlines() if s.strip()))
        history_days = st.number_input(
            "Snapshot dates to build", min_value=15, max_value=400,
            value=DEFAULT_HISTORY_DAYS, step=5,
            help="Indicators are recomputed as of each date, so this drives load time "
                 "(roughly 0.4s per date for 30 symbols). It also caps the training lookback.")
        if st.button("\U0001F504 Refresh market data", use_container_width=True,
                     help="Live data is cached for 15 minutes; this forces a refetch."):
            load_market_snapshots.clear()
            st.rerun()

    if not symbols:
        st.error("No symbols given. Add at least one Yahoo Finance ticker in the sidebar.")
        return

    all_historical_data = load_historical_data(symbols, history_days)

    if not all_historical_data:
        st.error("Could not build any snapshots from live data. Check the tickers in the "
                 "sidebar (Indian listings need the '.NS' suffix) and that Yahoo Finance "
                 "is reachable.")
        return

    with st.sidebar:
        coverage = load_market_snapshots(symbols, int(history_days), DEFAULT_FETCH_PERIOD)[1]
        if not coverage.empty:
            short = coverage[coverage['ma200 weekly'] == 'no']
            st.caption(f"{len(coverage)} symbols live \u00b7 snapshots "
                       f"{all_historical_data[0][0]:%Y-%m-%d} to {all_historical_data[-1][0]:%Y-%m-%d}")
            if not short.empty:
                st.warning(f"{len(short)} of {len(coverage)} symbols lack the ~4 years of "
                           f"history a 200-period weekly MA needs; those readings fall back "
                           f"to a median proxy.", icon="\u26a0\ufe0f")
            with st.expander("Data coverage by symbol"):
                st.dataframe(coverage, use_container_width=True, hide_index=True)

    historical_data_map = {date.strftime('%Y-%m-%d'): df for date, df in all_historical_data}
    available_dates = sorted(historical_data_map.keys(), reverse=True)

    with st.sidebar:
        st.markdown("### Analysis Configuration")
        selected_date_str = st.selectbox(
            "Select Analysis Date",
            available_dates,
            help="Choose a date from the historical data to run the portfolio curation."
        )
        
        st.markdown("### Portfolio Style Selection")

        selected_main_branch = st.selectbox(
            "1. Select Investment Style",
            options=list(PORTFOLIO_STYLES.keys()),
            help="Choose your primary investment objective (e.g., short-term trading or long-term investing)."
        )
        
        # --- NEW: Use V2 of Market Mix Suggester ---
        st.markdown("### Market Condition Mix")
        
        # Get historical data for the regime detector
        regime_detection_window = [d for d in all_historical_data if d[0] <= datetime.strptime(selected_date_str, '%Y-%m-%d')]

        if regime_detection_window:
            suggested_mix, explanation, confidence, details = get_market_mix_suggestion_v3(regime_detection_window)
            st.info(f"**Suggested Mix:** {suggested_mix.split(' ')[1]} (Confidence: {confidence:.0%})", icon="💡")
            with st.expander("View Regime Analysis Details"):
                st.markdown(explanation)

            mix_options = list(PORTFOLIO_STYLES[selected_main_branch]["mixes"].keys())
            try:
                default_mix_index = mix_options.index(suggested_mix)
            except ValueError:
                default_mix_index = 0
        else:
            default_mix_index = 0
            st.warning("Could not load data to generate a suggestion.")

        selected_mix_name = st.selectbox(
            "2. Select Market Mix",
            options=list(PORTFOLIO_STYLES[selected_main_branch]["mixes"].keys()),
            index=default_mix_index,
            help="Select the market condition. A suggestion is provided based on data analysis."
        )
        
        # Display details for the selected style
        if selected_main_branch and selected_mix_name:
            branch_info = PORTFOLIO_STYLES[selected_main_branch]
            mix_info = branch_info["mixes"][selected_mix_name]
            with st.expander("View Selection Details", expanded=True):
                st.markdown(f"**Style:** {branch_info['description']}")
                st.markdown(f"**Rationale:** *{mix_info['rationale']}*")
                st.markdown(f"**Strategies Used:** `{'`, `'.join(mix_info['strategies'])}`")

        st.markdown("### Training Data Selection")
        target_date_dt = datetime.strptime(selected_date_str, '%Y-%m-%d')
        data_before_analysis = [(d, df) for d, df in all_historical_data if d < target_date_dt]
        max_lookback = len(data_before_analysis)
        
        lookback_files = 0
        if max_lookback >= 10:
            lookback_files = st.number_input(
                "Lookback Files for Training",
                min_value=10,
                max_value=max_lookback,
                value=min(25, max_lookback),
                step=5,
                help=f"Number of historical files to use for training, prior to the analysis date. Max: {max_lookback}"
            )
        else:
            st.warning("Not enough history (<10 files) for a lookback period before the selected analysis date.")

        st.markdown("### Portfolio Parameters")
        capital = st.number_input("Capital (₹)", 1000, 100000000, 2500000, 1000, help="Total capital to allocate")
        num_positions = st.slider("Number of Positions", 5, 100, 30, 5, help="Maximum positions in the final portfolio")

        st.markdown("### Risk Management")
        st.markdown(f"**Min Position Size:** `{st.session_state.min_pos_pct:.1f}%`")
        st.markdown(f"**Max Position Size:** `{st.session_state.max_pos_pct:.1f}%`")

        if st.button("🚀 Run Analysis", use_container_width=True, type="primary"):
            
            # Determine which strategies to run based on the selected style
            style_strategies = PORTFOLIO_STYLES[selected_main_branch]["mixes"][selected_mix_name]['strategies']
            strategies_to_run = {name: strategies[name] for name in style_strategies}

            current_df = historical_data_map.get(selected_date_str)
            if current_df is None or current_df.empty:
                st.error(f"No data available for the selected date: {selected_date_str}")
            else:
                st.session_state.current_df = current_df
                st.session_state.selected_date = selected_date_str

                # --- APPLY LOOKBACK FILES FILTER ---
                training_data_window = []
                if lookback_files > 0:
                    training_data_window = data_before_analysis[-lookback_files:]
                    st.info(f"Training on {len(training_data_window)} files before {selected_date_str}.")
                else:
                    st.error("Lookback period is not set or is invalid. At least 10 files are required.")
                    return

                if not training_data_window:
                    st.error("Failed to create a training data window.")
                    return
                
                st.session_state.performance = evaluate_historical_performance(strategies_to_run, training_data_window)
                
                if st.session_state.performance:
                    st.session_state.portfolio, _, _ = curate_final_portfolio(
                        strategies_to_run,
                        st.session_state.performance,
                        st.session_state.current_df,
                        capital,
                        num_positions,
                        st.session_state.min_pos_pct,
                        st.session_state.max_pos_pct
                    )
                    st.success("✅ Analysis Complete!")

    st.title("Pragati : Quantitative Portfolio Curation System")
    # st.subheader(f"Displaying analysis for date: {st.session_state.selected_date}" if st.session_state.selected_date else "Please run an analysis")

    if st.session_state.portfolio is not None:
        total_value = st.session_state.portfolio['value'].sum()
        cash_remaining = capital - total_value

        # Using metric cards for the header stats
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"<div class='metric-card'><h4>Total Invested</h4><h2>{total_value:,.2f}</h2></div>", unsafe_allow_html=True)
        with col2:
            st.markdown(f"<div class='metric-card'><h4>Positions</h4><h2>{len(st.session_state.portfolio)}</h2></div>", unsafe_allow_html=True)
        with col3:
            st.markdown(f"<div class='metric-card'><h4>Cash Remaining</h4><h2>{cash_remaining:,.2f}</h2></div>", unsafe_allow_html=True)
        with col4:
            st.markdown(f"<div class='metric-card'><h4>Max Position</h4><h2>{st.session_state.portfolio['weightage_pct'].max():.2f}%</h2></div>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["**📈 Portfolio**", "**📊 Performance**", "**🎯 Strategy Deep Dive**"])

    with tab1:
        st.header("Curated Portfolio Holdings")
        if st.session_state.portfolio is not None:
            display_df = st.session_state.portfolio[['symbol', 'price', 'units', 'weightage_pct', 'value']]
            st.dataframe(display_df.style.format({'price': '{:,.2f}', 'value': '{:,.2f}', 'units': '{:,.2f}', 'weightage_pct': '{:.2f}%'}))
            
            # Prepare DataFrame for CSV export with specific column order
            portfolio_df = st.session_state.portfolio
            first_cols = ['symbol', 'price', 'units']
            other_cols = [col for col in portfolio_df.columns if col not in first_cols]
            new_order = first_cols + other_cols
            download_df = portfolio_df[new_order]

            csv = fix_csv_export(download_df)
            st.download_button("📥 Download Portfolio CSV", csv, f"curated_portfolio_{datetime.now().strftime('%Y%m%d')}.csv", "text/csv", use_container_width=True)
        else: st.info("👈 Run analysis from the sidebar to generate a portfolio.")

    with tab2:
        if st.session_state.performance:
            display_performance_metrics(st.session_state.performance)
        else: st.info("👈 Run analysis to view performance metrics.")

    with tab3:
        st.header("Strategy & Subset Analysis")
        if st.session_state.performance and st.session_state.current_df is not None:
            # Get the list of strategies that were actually run in the analysis
            strategies_in_performance = [k for k in st.session_state.performance.get('strategy', {}).keys() if k != 'System_Curated']

            create_subset_heatmap(st.session_state.performance.get('subset'), strategies_in_performance)
            
            display_subset_weight_evolution(
                st.session_state.performance.get('subset_weights_history', []),
                strategies_in_performance
            )

            st.markdown("---")
            st.subheader(f"Conviction Heatmap (for {st.session_state.selected_date})")
            strategies_for_heatmap = {name: strategies[name] for name in strategies_in_performance}
            heatmap_fig = create_conviction_heatmap(strategies_for_heatmap, st.session_state.current_df)
            st.plotly_chart(heatmap_fig, use_container_width=True)
        else: st.info("👈 Run analysis to view strategy details.")

if __name__ == "__main__":
    main()
