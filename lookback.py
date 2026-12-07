import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.graph_objects as go
from typing import List, Tuple, Dict
import importlib.util
import sys
import os

# --- Module Loader ---
@st.cache_resource
def load_pragati_as_module():
    """
    Safely loads 'pragati.py' as a Python module by temporarily overriding
    problematic Streamlit functions during the import process. This allows
    us to access its logic without triggering UI-related errors and without
    modifying the source file.
    """
    pragati_path = "pragati.py"
    if not os.path.exists(pragati_path):
        st.error(f"Fatal Error: '{pragati_path}' not found in the current directory.")
        st.info("Please ensure 'optimizer_app.py' and 'pragati.py' are in the same folder.")
        return None

    # --- Safe Import Mechanism ---
    # Store original Streamlit functions
    original_set_page_config = st.set_page_config
    original_markdown = st.markdown

    def do_nothing(*args, **kwargs):
        """A dummy function to absorb calls we want to ignore."""
        pass

    try:
        # Temporarily replace the functions that cause issues when called at the top level
        st.set_page_config = do_nothing
        st.markdown = do_nothing

        # Now, perform the import. The calls to set_page_config and markdown
        # inside pragati.py will be harmlessly absorbed by our do_nothing function.
        spec = importlib.util.spec_from_file_location("pragati", pragati_path)
        pragati_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pragati_module)
        
        st.success("Successfully loaded 'pragati.py' module, bypassing UI conflicts.")
        return pragati_module

    except Exception as e:
        st.error(f"Fatal Error: Failed to load '{pragati_path}' as a module.")
        st.error(f"Details: {e}")
        return None

    finally:
        # CRITICAL: Restore the original functions so our optimizer app works correctly.
        st.set_page_config = original_set_page_config
        st.markdown = original_markdown


# --- Core Analysis Functions ---
def run_lookback_sensitivity_analysis(
    pragati: object,
    full_historical_data: List[Tuple[datetime, pd.DataFrame]],
    lookback_range: range,
    analysis_dates: List[str],
    performance_metric: str,
    historical_data_map: Dict[str, pd.DataFrame],
    latest_prices_df: pd.DataFrame,
    analysis_mode: str,
    # Parameters for dynamic mix selection
    portfolio_styles: Dict,
    all_strategies: Dict,
    selected_style: str,
    # Static mix for 'Target Analysis Date' mode or fallback
    static_strategies_to_test: Dict[str, any] = None
) -> pd.DataFrame:
    """
    Runs backtests for a range of lookback periods across multiple analysis dates
    and averages the results. In 'A/D Ratio' mode, it dynamically determines the
    strategy mix for each date based on its market regime.
    """
    results = []
    
    total_steps = len(lookback_range)
    if total_steps == 0:
        st.warning("Lookback range is empty. Check your min, max, and step settings.")
        return pd.DataFrame()

    progress_bar = st.progress(0, text="Initializing sensitivity analysis...")

    for i, lookback in enumerate(lookback_range):
        progress_text = f"Testing lookback {lookback} across {len(analysis_dates)} dates... ({i+1}/{total_steps})"
        progress_bar.progress((i + 1) / total_steps, text=progress_text)
        
        lookback_performances = []

        for date_idx, analysis_date_str in enumerate(analysis_dates):
            analysis_date = datetime.strptime(analysis_date_str, '%Y-%m-%d')
            data_before_analysis = [d for d in full_historical_data if d[0] < analysis_date]

            if len(data_before_analysis) < lookback:
                continue

            training_window = data_before_analysis[-lookback:]
            
            strategies_to_test = static_strategies_to_test
            # --- DYNAMIC STRATEGY SELECTION LOGIC ---
            if analysis_mode == "A/D Ratio Threshold":
                regime_detection_window = [d for d in full_historical_data if d[0] <= analysis_date]
                if regime_detection_window:
                    _, mix_name, _, _ = pragati.get_market_mix_suggestion_v3(regime_detection_window)
                    cleaned_mix_name = mix_name.split(' ', 1)[1] 
                    mix_info = portfolio_styles[selected_style]["mixes"].get(cleaned_mix_name)
                    
                    if mix_info:
                        strategies_to_test = {name: all_strategies[name] for name in mix_info['strategies']}
                    else:
                        strategies_to_test = static_strategies_to_test # Fallback to default
                else:
                    strategies_to_test = static_strategies_to_test # Fallback to default

            if strategies_to_test is None:
                # This check prevents a crash if no strategies are selected for any reason.
                continue

            # Run backtest on the training window with the correct strategy mix
            performance = pragati.evaluate_historical_performance(strategies_to_test, training_window)
            
            metric_value = 0
            if performance_metric == 'portfolio_return':
                test_df = historical_data_map.get(analysis_date_str)
                if test_df is not None and latest_prices_df is not None:
                    curated_port, _, _ = pragati.curate_final_portfolio(
                        strategies=strategies_to_test,
                        performance=performance,
                        current_df=test_df,
                        sip_amount=100000, num_positions=30, min_pos_pct=1.0, max_pos_pct=10.0
                    )
                    if not curated_port.empty:
                        metric_value = pragati.compute_portfolio_return(curated_port, latest_prices_df)
            else:
                metric_value = performance.get('strategy', {}).get('System_Curated', {}).get('metrics', {}).get(performance_metric, 0)
            
            lookback_performances.append(metric_value)

        if lookback_performances:
            average_performance = np.mean(lookback_performances)
            results.append({'lookback_period': lookback, 'performance': average_performance})

    progress_bar.empty()
    return pd.DataFrame(results)


def find_robust_region(df: pd.DataFrame) -> Tuple[int, int]:
    """
    Identifies a robust region of performance.
    Heuristic: Periods where performance is above the 75th percentile.
    """
    if df.empty or len(df) < 4:
        return 0, 0
    
    threshold = df['performance'].quantile(0.75)
    robust_periods = df[df['performance'] >= threshold]['lookback_period']
    
    return (0, 0) if robust_periods.empty else (robust_periods.min(), robust_periods.max())

# --- Plotting Function ---
def plot_sensitivity_results(results_df: pd.DataFrame, metric_name: str):
    """
    Visualizes the sensitivity analysis results with enhanced analytics.
    """
    if results_df.empty:
        st.warning("No results to plot.")
        return

    metric_label = metric_name.replace('_', ' ').capitalize()
    is_percentage = metric_name == 'portfolio_return'

    results_df['rolling_avg'] = results_df['performance'].rolling(window=3, center=True, min_periods=1).mean()
    
    fig = go.Figure()
    min_robust, max_robust = find_robust_region(results_df)

    if min_robust > 0:
        fig.add_vrect(
            x0=min_robust, x1=max_robust,
            fillcolor="green", opacity=0.2, line_width=0,
            annotation_text="Robust Region", annotation_position="top left",
        )

    fig.add_trace(go.Scatter(
        x=results_df['lookback_period'], y=results_df['performance'],
        mode='lines+markers', name=metric_label,
        line=dict(color='rgba(255, 195, 0, 0.6)'),
        hovertemplate='%{x} files<br>Performance: %{y:.2%}' if is_percentage else '%{x} files<br>Performance: %{y:.2f}'
    ))
    fig.add_trace(go.Scatter(
        x=results_df['lookback_period'], y=results_df['rolling_avg'],
        mode='lines', name='3-Period Rolling Avg',
        line=dict(color='#FFFFFF', width=3, dash='dash'),
        hovertemplate='%{x} files<br>Rolling Avg: %{y:.2%}' if is_percentage else '%{x} files<br>Rolling Avg: %{y:.2f}'
    ))

    best_lookback = results_df.loc[results_df['performance'].idxmax()]
    peak_text = f"Peak at {best_lookback['lookback_period']}<br>{best_lookback['performance']:.2%}" if is_percentage else f"Peak at {best_lookback['lookback_period']}<br>{best_lookback['performance']:.2f}"
    
    fig.add_annotation(
        x=best_lookback['lookback_period'], y=best_lookback['performance'],
        text=peak_text,
        showarrow=True, arrowhead=1, ax=-40, ay=-40, bordercolor="#FFC300", borderwidth=1, bgcolor="#1A1A1A"
    )
    
    fig.update_layout(
        title=f'Strategy Performance vs. Lookback Period ({metric_label})',
        xaxis_title='Lookback Period (Number of Training Files)',
        yaxis_title=f"Average {metric_label}",
        template='plotly_dark',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    if is_percentage:
        fig.update_yaxes(tickformat=".1%")
    
    st.plotly_chart(fig, use_container_width=True)

    peak_perf_str = f"{best_lookback['performance']:.2%}" if is_percentage else f"{best_lookback['performance']:.2f}"
    st.markdown(f"""
    #### How to Interpret This Chart
    - **Peak Performance:** The single best lookback period in the test was **{best_lookback['lookback_period']} files**, yielding an average {metric_label} of **{peak_perf_str}**.
    - **Robust Region:** The analysis suggests a stable performance region between **{min_robust} and {max_robust} files**. Lookback periods chosen from this range are less likely to be overfit and should be more reliable.
    - **Red Flags:** Be cautious if the chart shows a very sharp, narrow peak. This indicates the strategy is highly sensitive to its lookback period and may not be robust. A wider, flatter plateau (like the highlighted robust region) is a much better sign.
    """)

# --- Main Streamlit App ---
def main():
    st.set_page_config(page_title="Lookback Optimizer", layout="wide", page_icon="🔬")
    
    st.title("🔬 Pragati: Lookback Period Optimizer")
    st.markdown("A tool to find a robust training lookback period for a given strategy mix by analyzing performance sensitivity.")

    pragati = load_pragati_as_module()
    if not pragati:
        st.stop()
    
    PORTFOLIO_STYLES = {
        "⚡ Swing Trading": {
            "description": "Short-term (3-21 day) holds to capture rapid momentum and volatility.",
            "mixes": { "Bull Market Mix": { "strategies": ['MomentumMasters', 'VolatilitySurfer', 'MOM_v1', 'MOM_v2']},
                       "Bear Market Mix": { "strategies": ['PR_v1', 'CL_v1', 'MOM_v1', 'MOM_v2']},
                       "Chop/Consolidate Mix": { "strategies": ['PR_v1', 'CL2', 'MOM_v2', 'VolatilitySurfer']}
            }
        },
        "💰 SIP Investment": {
            "description": "Systematic long-term (3-12+ months) wealth accumulation.",
            "mixes": { "Bull Market Mix": { "strategies": ['CL3', 'CL2', 'MOM_v1', 'MomentumMasters']},
                       "Bear Market Mix": { "strategies": ['PR_v1', 'CL_v1', 'CL3', 'MOM_v1']},
                       "Chop/Consolidate Mix": { "strategies": ['PR_v1', 'CL3', 'CL2', 'MOM_v2']}
            }
        },
        "🌍 All Weather": {
            "description": "Balanced, long-term (6-18 months) portfolio for all market regimes.",
            "mixes": { "Bull Market Mix": { "strategies": ['CL3', 'CL2', 'MOM_v1', 'MomentumMasters', 'VolatilitySurfer']},
                       "Bear Market Mix": { "strategies": ['PR_v1', 'CL_v1', 'CL3', 'MOM_v1', 'MOM_v2']},
                       "Chop/Consolidate Mix": { "strategies": ['PR_v1', 'CL2', 'CL3', 'MOM_v1', 'MOM_v2']}
            }
        }
    }

    ALL_STRATEGIES = {
        'PR_v1': pragati.PRStrategy(), 'CL_v1': pragati.CL1Strategy(), 'CL2': pragati.CL2Strategy(), 'CL3': pragati.CL3Strategy(),
        'MomentumMasters': pragati.MomentumMasters(), 'VolatilitySurfer': pragati.VolatilitySurfer(),
        'MOM_v1': pragati.MOM1Strategy(), 'MOM_v2': pragati.MOM2Strategy()
    }

    all_historical_data = pragati.load_historical_data()
    if not all_historical_data:
        st.error("No historical data found. Please ensure data exists in the `data/historical` directory.")
        st.stop()
        
    historical_data_map = {date.strftime('%Y-%m-%d'): df for date, df in all_historical_data}
    available_dates = sorted(historical_data_map.keys(), reverse=True)

    # --- UI for Mode Selection ---
    st.sidebar.header("Analysis Configuration")
    analysis_mode = st.sidebar.radio("Select Analysis Mode", ["Target Analysis Date", "A/D Ratio Threshold"])
    
    analysis_dates = []
    static_strategies_to_test = None

    selected_style = st.sidebar.selectbox("1. Select Investment Style", options=list(PORTFOLIO_STYLES.keys()))

    if analysis_mode == "Target Analysis Date":
        analysis_date_str = st.sidebar.selectbox("Select Analysis Date", available_dates, help="The date on which to generate the portfolio.")
        analysis_dates = [analysis_date_str]
        selected_mix = st.sidebar.selectbox("2. Select Market Mix", options=list(PORTFOLIO_STYLES[selected_style]["mixes"].keys()))
        mix_info = PORTFOLIO_STYLES[selected_style]["mixes"][selected_mix]
        static_strategies_to_test = {name: ALL_STRATEGIES[name] for name in mix_info['strategies']}

    else: # A/D Ratio Threshold Mode
        st.sidebar.selectbox("2. Select Market Mix", 
                             options=["Determined Automatically"], 
                             index=0, 
                             disabled=True, 
                             help="In this mode, the market mix is detected automatically for each analysis date.")
        # --- FIX: Set a safe fallback strategy mix for A/D Ratio mode ---
        fallback_mix_info = PORTFOLIO_STYLES[selected_style]["mixes"]["Chop/Consolidate Mix"]
        static_strategies_to_test = {name: ALL_STRATEGIES[name] for name in fallback_mix_info['strategies']}

        ad_file = st.sidebar.file_uploader("Upload A/D Ratio Excel File", type=['xlsx', 'xls'])
        ad_threshold = st.sidebar.number_input("A/D Ratio Threshold", min_value=0.0, max_value=5.0, value=0.7, step=0.1, help="Find dates where A/D Ratio was BELOW this value.")
        
        if ad_file:
            try:
                ad_df = pd.read_excel(ad_file)
                if 'AD_RATIO' in ad_df.columns and 'DATE' in ad_df.columns:
                    ad_df['DATE'] = pd.to_datetime(ad_df['DATE'], format='%d-%m-%Y').dt.strftime('%Y-%m-%d')
                    target_dates_df = ad_df[ad_df['AD_RATIO'] < ad_threshold]
                    analysis_dates = sorted([date for date in target_dates_df['DATE'].tolist() if date in available_dates])
                    
                    st.sidebar.success(f"Found {len(analysis_dates)} matching dates below threshold.")
                    st.sidebar.info("Analysis will run on these dates. Dates with insufficient history for a given lookback will be skipped automatically.")
                    with st.sidebar.expander("View Selected Dates"):
                        st.dataframe(analysis_dates)
                else:
                    st.sidebar.error("Excel file must contain 'AD_RATIO' and 'DATE' columns.")
            except Exception as e:
                st.sidebar.error(f"Error processing file: {e}")

    st.sidebar.markdown("### Lookback Range")
    
    max_possible_lookback = 0
    if analysis_dates:
        lookback_potentials = [sum(1 for d, _ in all_historical_data if d < datetime.strptime(date_str, '%Y-%m-%d')) for date_str in analysis_dates]
        if lookback_potentials:
            max_possible_lookback = int(np.max(lookback_potentials))

    MIN_REQUIRED_HISTORY = 15
    run_button_disabled = max_possible_lookback < MIN_REQUIRED_HISTORY

    col1, col2, col3 = st.sidebar.columns(3)
    
    if run_button_disabled:
        st.sidebar.warning(f"Not enough historical data ({max_possible_lookback} files on average) for the selected date(s) to run analysis. Need at least {MIN_REQUIRED_HISTORY}.")
        col1.text_input("Min", "N/A", disabled=True)
        col2.text_input("Max", "N/A", disabled=True)
        col3.text_input("Step", "N/A", disabled=True)
        min_lookback, max_lookback, step = 0, 0, 0
    else:
        min_lookback_max_val = max_possible_lookback - 5
        min_lookback_default = min(20, min_lookback_max_val)
        min_lookback = col1.number_input("Min", min_value=10, max_value=min_lookback_max_val, value=min_lookback_default, step=5)
        
        max_lookback_min_val = min_lookback + 5
        max_lookback_default = min(100, max_possible_lookback)
        safe_max_lookback_default = max(max_lookback_min_val, max_lookback_default)
        max_lookback = col2.number_input("Max", min_value=max_lookback_min_val, max_value=max_possible_lookback, value=safe_max_lookback_default, step=5)
        
        step = col3.number_input("Step", 1, 50, 10)

    metric_to_optimize = st.sidebar.selectbox("Performance Metric", ['sharpe', 'calmar', 'annual_return', 'sortino', 'portfolio_return'])

    if st.sidebar.button("🚀 Run Sensitivity Analysis", use_container_width=True, type="primary", disabled=run_button_disabled):
        if not analysis_dates:
            st.error("No analysis dates selected. Please select a date or upload a valid A/D Ratio file.")
        else:
            lookback_range = range(min_lookback, max_lookback + 1, step)
            latest_prices_df = all_historical_data[-1][1] if all_historical_data else None

            with st.spinner(f"Running analysis for {len(analysis_dates)} date(s) across {len(lookback_range)} lookback periods... This may take a while."):
                results = run_lookback_sensitivity_analysis(
                    pragati=pragati,
                    full_historical_data=all_historical_data,
                    lookback_range=lookback_range,
                    analysis_dates=analysis_dates,
                    performance_metric=metric_to_optimize,
                    historical_data_map=historical_data_map,
                    latest_prices_df=latest_prices_df,
                    analysis_mode=analysis_mode,
                    portfolio_styles=PORTFOLIO_STYLES,
                    all_strategies=ALL_STRATEGIES,
                    selected_style=selected_style,
                    static_strategies_to_test=static_strategies_to_test
                )
            
            st.session_state.results = results
            st.session_state.metric_name = metric_to_optimize
            st.success("Analysis Complete!")

    if 'results' in st.session_state:
        st.header("Analysis Results")
        with st.container():
            plot_sensitivity_results(st.session_state.results, st.session_state.metric_name)
        
        with st.expander("View Raw Data"):
            st.dataframe(st.session_state.results)

if __name__ == '__main__':
    main()
