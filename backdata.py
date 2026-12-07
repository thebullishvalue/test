import streamlit as st
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import warnings
import os
import zipfile

# --- Page Configuration ---
st.set_page_config(
    page_title="Indicator Snapshot Generator",
    page_icon="📊",
    layout="wide"
)

# --- Suppress yfinance warnings for cleaner output ---
warnings.filterwarnings("ignore", category=FutureWarning)


# --- Standalone LiquidityOscillator Class ---
class LiquidityOscillator:
    """
    Calculates the 'Liquidity Oscillator' indicator.
    """
    def __init__(self, length: int = 20, impact_window: int = 3):
        if length <= 0 or impact_window <= 0:
            raise ValueError("Length and impact_window must be positive integers.")
        self.length = length
        self.impact_window = impact_window

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        required_columns = {'open', 'high', 'low', 'close', 'volume'}
        if not required_columns.issubset(data.columns):
            return pd.Series(dtype=float)

        df = data.copy()
        df['spread'] = (df['high'] + df['low']) / 2 - df['open']
        df['vol_ma'] = df['volume'].rolling(window=self.length).mean()
        safe_vol_ma = df['vol_ma'].replace(0, pd.NA)
        df['vwap_spread'] = (df['spread'] * df['volume'] / safe_vol_ma).rolling(window=self.length).mean()
        close_shifted = df['close'].shift(self.impact_window)
        df['price_impact'] = ((df['close'] - close_shifted) * df['volume'] / safe_vol_ma).rolling(window=self.length).mean()
        df['liquidity_score'] = df['vwap_spread'] - df['price_impact']
        df['source_value'] = df['close'] + df['liquidity_score']
        df['lowest_value'] = df['source_value'].rolling(window=self.length).min()
        df['highest_value'] = df['source_value'].rolling(window=self.length).max()
        range_value = df['highest_value'] - df['lowest_value']
        safe_range_value = range_value.replace(0, pd.NA)
        oscillator = 200 * (df['source_value'] - df['lowest_value']) / safe_range_value - 100
        return oscillator.rename('liquidity_oscillator')

# --- Helper & Data Fetching Functions ---
def resample_data(df, rule='W-FRI'):
    """Resamples daily OHLCV data to a different timeframe."""
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return pd.DataFrame()
    logic = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
    return df.resample(rule).apply(logic).dropna()

def calculate_rsi(data, period=14):
    """Calculates Relative Strength Index (RSI)."""
    if data.empty or 'close' not in data.columns or len(data) < period: return None
    delta = data['close'].diff(1)
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    if avg_loss.iloc[-1] == 0: return 100.0 if avg_gain.iloc[-1] > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

# --- Core Logic for Generating Snapshot Data ---
def get_snapshot_indicators(symbol_data, snapshot_date, oscillator_calculator):
    """Calculates all indicators for a single symbol based on data up to a snapshot date."""
    daily_data = symbol_data[symbol_data.index <= snapshot_date]
    if daily_data.empty: return None

    weekly_data = resample_data(daily_data, 'W-FRI')
    # Monthly data calculation removed
    
    results = {'symbol': symbol_data.name.replace('.NS', '')}
    # Monthly timeframe removed
    timeframes = {'latest': daily_data, 'weekly': weekly_data}
    
    for tf, df in timeframes.items():
        if len(df) < 2: continue
        
        osc = oscillator_calculator.calculate(df)
        if not osc.dropna().empty:
            results[f'osc {tf}'] = osc.iloc[-1]
            results[f'9ema osc {tf}'] = osc.ewm(span=9).mean().iloc[-1]
            results[f'21ema osc {tf}'] = osc.ewm(span=21).mean().iloc[-1]

            # --- CORRECTED Z-SCORE CALCULATION ---
            # Z-Score is now based on the oscillator's 20-period SMA and STD
            if len(osc.dropna()) >= 20:
                osc_sma20 = osc.rolling(window=20).mean()
                osc_std20 = osc.rolling(window=20).std()
                if osc_std20.iloc[-1] > 0:
                    results[f'zscore {tf}'] = (osc.iloc[-1] - osc_sma20.iloc[-1]) / osc_std20.iloc[-1]

        rsi_series = calculate_rsi(df)
        # --- FIX: Handle both float and Series return types from calculate_rsi ---
        if rsi_series is not None:
            if isinstance(rsi_series, pd.Series):
                if not rsi_series.dropna().empty:
                    results[f'rsi {tf}'] = rsi_series.iloc[-1]
            elif isinstance(rsi_series, (int, float)):
                results[f'rsi {tf}'] = rsi_series


        for period in [20, 90, 200]:
            if len(df) >= period:
                ma = df['close'].rolling(window=period).mean()
                std_dev = df['close'].rolling(window=period).std()
                results[f'ma{period} {tf}'] = ma.iloc[-1]
                # Old Z-score logic was here and has been removed
                if period == 20:
                    results[f'dev{period} {tf}'] = std_dev.iloc[-1]
    
    results['price'] = daily_data['close'].iloc[-1]
    if len(daily_data['close']) > 1:
        results['% change'] = daily_data['close'].pct_change().iloc[-1] * 100
    results['date'] = snapshot_date.strftime('%dth %b')
    return results

# --- Main Application UI and Logic ---
st.title("📊 Daily Indicator Snapshot Generator")

# --- Sidebar for User Inputs ---
with st.sidebar:
    st.header("1. Select Date Range")
    today = datetime.now()
    last_month = today - timedelta(days=30)
    start_date = st.date_input("Start Date", last_month)
    end_date = st.date_input("End Date", today)

    st.header("2. Enter Tickers")
    default_tickers = "SENSEXIETF.NS\nNIFTYIETF.NS\nMNC.NS\nEVINDIA.NS\nPVTBANIETF.NS"
    symbols_input = st.text_area("Enter Stock Symbols (one per line)", default_tickers, height=200)
    
    st.header("3. Generate")
    process_button = st.button("Generate Snapshots", type="primary", use_container_width=True)

# --- Main Area for Results ---
if process_button:
    if start_date > end_date:
        st.error("Error: Start date cannot be after end date.")
    elif not symbols_input.strip():
        st.error("Error: Please enter at least one stock symbol.")
    else:
        symbols_to_process = [s.strip().upper() for s in symbols_input.split('\n') if s.strip()]
        
        with st.spinner(f"Fetching historical data for {len(symbols_to_process)} symbols..."):
            
            # --- DYNAMIC LOOKBACK CALCULATION ---
            indicator_periods = [20, 90, 200]
            max_period = max(indicator_periods)
            
            # Convert weeks to days and add a 100% buffer for non-trading days to be safe.
            required_days = max_period * 7 
            lookback_days = int(required_days * 2.0) # Increased safety buffer
            
            fetch_start_date = start_date - timedelta(days=lookback_days)
            all_data = yf.download(symbols_to_process, start=fetch_start_date, end=end_date + timedelta(days=1), progress=False)
        
        if all_data.empty or all_data['Close'].dropna().empty:
            st.error("Could not download any data. Check symbols or date range.")
        else:
            all_data.columns.names = ['Indicator', 'Symbol']
            oscillator_calculator = LiquidityOscillator(length=20, impact_window=3)
            
            # Updated column order with all monthly parameters removed
            column_order = [
                'date', 'symbol', 'price', 'rsi latest', 'rsi weekly',
                '% change', 'osc latest', 'osc weekly',
                '9ema osc latest', '9ema osc weekly',
                '21ema osc latest', '21ema osc weekly',
                'zscore latest', 'zscore weekly',
                'ma20 latest', 'ma90 latest', 'ma200 latest',
                'ma20 weekly', 'ma90 weekly', 'ma200 weekly',
                'dev20 latest', 'dev20 weekly'
            ]
            
            base_dir = "data"
            reports_dir = os.path.join(base_dir, "historical")
            zip_dir = os.path.join(base_dir, "zip")

            # Write snapshots incrementally. This used to shutil.rmtree("data"), which
            # deleted every previously generated snapshot on each run, so the history the
            # other apps depend on only ever held the latest date range.
            os.makedirs(reports_dir, exist_ok=True)
            os.makedirs(zip_dir, exist_ok=True)

            st.info("Generating daily snapshots... this may take a moment.")
            progress_bar = st.progress(0)
            date_range = pd.to_datetime(pd.date_range(start=start_date, end=end_date, freq='D'))
            total_days = len(date_range)
            last_day_df = pd.DataFrame()
            written_files = []

            for i, snapshot_date in enumerate(date_range):
                if snapshot_date not in all_data.index:
                    continue

                daily_results = []
                for ticker in symbols_to_process:
                    try:
                        symbol_df = all_data.xs(ticker, level='Symbol', axis=1).copy()
                        symbol_df.columns = [col.lower() for col in symbol_df.columns]
                        
                        for col in ['open', 'high', 'low', 'close', 'volume']:
                            if col in symbol_df.columns:
                                symbol_df[col] = pd.to_numeric(symbol_df[col], errors='coerce')
                        
                        symbol_df = symbol_df.dropna(subset=['close', 'volume'])
                        symbol_df.name = ticker
                        
                        indicators = get_snapshot_indicators(symbol_df, snapshot_date, oscillator_calculator)
                        if indicators:
                            daily_results.append(indicators)
                    except pd.errors.DataError:
                        st.warning(f"⚠️ Skipping {ticker} on {snapshot_date.strftime('%Y-%m-%d')} due to a data quality error (e.g., missing volume).")
                        continue
                    except (KeyError, IndexError):
                        continue
                
                if daily_results:
                    final_df = pd.DataFrame(daily_results)
                    for col in column_order:
                        if col not in final_df.columns:
                            final_df[col] = pd.NA
                    
                    final_df = final_df[column_order]
                    last_day_df = final_df
                    filename = os.path.join(reports_dir, f"{snapshot_date.strftime('%Y-%m-%d')}.csv")
                    final_df.to_csv(filename, index=False, float_format='%.2f')
                    written_files.append(filename)
                
                progress_bar.progress((i + 1) / total_days)
            
            zip_file_name_only = f"indicator_reports_{start_date.strftime('%Y%m%d')}_to_{end_date.strftime('%Y%m%d')}.zip"
            zip_full_path = os.path.join(zip_dir, zip_file_name_only)
            
            with zipfile.ZipFile(zip_full_path, 'w') as zipf:
                for file in sorted(written_files):
                    zipf.write(file, os.path.join("historical", os.path.basename(file)))

            st.success("✅ Snapshots and Zip file generated successfully in the 'data' folder!")
            
            st.subheader(f"Data for {end_date.strftime('%Y-%m-%d')} (Last Day)")
            if not last_day_df.empty:
                st.dataframe(last_day_df[column_order].round(2))
            
            with open(zip_full_path, "rb") as fp:
                st.download_button(
                    label="⬇️ Download All Reports (.zip)",
                    data=fp,
                    file_name=zip_file_name_only,
                    mime="application/zip"
                )