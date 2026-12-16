import os
import io
import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from concurrent.futures import ThreadPoolExecutor, as_completed
import streamlit as st

st.set_page_config(page_title="Nifty 200 / 500 Stock Screener & Forecast", layout="wide")

FALLBACK_UNIVERSE = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL",
    "ITC", "LT", "BAJFINANCE", "HINDUNILVR", "MARUTI", "SUNPHARMA", "ETERNAL",
    "M&M", "NTPC", "TITAN", "ADANIENT", "ADANIPORTS", "WIPRO", "HCLTECH",
    "ASIANPAINT", "AXISBANK", "KOTAKBANK", "ULTRACEMCO", "BAJAJFINSV", "ONGC",
    "POWERGRID", "COALINDIA", "TATASTEEL", "JSWSTEEL", "HINDALCO", "GRASIM",
    "TECHM", "DRREDDY", "CIPLA", "APOLLOHOSP", "DIVISLAB", "EICHERMOT",
    "HEROMOTOCO", "BAJAJ-AUTO", "BRITANNIA", "NESTLEIND", "TATACONSUM",
    "INDUSINDBK", "TRENT", "BEL", "HAL", "VBL", "JIOFIN", "DLF", "IRCTC",
    "POLYCAB", "PERSISTENT", "COFORGE", "KPITTECH", "E2E", "SUZLON", "IREDA",
    "RVNL", "MAZDOCK", "DIXON", "CDSL", "BSE", "MCX", "ANGELONE", "TATAPOWER",
    "SIEMENS", "ABB", "HAVELLS", "PIDILITIND", "GODREJCP", "DABUR", "TMPV"
]

@st.cache_data(ttl=604800, show_spinner=False)
def get_nifty_index_symbols(index_type):
    file_map = {
        "Nifty 500": "ind_nifty500list.csv",
        "Nifty 200": "ind_nifty200list.csv",
    }
    filename = file_map.get(index_type)
    if not filename:
        return FALLBACK_UNIVERSE

    if os.path.exists(filename):
        try:
            df = pd.read_csv(filename)
            df.columns = [c.strip() for c in df.columns]
            if "Series" in df.columns:
                df = df[df["Series"].str.strip() == "EQ"]
            syms = df["Symbol"].dropna().str.strip().tolist()
            if len(syms) >= 150:
                return syms
        except Exception:
            pass

    base_domain = "https://niftyindices.com"
    full_url = f"{base_domain}/IndexConstituent/{filename}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/csv,text/plain,*/*",
        "Referer": f"{base_domain}/",
    }
    try:
        resp = requests.get(full_url, headers=headers, timeout=15)
        if resp.status_code == 200 and "Symbol" in resp.text:
            df = pd.read_csv(io.StringIO(resp.text))
            df.columns = [c.strip() for c in df.columns]
            if "Series" in df.columns:
                df = df[df["Series"].str.strip() == "EQ"]
            syms = df["Symbol"].dropna().str.strip().tolist()
            if len(syms) >= 150:
                return syms
    except Exception:
        pass

    return FALLBACK_UNIVERSE

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = -delta.clip(upper=0).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def compute_macd(series):
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return macd, signal

def fetch_fundamentals_single(item):
    ticker_ns = item["Ticker"]
    time.sleep(0.25)
    try:
        tk = yf.Ticker(ticker_ns)
        mcap_raw = 0
        try:
            mcap_raw = getattr(tk.fast_info, "market_cap", 0) or 0
        except Exception:
            pass

        info = {}
        try:
            info = tk.info or {}
        except Exception:
            pass

        if not mcap_raw:
            mcap_raw = info.get("marketCap", 0) or 0
        mcap_cr = round(mcap_raw / 1e7, 2) if mcap_raw else None

        pe_ratio = info.get("trailingPE") or info.get("forwardPE")
        pe_ratio = round(float(pe_ratio), 2) if pe_ratio else None

        rev_growth = info.get("revenueGrowth")
        sales_growth_pct = round(float(rev_growth) * 100, 2) if rev_growth is not None else None

        earn_growth = info.get("earningsGrowth") or info.get("earningsQuarterlyGrowth")
        profit_growth_pct = round(float(earn_growth) * 100, 2) if earn_growth is not None else None

        inst_raw = info.get("heldPercentInstitutions")
        insider_raw = info.get("heldPercentInsiders")
        inst_pct = round(float(inst_raw) * 100, 2) if inst_raw is not None else None
        insider_pct = round(float(insider_raw) * 100, 2) if insider_raw is not None else None

        retail_est_pct = None
        if inst_pct is not None and insider_pct is not None:
            retail_est_pct = round(max(0.0, 100.0 - inst_pct - insider_pct), 2)

        item.update({
            "Sector": info.get("sector", "N/A"),
            "Market Cap (Cr)": mcap_cr,
            "P/E Ratio": pe_ratio,
            "TTM Sales Growth (%)": sales_growth_pct,
            "TTM Profit Growth (%)": profit_growth_pct,
            "Inst./MF Holding (%)": inst_pct,
            "Est. Retail/Public (%)": retail_est_pct,
            "ROE (%)": round(float(info["returnOnEquity"]) * 100, 2) if info.get("returnOnEquity") else None,
        })
        return item
    except Exception:
        item.update({
            "Sector": "N/A",
            "Market Cap (Cr)": None,
            "P/E Ratio": None,
            "TTM Sales Growth (%)": None,
            "TTM Profit Growth (%)": None,
            "Inst./MF Holding (%)": None,
            "Est. Retail/Public (%)": None,
            "ROE (%)": None,
        })
        return item

@st.cache_data(ttl=3600, show_spinner=False)
def scan_nifty_universe(symbols, lookback_days, min_drop_val, max_drop_val):
    progress = st.progress(0, text="Step 1/2: Batch downloading price history...")
    tickers_ns = [f"{s}.NS" for s in symbols]

    raw_prices = yf.download(tickers_ns, period="2y", group_by="ticker", threads=True, progress=False)

    candidates = []
    for sym in symbols:
        ticker_ns = f"{sym}.NS"
        try:
            df_t = raw_prices[ticker_ns] if len(symbols) > 1 else raw_prices
            df_t = df_t.dropna(subset=["Close"])
            if df_t.empty or len(df_t) < 30:
                continue

            close = df_t["Close"]
            last_close = round(float(close.iloc[-1]), 2)
            recent_window = df_t.tail(lookback_days)
            period_high = round(float(recent_window["High"].max()), 2)
            drop_from_high_pct = round(((period_high - last_close) / period_high) * 100, 2)

            if not (min_drop_val <= drop_from_high_pct <= max_drop_val):
                continue

            rsi_val = round(float(compute_rsi(close).iloc[-1]), 2)
            dma50 = round(float(close.rolling(50).mean().iloc[-1]), 2) if len(close) >= 50 else None
            dma200 = round(float(close.rolling(200).mean().iloc[-1]), 2) if len(close) >= 200 else None
            macd_line, sig_line = compute_macd(close)
            macd_status = "Bullish" if macd_line.iloc[-1] > sig_line.iloc[-1] else "Bearish"

            candidates.append({
                "Symbol": sym,
                "Ticker": ticker_ns,
                "Price (INR)": last_close,
                f"{lookback_days}d High": period_high,
                "Drop from High (%)": drop_from_high_pct,
                "RSI (14)": rsi_val,
                "50-DMA": dma50,
                "200-DMA": dma200,
                "MACD": macd_status,
            })
        except Exception:
            continue

    progress.progress(0.5, text=f"Step 2/2: Fetching fundamentals for {len(candidates)} stocks...")

    enriched = []
    if candidates:
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(fetch_fundamentals_single, c) for c in candidates]
            for i, fut in enumerate(as_completed(futures)):
                enriched.append(fut.result())
                progress.progress(0.5 + 0.5 * ((i + 1) / len(candidates)))

    progress.empty()
    if not enriched:
        return pd.DataFrame()

    df_out = pd.DataFrame(enriched)
    col_order = [
        "Symbol", "Ticker", "Sector", "Price (INR)", "Market Cap (Cr)",
        f"{lookback_days}d High", "Drop from High (%)", "P/E Ratio",
        "TTM Sales Growth (%)", "TTM Profit Growth (%)",
        "Inst./MF Holding (%)", "Est. Retail/Public (%)",
        "RSI (14)", "50-DMA", "200-DMA", "MACD", "ROE (%)"
    ]
    return df_out[[c for c in col_order if c in df_out.columns]]

st.title("📊 Nifty 200 / 500 Stock Screener, Technicals & Forecast")
st.caption("Official Nifty index constituents + public market data. Educational use only.")

with st.sidebar:
    st.header("1. Index Selection")
    universe_choice = st.selectbox(
        "Choose Stock Universe",
        ["Nifty 200", "Nifty 500", "Fast Starter List (~75 Stocks)"],
        index=0
    )
    custom_tickers = st.text_input("Add Extra NSE Symbols (comma-separated)", placeholder="e.g., TATACHEM, VOLTAS")

    st.divider()
    st.header("2. Market Cap, Drop & Valuation")
    min_mcap = st.number_input("Minimum Market Cap (₹ Crores)", min_value=0, value=1000, step=500)
    lookback_days = st.slider("High Lookback Duration (Trading Days)", min_value=20, max_value=365, value=252)
    drop_range = st.slider("Drop from High Range (%)", min_value=0.0, max_value=90.0, value=(18.0, 65.0), step=1.0)

    use_pe_filter = st.checkbox("Filter by P/E Ratio", value=False)
    pe_range = st.slider("P/E Ratio Range", min_value=0.0, max_value=150.0, value=(0.0, 50.0), step=1.0)

    st.divider()
    st.header("3. TTM Sales & Profit Growth")
    use_sales_filter = st.checkbox("Filter by TTM Sales Growth (%)", value=False)
    sales_range = st.slider("TTM Sales Growth Range (%)", min_value=-50.0, max_value=200.0, value=(10.0, 100.0), step=1.0)

    use_profit_filter = st.checkbox("Filter by TTM Profit Growth (%)", value=False)
    profit_range = st.slider("TTM Profit Growth Range (%)", min_value=-50.0, max_value=300.0, value=(10.0, 150.0), step=1.0)

    st.divider()
    st.header("4. Institutional & Retail Ranges")
    use_inst_filter = st.checkbox("Filter by Institutional / MF Holding %", value=False)
    inst_range = st.slider("Institutional / MF Holding Range (%)", min_value=0.0, max_value=100.0, value=(5.0, 60.0), step=0.5)

    use_retail_filter = st.checkbox("Filter by Est. Retail / Public Holding %", value=False)
    retail_range = st.slider("Est. Retail / Public Holding Range (%)", min_value=0.0, max_value=100.0, value=(5.0, 40.0), step=0.5)

    st.divider()
    st.header("5. Forecast Settings")
    forecast_days = st.slider("Forecast Horizon (Trading Days)", 10, 180, 63)
    vol_lookback = st.slider("Volatility Lookback (Days)", 20, 252, 60)

if universe_choice in ["Nifty 500", "Nifty 200"]:
    base_symbols = get_nifty_index_symbols(universe_choice)
else:
    base_symbols = list(FALLBACK_UNIVERSE)

if custom_tickers.strip():
    extras = [s.strip().upper().replace(".NS", "") for s in custom_tickers.split(",") if s.strip()]
    base_symbols = list(dict.fromkeys(extras + base_symbols))

drop_min, drop_max = drop_range
df_raw = scan_nifty_universe(base_symbols, lookback_days, drop_min, drop_max)

if df_raw.empty:
    st.warning("No stocks matched the drop range criteria or market data could not be loaded.")
    st.stop()

df_filtered = df_raw[df_raw["Market Cap (Cr)"].isna() | (df_raw["Market Cap (Cr)"] >= min_mcap)].copy()

if use_pe_filter:
    pe_min, pe_max = pe_range
    df_filtered = df_filtered[
        df_filtered["P/E Ratio"].notna() &
        (df_filtered["P/E Ratio"] >= pe_min) &
        (df_filtered["P/E Ratio"] <= pe_max)
    ]

if use_sales_filter:
    sales_min, sales_max = sales_range
    df_filtered = df_filtered[
        df_filtered["TTM Sales Growth (%)"].notna() &
        (df_filtered["TTM Sales Growth (%)"] >= sales_min) &
        (df_filtered["TTM Sales Growth (%)"] <= sales_max)
    ]

if use_profit_filter:
    profit_min, profit_max = profit_range
    df_filtered = df_filtered[
        df_filtered["TTM Profit Growth (%)"].notna() &
        (df_filtered["TTM Profit Growth (%)"] >= profit_min) &
        (df_filtered["TTM Profit Growth (%)"] <= profit_max)
    ]

if use_inst_filter:
    inst_min, inst_max = inst_range
    df_filtered = df_filtered[
        df_filtered["Inst./MF Holding (%)"].notna() &
        (df_filtered["Inst./MF Holding (%)"] >= inst_min) &
        (df_filtered["Inst./MF Holding (%)"] <= inst_max)
    ]

if use_retail_filter:
    retail_min, retail_max = retail_range
    df_filtered = df_filtered[
        df_filtered["Est. Retail/Public (%)"].notna() &
        (df_filtered["Est. Retail/Public (%)"] >= retail_min) &
        (df_filtered["Est. Retail/Public (%)"] <= retail_max)
    ]

st.subheader(f"1. {universe_choice} Screener Results ({len(df_filtered)} stocks matched out of {len(base_symbols)} scanned)")
st.dataframe(df_filtered.sort_values(by="Drop from High (%)", ascending=False), use_container_width=True, hide_index=True)

st.divider()

inspect_list = df_filtered["Ticker"].tolist() if not df_filtered.empty else df_raw["Ticker"].tolist()
selected_ticker = st.selectbox("2. Select a Stock Below for Full Technicals, Fundamentals & Forecast:", inspect_list)

if selected_ticker:
    row = df_raw[df_raw["Ticker"] == selected_ticker].iloc[0]
    hist = yf.Ticker(selected_ticker).history(period="2y")
    close = hist["Close"]

    hist["DMA50"] = close.rolling(50).mean()
    hist["DMA200"] = close.rolling(200).mean()
    hist["BB_Mid"] = close.rolling(20).mean()
    hist["BB_Upper"] = hist["BB_Mid"] + 2 * close.rolling(20).std()
    hist["BB_Lower"] = hist["BB_Mid"] - 2 * close.rolling(20).std()
    hist["RSI"] = compute_rsi(close)
    hist["MACD"], hist["MACD_Sig"] = compute_macd(close)

    c1, c2, c3, c4, c5, c6, c7, c8 = st.columns(8)
    c1.metric("Last Close", f"₹{row['Price (INR)']}")
    c2.metric("Market Cap", f"₹{row['Market Cap (Cr)']:,.0f} Cr" if pd.notna(row["Market Cap (Cr)"]) else "N/A")
    c3.metric("Drop from High", f"-{row['Drop from High (%)']}%")
    c4.metric("P/E Ratio", f"{row['P/E Ratio']}" if pd.notna(row["P/E Ratio"]) else "N/A")
    c5.metric("TTM Sales Gr.", f"{row['TTM Sales Growth (%)']}%" if pd.notna(row["TTM Sales Growth (%)"]) else "N/A")
    c6.metric("TTM Profit Gr.", f"{row['TTM Profit Growth (%)']}%" if pd.notna(row["TTM Profit Growth (%)"]) else "N/A")
    c7.metric("Inst./MF %", f"{row['Inst./MF Holding (%)']}%" if pd.notna(row["Inst./MF Holding (%)"]) else "N/A")
    c8.metric("Est. Retail %", f"{row['Est. Retail/Public (%)']}%" if pd.notna(row["Est. Retail/Public (%)"]) else "N/A")

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        row_heights=[0.55, 0.22, 0.23],
        subplot_titles=(f"{selected_ticker} Price, Moving Averages & Bollinger Bands", "RSI (14)", "MACD")
    )
    fig.add_trace(go.Scatter(x=hist.index, y=hist["Close"], name="Close", line=dict(color="#1f77b4", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=hist.index, y=hist["DMA50"], name="50-DMA", line=dict(color="#ff7f0e", width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=hist.index, y=hist["DMA200"], name="200-DMA", line=dict(color="#d62728", width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=hist.index, y=hist["BB_Upper"], name="BB Upper", line=dict(color="gray", dash="dot", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=hist.index, y=hist["BB_Lower"], name="BB Lower", line=dict(color="gray", dash="dot", width=1)), row=1, col=1)

    fig.add_trace(go.Scatter(x=hist.index, y=hist["RSI"], name="RSI(14)", line=dict(color="#9467bd")), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    fig.add_trace(go.Scatter(x=hist.index, y=hist["MACD"], name="MACD", line=dict(color="#17becf")), row=3, col=1)
    fig.add_trace(go.Scatter(x=hist.index, y=hist["MACD_Sig"], name="Signal", line=dict(color="#e377c2")), row=3, col=1)

    fig.update_layout(height=700, xaxis_rangeslider_visible=False, template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"3. {forecast_days}-Day Statistical Price Forecast ({selected_ticker})")
    log_returns = np.log(close / close.shift(1)).dropna().tail(vol_lookback)
    mu, sigma = log_returns.mean(), log_returns.std()
    last_price = float(close.iloc[-1])
    days_arr = np.arange(1, forecast_days + 1)
    future_dates = pd.bdate_range(start=hist.index[-1] + pd.Timedelta(days=1), periods=forecast_days)

    median_path = last_price * np.exp((mu - 0.5 * sigma**2) * days_arr)
    upper_1sd = median_path * np.exp(sigma * np.sqrt(days_arr))
    lower_1sd = median_path * np.exp(-sigma * np.sqrt(days_arr))

    fig_fc = go.Figure()
    recent_hist = hist.tail(90)
    fig_fc.add_trace(go.Scatter(x=recent_hist.index, y=recent_hist["Close"], name="Historical Close", line=dict(color="#1f77b4")))
    fig_fc.add_trace(go.Scatter(x=future_dates, y=median_path, name="Expected Median Path", line=dict(color="#2ca02c", dash="dash")))
    fig_fc.add_trace(go.Scatter(x=future_dates, y=upper_1sd, name="Upper Band (+1 SD)", line=dict(color="rgba(44,160,44,0.3)")))
    fig_fc.add_trace(go.Scatter(x=future_dates, y=lower_1sd, name="Lower Band (-1 SD)", fill="tonexty", fillcolor="rgba(44,160,44,0.1)", line=dict(color="rgba(44,160,44,0.3)")))
    fig_fc.update_layout(height=400, template="plotly_dark", yaxis_title="Price (INR)")
    st.plotly_chart(fig_fc, use_container_width=True)
