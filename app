import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import google.generativeai as genai
import pandas as pd
import pandas_ta as ta

# --- 1. การตั้งค่าหน้าจอ ---
st.set_page_config(page_title="AI Stock Analyzer Pro", layout="wide", page_icon="📈")

# --- 2. ส่วน Sidebar (Settings) ---
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Enter Gemini API Key", type="password")
    ticker_input = st.text_input("Stock Ticker", value="NVDA").upper()
    period = st.selectbox("Time Period", ["6mo", "1y", "2y", "5y"], index=1)
    alert_price = st.number_input("Set Price Alert ($)", value=0.0)
    
    st.divider()
    st.subheader("🔍 Quick Screener")
    watch_list = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "NFLX"]
    run_scan = st.button("Start Technical Scan")

# --- 3. ฟังก์ชันดึงข้อมูล ---
@st.cache_data(ttl=3600)
def get_stock_data(symbol, period):
    stock_obj = yf.Ticker(symbol)
    df = stock_obj.history(period=period)
    spy = yf.download("^GSPC", period=period, progress=False)
    return stock_obj, df, spy

try:
    stock_obj, df, spy = get_stock_data(ticker_input, period)
    info = stock_obj.info
    
    # --- 4. Header & Metrics ---
    st.title(f"🇺🇸 {info.get('longName', ticker_input)}")
    col1, col2, col3, col4 = st.columns(4)
    curr_price = df['Close'].iloc[-1].item()
    change = curr_price - df['Close'].iloc[-2].item()
    
    col1.metric("Current Price", f"${curr_price:.2f}", f"{change:.2f}")
    col2.metric("Market Cap", f"${info.get('marketCap', 0)/1e9:.2f}B")
    col3.metric("P/E Ratio", f"{info.get('trailingPE', 'N/A')}")
    col4.metric("Div. Yield", f"{info.get('dividendYield', 0)*100:.2f}%")

    # Alert Check
    if alert_price > 0 and curr_price >= alert_price:
        st.error(f"🚨 ALERT: {ticker_input} reached ${curr_price:.2f}!")

    # --- 5. Main Charts (Price vs S&P 500) ---
    tab1, tab2, tab3 = st.tabs(["Performance", "Financials", "Backtest"])

    with tab1:
        st.subheader("Performance vs S&P 500 (Relative)")
        stock_norm = (df['Close'] / df['Close'].iloc[0]) * 100
        spy_norm = (spy['Close'] / spy['Close'].iloc[0]) * 100
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=stock_norm.index, y=stock_norm.values.flatten(), name=ticker_input, line=dict(color='#00FFCC', width=3)))
        fig.add_trace(go.Scatter(x=spy_norm.index, y=spy_norm['Close'].values.flatten(), name="S&P 500", line=dict(color='gray', dash='dot')))
        fig.update_layout(template="plotly_dark", height=500, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Annual Revenue & Net Income")
        fin = stock_obj.financials.T
        if not fin.empty:
            recent_fin = fin[['Total Revenue', 'Net Income']].head(4).sort_index()
            fig_fin = go.Figure()
            fig_fin.add_trace(go.Bar(x=recent_fin.index.year, y=recent_fin['Total Revenue'], name='Revenue'))
            fig_fin.add_trace(go.Bar(x=recent_fin.index.year, y=recent_fin['Net Income'], name='Net Income'))
            fig_fin.update_layout(template="plotly_dark", barmode='group')
            st.plotly_chart(fig_fin, use_container_width=True)

    with tab3:
        st.subheader("Golden Cross Strategy Backtest (5Y)")
        if st.button("Run Backtest"):
            bt_df = yf.download(ticker_input, period="5y", progress=False)
            bt_df['MA50'] = bt_df['Close'].rolling(50).mean()
            bt_df['MA200'] = bt_df['Close'].rolling(200).mean()
            bt_df['Signal'] = (bt_df['MA50'] > bt_df['MA200']).astype(float)
            
            returns = bt_df['Close'].pct_change()
            strat_returns = bt_df['Signal'].shift(1) * returns
            cum_strat = (1 + strat_returns.fillna(0)).cumprod()
            cum_hold = (1 + returns.fillna(0)).cumprod()
            
            st.line_chart(pd.DataFrame({"Strategy": cum_strat, "Buy & Hold": cum_hold}))
            st.write(f"Final Strategy Return: {(cum_strat.iloc[-1]-1)*100:.2f}%")

    # --- 6. AI Summary Section ---
    st.divider()
    st.subheader("🤖 AI Market Summary")
    if st.button("Generate AI Insights"):
        if api_key:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel('gemini-1.5-flash')
            news = "\n".join([n['title'] for n in stock_obj.news[:8]])
            prompt = f"สรุปข่าวหุ้น {ticker_input} ต่อไปนี้แบบสั้นๆ และบอก Sentiment (Positive/Negative): {news}"
            response = model.generate_content(prompt)
            st.info(response.text)
        else:
            st.warning("Please enter API Key.")

    # --- 7. Technical Screener Logic ---
    if run_scan:
        st.divider()
        st.subheader("🔍 Screener Results")
        scan_results = []
        for s in watch_list:
            s_data = yf.download(s, period="1y", progress=False)
            m50 = s_data['Close'].rolling(50).mean().iloc[-1]
            m200 = s_data['Close'].rolling(200).mean().iloc[-1]
            status = "✅ Bullish" if m50 > m200 else "❌ Bearish"
            scan_results.append({"Ticker": s, "MA50": f"{m50:.2f}", "MA200": f"{m200:.2f}", "Status": status})
        st.table(pd.DataFrame(scan_results))

except Exception as e:
    st.error(f"Error: {e}")
