import yfinance as yf
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

def analyze_comprehensive_valuation():
    print("==================================================")
    print(" 🚀【完全體：股價光譜 + 智慧動態 TTM PE 分析器】")
    print("==================================================")
    
    user_input_ticker = input("請輸入股票代號 (例如 2330, 5347, MU): ").strip()
    
    tickers_to_try = []
    if user_input_ticker.isdigit():
        tickers_to_try = [f"{user_input_ticker}.TW", f"{user_input_ticker}.TWO"]
        print(f"💡 偵測到純數字，將自動探測上市 (.TW) 與上櫃 (.TWO) 格式...")
    else:
        tickers_to_try = [user_input_ticker.upper()]
        print(f"💡 已設定股票代號為：{tickers_to_try[0]}")
        
    try:
        current_price = float(input(f"請輸入當天收盤價: ").strip())
    except ValueError:
        print("❌ 錯誤：輸入的收盤價必須是數字，請重新執行。")
        return

    lookback_years = 3
    end_date = datetime.now()
    start_date = end_date - timedelta(days=lookback_years * 365)
    
    df = pd.DataFrame()
    successful_ticker = ""

    # ==========================================
    # 🛡️ 第一階段：雙軌探測歷史股價
    # ==========================================
    for t in tickers_to_try:
        print(f"正在嘗試擷取 {t} 的歷史股價...")
        try:
            temp_df = yf.download(
                t, 
                start=start_date.strftime('%Y-%m-%d'), 
                end=end_date.strftime('%Y-%m-%d'), 
                progress=False,
                multi_level_index=False
            )
            if not temp_df.empty:
                df = temp_df
                successful_ticker = t
                print(f"✅ 成功抓取到 {successful_ticker} 的歷史股價！")
                break
        except Exception:
            continue

    if df.empty:
        print(f"❌ 錯誤：找不到該股票的歷史資料，已嘗試過：{tickers_to_try}")
        return
        
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    df.columns = [str(col).capitalize() for col in df.columns]
    df = df.dropna(subset=['Close'])

    # ==========================================
    # 📈 第二階段：計算「一年期股價光譜」
    # ==========================================
    lookback_days_price = 252 
    df_price = df.tail(lookback_days_price).copy()
    
    closes = np.array(df_price['Close'].values.flatten(), dtype=float)
    x = np.arange(len(closes))
    m, c = np.polyfit(x, closes, 1)
    
    predicted_closes = m * x + c
    residuals = closes - predicted_closes
    gap = np.std(residuals)
    
    center_price = m * len(closes) + c
    
    bounds_price = {
        "鑽石價下限": center_price + 2 * gap,
        "昂貴價下限": center_price + 1 * gap,
        "合理價上限": center_price + 0.5 * gap,
        "合理價下限": center_price - 0.5 * gap,
        "便宜價上限": center_price - 1 * gap,
        "極度便宜上限": center_price - 2 * gap
    }
    
    if current_price >= bounds_price["鑽石價下限"]:
        status_price = "💎 鑽石價 (極端高估)"
    elif current_price >= bounds_price["昂貴價下限"]:
        status_price = "🔴 昂貴"
    elif current_price >= bounds_price["合理價上限"]:
        status_price = "🟠 >合理"
    elif current_price >= bounds_price["合理價下限"]:
        status_price = "🟡 合理"
    elif current_price >= bounds_price["便宜價上限"]:
        status_price = "🟢 <合理"
    elif current_price >= bounds_price["極度便宜上限"]:
        status_price = "🟩 便宜"
    else:
        status_price = "📉 極度便宜 (跌破通道)"

    # ==========================================
    # 🏦 第三階段：智慧防禦型 TTM PE 計算 (核心修復)
    # ==========================================
    print(f"正在深度探測 {successful_ticker} 的財報庫存...")
    stock = yf.Ticker(successful_ticker)
    eps_data_found = False
    status_pe = ""
    eps_series_data = None
    
    # 智慧探測鏈：先找 quarterly_financials，沒有就找 quarterly_income_stmt
    financial_sources = []
    try:
        financial_sources.append(stock.quarterly_financials)
    except Exception: pass
    try:
        financial_sources.append(stock.quarterly_income_stmt)
    except Exception: pass

    for src in financial_sources:
        if src is not None and not src.empty:
            # 💡 絕招：利用 pandas 的 str.contains 做模糊比對，只要 index 包含 'EPS' 且不含 'Ebitda'
            eps_rows = src.index[src.index.str.contains('EPS|Earnings Per Share', case=False, na=False)]
            # 排除一些奇怪的攤銷指標，優先選含有 'Diluted' 或 'Basic' 的
            if len(eps_rows) > 0:
                selected_row = eps_rows[0]
                for r in eps_rows:
                    if 'Diluted' in str(r) or 'Basic' in str(r):
                        selected_row = r
                        break
                eps_series_data = src.loc[selected_row]
                eps_data_found = True
                break # 找到就跳出

    if eps_data_found and eps_series_data is not None:
        eps_df = pd.DataFrame(eps_series_data).dropna()
        eps_df.columns = ['EPS']
        eps_df = eps_df.sort_index()
        
        # 將財報日期轉換為不帶時區的 datetime 格式，方便與股價日期比對
        eps_df.index = pd.to_datetime(eps_df.index).tz_localize(None)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        
        if len(eps_df) >= 4:
            df['TTM_EPS'] = np.nan
            for date in df.index:
                past_eps = eps_df[eps_df.index <= date].tail(4)
                if len(past_eps) == 4:
                    df.loc[date, 'TTM_EPS'] = past_eps['EPS'].sum()
                    
            df_pe = df.dropna(subset=['TTM_EPS']).copy()
            df_pe = df_pe[df_pe['TTM_EPS'] > 0] 
            
            if not df_pe.empty:
                df_pe['PE'] = df_pe['Close'] / df_pe['TTM_EPS']
                pe_series = df_pe['PE'].values
                mean_pe = np.mean(pe_series)
                std_pe = np.std(pe_series)
                
                latest_ttm_eps = df_pe['TTM_EPS'].iloc[-1]
                now_pe = current_price / latest_ttm_eps
                
                bounds_pe = {
                    "瘋狂泡沫 (Mean + 2SD)": mean_pe + 2 * std_pe,
                    "估值昂貴 (Mean + 1SD)": mean_pe + 1 * std_pe,
                    "歷史合理下限 (Mean - 1SD)": mean_pe - 1 * std_pe,
                    "極度便宜 (Mean - 2SD)": mean_pe - 2 * std_pe
                }
                
                if now_pe >= bounds_pe["瘋狂泡沫 (Mean + 2SD)"]:
                    status_pe = "🚨 瘋狂泡沫 (歷史極端值)"
                elif now_pe >= bounds_pe["估值昂貴 (Mean + 1SD)"]:
                    status_pe = "🔴 估值偏高"
                elif now_pe >= bounds_pe["歷史合理下限 (Mean - 1SD)"]:
                    status_pe = "🟡 歷史常態區間"
                elif now_pe >= bounds_pe["極度便宜 (Mean - 2SD)"]:
                    status_pe = "🟢 估值便宜"
                else:
                    status_pe = "🟩 歷史大特價 (超跌)"
    
    # ==========================================
    # 🖨️ 輸出雙效分析報告
    # ==========================================
    print("\n" + "█"*50)
    print(f" 📊 【{successful_ticker}】量化估值綜合報告")
    print("█"*50)
    print(f" 📝 目標收盤價: {current_price:.2f} 元")
    
    print("\n" + "="*50)
    print(" [A] 短期價格光譜 (近252天線性迴歸)")
    print("="*50)
    print(f" 📏 通道中心線: {center_price:.2f} | 單一級距 (Gap): {gap:.2f}")
    print("-" * 50)
    print(f" [ >= {bounds_price['鑽石價下限']:7.2f} ] 💎 鑽石")
    print(f" [ >= {bounds_price['昂貴價下限']:7.2f} ] 🔴 昂貴")
    print(f" [ >= {bounds_price['合理價上限']:7.2f} ] 🟠 >合理")
    print(f" [ >= {bounds_price['合理價下限']:7.2f} ] 🟡 合理 (中心線 {center_price:.2f})")
    print(f" [ >= {bounds_price['便宜價上限']:7.2f} ] 🟢 <合理")
    print(f" [ >= {bounds_price['極度便宜上限']:7.2f} ] 🟩 便宜")
    print("-" * 50)
    print(f" 👉 價格趨勢判定：【 {status_price} 】")

    print("\n" + "="*50)
    print(" [B] 長期基本面估值 (近3年動態 TTM PE)")
    print("="*50)
    if eps_data_found and 'df_pe' in locals() and not df_pe.empty:
        print(f" 🎯 最新滾動 TTM EPS: {latest_ttm_eps:.2f} 元")
        print(f" 📈 當前動態 PE: {now_pe:.2f} 倍")
        print(f" 🏛️ 歷史平均 PE: {mean_pe:.2f} 倍 (標準差: {std_pe:.2f})")
        print("-" * 50)
        print(f" [ >= {bounds_pe['瘋狂泡沫 (Mean + 2SD)']:6.2f} 倍 ] 🚨 瘋狂泡沫")
        print(f" [ >= {bounds_pe['估值昂貴 (Mean + 1SD)']:6.2f} 倍 ] 🔴 估值偏高")
        print(f" [ >= {bounds_pe['歷史合理下限 (Mean - 1SD)']:6.2f} 倍 ] 🟡 歷史常態區間")
        print(f" [ >= {bounds_pe['極度便宜 (Mean - 2SD)']:6.2f} 倍 ] 🟢 估值便宜")
        print("-" * 50)
        print(f" 👉 務實估值判定：【 {status_pe} 】")
    else:
        print(" ⚠️ 警告：Yahoo Finance 缺乏此檔股票完整的季報 EPS 資料。")
        print("    （這代表該標的在 Yahoo 資料庫中完全無 EPS 紀錄，建議手動按計算機校正）")
    print("█"*50 + "\n")

if __name__ == "__main__":
    analyze_comprehensive_valuation()