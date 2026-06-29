import yfinance as yf
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
import antigravity 
import this
# 關閉 yfinance 偶爾出現的技術性機制警告
warnings.filterwarnings('ignore')

def analyze_comprehensive_valuation():
    print("==================================================")
    print(" 🚀【完全體：全境雙語股價光譜 + 動態 TTM PE 分析器】")
    print("==================================================")
    
    # 1. 互動式輸入股票代號
    user_input_ticker = input("請輸入股票代號 (例如 2330, 5347, MU, SPCX): ").strip()
    
    tickers_to_try = []
    if user_input_ticker.isdigit():
        # 台股自動探測雙軌
        tickers_to_try = [f"{user_input_ticker}.TW", f"{user_input_ticker}.TWO"]
        print(f"💡 偵測到純數字，將自動探測上市 (.TW) 與上櫃 (.TWO) 格式...")
    else:
        # 美股或其他代號自動轉大寫
        tickers_to_try = [user_input_ticker.upper()]
        print(f"💡 已設定股票代號為：{tickers_to_try[0]}")
        
    try:
        current_price = float(input(f"請輸入當天收盤價: ").strip())
    except ValueError:
        print("❌ 錯誤：輸入的收盤價必須是數字，請重新執行程式。")
        return

    # 拉 3 年歷史數據以建立足夠長基期的 TTM PE 統計分配
    lookback_years = 3
    end_date = datetime.now()
    start_date = end_date - timedelta(days=lookback_years * 365)
    
    df = pd.DataFrame()
    successful_ticker = ""

    # ==========================================
    # 🛡️ 第一階段：雙軌探測與歷史股價下載
    # ==========================================
    for t in tickers_to_try:
        print(f"正在嘗試擷取 {t} 的歷史股價...")
        try:
            temp_df = yf.download(
                t, 
                start=start_date.strftime('%Y-%m-%d'), 
                end=end_date.strftime('%Y-%m-%d'), 
                progress=False,
                multi_level_index=False  # 關鍵：防範 yfinance 新版多重索引大坑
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
        
    # 資料清洗防禦
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    df.columns = [str(col).capitalize() for col in df.columns]
    df = df.dropna(subset=['Close'])

    # ==========================================
    # 📈 第二階段：計算「一年期股價光譜 (線性迴歸)」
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
    # 🏦 第三階段：台美雙語財報探測與手動覆寫降落傘
    # ==========================================
    print(f"正在進行台美雙語財報庫存深度探測...")
    stock = yf.Ticker(successful_ticker)
    eps_data_found = False
    status_pe = ""
    eps_series_data = None
    
    financial_sources = []
    try: financial_sources.append(stock.quarterly_financials)
    except Exception: pass
    try: financial_sources.append(stock.quarterly_income_stmt)
    except Exception: pass

    # 台美雙語會計科目關鍵字遮罩 (正則表達式模糊匹配)
    keyword_regex = 'EPS|Earnings Per Share|每股盈餘|每股淨利|基本每股盈餘|稀釋每股盈餘'

    for src in financial_sources:
        if src is not None and not src.empty:
            eps_rows = src.index[src.index.astype(str).str.contains(keyword_regex, case=False, na=False)]
            eps_rows = [r for r in eps_rows if 'ebitda' not in str(r).lower()]  # 排除 EBITDA 雜訊
            
            if len(eps_rows) > 0:
                selected_row = eps_rows[0]
                for r in eps_rows:
                    r_str = str(r)
                    if any(k in r_str for k in ['Diluted', '稀釋', 'Basic', '基本', '每股盈餘']):
                        selected_row = r
                        break
                
                eps_series_data = src.loc[selected_row]
                if isinstance(eps_series_data, pd.DataFrame):
                    eps_series_data = eps_series_data.iloc[0]
                    
                eps_data_found = True
                break

    latest_ttm_eps = None
    historical_pe_calculated = False

    if eps_data_found and eps_series_data is not None:
        eps_df = pd.DataFrame(eps_series_data).dropna()
        eps_df.columns = ['EPS']
        eps_df['EPS'] = pd.to_numeric(eps_df['EPS'], errors='coerce')
        eps_df = eps_df.dropna().sort_index()
        
        # 強制抹平時區，防止時間序列切片時漏接資料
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
                historical_pe_calculated = True
                latest_ttm_eps = df_pe['TTM_EPS'].iloc[-1]
                
                df_pe['PE'] = df_pe['Close'] / df_pe['TTM_EPS']
                pe_series = df_pe['PE'].values
                mean_pe = np.mean(pe_series)
                std_pe = np.std(pe_series)
                now_pe = current_price / latest_ttm_eps
                
                bounds_pe = {
                    "瘋狂泡沫 (Mean + 2SD)": mean_pe + 2 * std_pe,
                    "估值昂貴 (Mean + 1SD)": mean_pe + 1 * std_pe,
                    "歷史合理下限 (Mean - 1SD)": mean_pe - 1 * std_pe,
                    "極度便宜 (Mean - 2SD)": mean_pe - 2 * std_pe
                }
                
                if now_pe >= bounds_pe["瘋狂泡沫 (Mean + 2SD)"]: status_pe = "🚨 瘋狂泡沫 (歷史極端值)"
                elif now_pe >= bounds_pe["估值昂貴 (Mean + 1SD)"]: status_pe = "🔴 估值偏高"
                elif now_pe >= bounds_pe["歷史合理下限 (Mean - 1SD)"]: status_pe = "🟡 歷史常態區間"
                elif now_pe >= bounds_pe["極度便宜 (Mean - 2SD)"]: status_pe = "🟢 估值便宜"
                else: status_pe = "🟩 歷史大特價 (超跌)"

    # 💡 終極降落傘：如果 Yahoo 真的沒建檔財報，啟動手動覆寫功能
    if not historical_pe_calculated:
        print("\n⚠️ 提示：Yahoo Finance 資料庫中無此股票的完整歷史財報資料（台股常見現象）。")
        user_override = input("👉 是否要手動輸入該股票最新一季的「滾動四季 EPS 總和 (TTM EPS)」來換算當前本益比？(y/n): ").strip().lower()
        if user_override == 'y':
            try:
                latest_ttm_eps = float(input("請輸入 TTM EPS (例如台達電 2308 目前約為 13.5): ").strip())
                now_pe = current_price / latest_ttm_eps
            except ValueError:
                print("❌ 輸入錯誤，將略過基本面估值。")

    # ==========================================
    # 🖨️ 第四階段：雙效分析報告格式化輸出
    # ==========================================
    print("\n" + "█"*50)
    print(f" 📊 【{successful_ticker}】量化估值綜合報告")
    print("█"*50)
    print(f" 📝 檢驗目標收盤價: {current_price:.2f} 元")
    
    # 報告 A：價格趨勢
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

    # 報告 B：基本面 PE
    print("\n" + "="*50)
    print(" [B] 長期基本面估值 (近3年動態 TTM PE)")
    print("="*50)
    if historical_pe_calculated:
        print(f" 🎯 最新滾動 TTM EPS: {latest_ttm_eps:.2f} 元 (由 Yahoo API 成功擷取)")
        print(f" 📈 當前動態 PE: {now_pe:.2f} 倍")
        print(f" 🏛️ 過去3年歷史平均 PE: {mean_pe:.2f} 倍 (標準差: {std_pe:.2f})")
        print("-" * 50)
        print(f" [ >= {bounds_pe['瘋狂泡沫 (Mean + 2SD)']:6.2f} 倍 ] 🚨 瘋狂泡沫")
        print(f" [ >= {bounds_pe['估值昂貴 (Mean + 1SD)']:6.2f} 倍 ] 🔴 估值偏高")
        print(f" [ >= {bounds_pe['歷史合理下限 (Mean - 1SD)']:6.2f} 倍 ] 🟡 歷史常態區間")
        print(f" [ >= {bounds_pe['極度便宜 (Mean - 2SD)']:6.2f} 倍 ] 🟢 估值便宜")
        print("-" * 50)
        print(f" 👉 務實估值判定：【 {status_pe} 】")
    elif latest_ttm_eps is not None:
        print(f" 🎯 手動輸入之滾動 TTM EPS: {latest_ttm_eps:.2f} 元")
        print(f" 📈 換算當前動態 PE: {now_pe:.2f} 倍")
        print("-" * 50)
        print(" ⚠️ 由於該股票在 Yahoo 中缺乏歷史 EPS 數據，無法建立三年期標準差通道。")
        print(" 💡 實務建議：請手動將此動態 PE 與該產業龍頭、或同業進行橫向位階比較。")
    else:
        print(" ⚠️ 已略過基本面 TTM PE 估值分析。")
    print("█"*50 + "\n")

if __name__ == "__main__":
    analyze_comprehensive_valuation()