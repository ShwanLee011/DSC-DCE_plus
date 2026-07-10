import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# 裝備中文字體
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'PingFang HK', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False 

print("\n" + "="*55)
print("🌊 歡迎啟動 2026 真·動態本益比河流圖 (歷史還原版)")
print("="*55)

user_input = input("🎯 請輸入要估值的台/美股代號 (例: NVDA, 2412): ").strip().upper()
time_choice = input("👉 請輸入觀測年份 (3 或 5 或 10): ").strip()
chosen_period = f"{time_choice}y"

try:
    is_tw_stock = user_input.isdigit()
    ticker_symbol = f"{user_input}.TW" if is_tw_stock else user_input

    print(f"\n🚀 正在深入財報深水區，抓取 {user_input} 的歷史 EPS 動態數據...")

    stock_yf = yf.Ticker(ticker_symbol)
    price_df = stock_yf.history(period=chosen_period)[["Close"]].copy()
    
    if price_df.empty and is_tw_stock:
        ticker_symbol = f"{user_input}.TWO"
        stock_yf = yf.Ticker(ticker_symbol)
        price_df = stock_yf.history(period=chosen_period)[["Close"]].copy()

    if price_df.empty:
        raise ValueError("找不到歷史股價。")

    price_df.index = price_df.index.tz_localize(None)

    # ==========================================
    # 核心升級：抓取歷史年度 EPS 創造動態河流
    # ==========================================
    financials = stock_yf.income_stmt
    has_dynamic_eps = False

    if not financials.empty:
        # 嘗試從損益表中提取 EPS
        if "Diluted EPS" in financials.index:
            eps_data = financials.loc["Diluted EPS"]
            has_dynamic_eps = True
        elif "Basic EPS" in financials.index:
            eps_data = financials.loc["Basic EPS"]
            has_dynamic_eps = True

    if has_dynamic_eps:
        print("✅ 成功攔截歷史 EPS，啟動階梯式動態河流！")
        eps_df = pd.DataFrame(eps_data).dropna()
        eps_df.columns = ["EPS"]
        eps_df.index = pd.to_datetime(eps_df.index).tz_localize(None)
        eps_df = eps_df.sort_index()

        # 將歷史 EPS 結合到每日股價中，向前/向後填補空白
        price_df = price_df.join(eps_df[["EPS"]], how="left")
        price_df["EPS"] = price_df["EPS"].ffill().bfill()
    else:
        print("⚠️ 無法獲取完整歷史 EPS，啟動靜態基準線防守模式！")
        # 備援：如果抓不到歷史，退回使用單一最新 EPS
        eps_ttm = stock_yf.info.get('trailingEps') or stock_yf.info.get('forwardEps', 0.0)
        if eps_ttm <= 0:
            raise ValueError("無法取得任何有效的 EPS 數據。")
        price_df["EPS"] = eps_ttm

    # 物理精算：本益比區間
    price_df["Current_PE"] = price_df["Close"] / price_df["EPS"]
    min_pe = price_df["Current_PE"].quantile(0.05)
    max_pe = price_df["Current_PE"].quantile(0.95)
    pe_step = (max_pe - min_pe) / 4

    pe_bands = [min_pe, min_pe + pe_step, min_pe + pe_step * 2, min_pe + pe_step * 3, max_pe]
    labels = ["極度低估", "偏低", "合理", "偏高", "極度高估"]
    colors = ["#E2F0D9", "#C5E1A5", "#9CCC65", "#7CB342"]

    # 視覺化渲染
    plt.figure(figsize=(12, 7), dpi=100)

    for i in range(4):
        plt.fill_between(
            price_df.index,
            price_df["EPS"] * pe_bands[i],
            price_df["EPS"] * pe_bands[i+1],
            color=colors[i],
            label=f"{labels[i]} ({pe_bands[i]:.1f}x - {pe_bands[i+1]:.1f}x)",
            alpha=0.7,
        )

    plt.plot(price_df.index, price_df["Close"], color="#111111", linewidth=2.5, label=f"{user_input} 實際股價", zorder=5)

    plt.title(f"{user_input} 真·動態本益比河流圖 ({chosen_period})", fontsize=16, fontweight="bold")
    plt.xlabel("時間序列 (Date)", fontsize=12)
    plt.ylabel("股價 / 估值區間", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.3, zorder=0)
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    plt.tight_layout()

    plt.show()

except Exception as e:
    print(f"❌ 獵殺失敗，原因: {e}")