"""
PE 本益比河流圖 + 估值光譜分析器 (穩健版)
============================================
核心改善點：
1. Yahoo Finance EPS 抓不到 → 啟動手動輸入模式，不讓程式死掉
2. 台股 EPS 單位自動轉換（台股財報 EPS 單位為元，不需除以 1000）
3. 河流圖 + 估值報告整合在同一個視窗
4. 多種時間尺度選擇（1y / 3y / 5y / 10y）
5. 支援手動輸入多季 EPS，自己建立 TTM
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timedelta

# ─────────────────────────────────────────────
#  中文字體設定（Windows / Mac / Linux 通吃）
# ─────────────────────────────────────────────
plt.rcParams['font.sans-serif'] = [
    'Microsoft JhengHei',  # Windows 繁中
    'PingFang HK',         # Mac 繁中
    'Noto Sans CJK TC',    # Linux
    'Arial Unicode MS',
    'DejaVu Sans'
]
plt.rcParams['axes.unicode_minus'] = False


# ══════════════════════════════════════════════
#  工具函式
# ══════════════════════════════════════════════

def fetch_price_history(ticker_symbol: str, period_years: int) -> pd.DataFrame:
    """
    嘗試從 yfinance 抓取歷史股價。
    回傳空 DataFrame 代表失敗。
    """
    try:
        import yfinance as yf
        end_date   = datetime.now()
        start_date = end_date - timedelta(days=period_years * 365 + 30)
        df = yf.download(
            ticker_symbol,
            start=start_date.strftime('%Y-%m-%d'),
            end=end_date.strftime('%Y-%m-%d'),
            progress=False,
            multi_level_index=False
        )
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]
        df.columns = [str(c).capitalize() for c in df.columns]
        df.index   = pd.to_datetime(df.index).tz_localize(None)
        return df.dropna(subset=['Close']) if 'Close' in df.columns else pd.DataFrame()
    except Exception as e:
        print(f"  ⚠️  股價抓取失敗：{e}")
        return pd.DataFrame()


def fetch_eps_from_yahoo(ticker_symbol: str) -> pd.Series | None:
    """
    嘗試從 yfinance 抓取季度 EPS。
    回傳 pd.Series（index = 財報日期, value = 單季 EPS）或 None。
    """
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker_symbol)
        sources = []
        for attr in ('quarterly_financials', 'quarterly_income_stmt'):
            try:
                src = getattr(stock, attr)
                if src is not None and not src.empty:
                    sources.append(src)
            except Exception:
                pass

        keyword = r'EPS|Earnings Per Share|每股盈餘|每股淨利|基本每股盈餘|稀釋每股盈餘'
        for src in sources:
            candidates = [i for i in src.index
                          if pd.Series([i]).str.contains(keyword, case=False).any()
                          and 'ebitda' not in str(i).lower()]
            if not candidates:
                continue
            # 優先選 Diluted EPS
            selected = candidates[0]
            for c in candidates:
                if any(k in str(c) for k in ('Diluted', 'Basic', '稀釋', '基本', '每股盈餘')):
                    selected = c
                    break
            series = src.loc[selected]
            if isinstance(series, pd.DataFrame):
                series = series.iloc[0]
            series = pd.to_numeric(series, errors='coerce').dropna().sort_index()
            series.index = pd.to_datetime(series.index).tz_localize(None)
            print(f"  ✅  Yahoo Finance 成功抓取 {len(series)} 季 EPS")
            return series

        print("  ⚠️  Yahoo Finance 查無 EPS 財報資料")
        return None
    except Exception as e:
        print(f"  ⚠️  EPS 抓取失敗：{e}")
        return None


def manual_eps_input() -> list[tuple[str, float]]:
    """
    讓使用者手動輸入每季 EPS（至少 4 季）。
    回傳 [(日期字串, EPS值), ...]，最舊在前。
    """
    print()
    print("─" * 50)
    print("  📝  手動輸入模式：請輸入最近各季 EPS")
    print("  格式：YYYY-QN  例如 2026-Q1")
    print("  台股單位為「元」，美股單位為「USD」")
    print("  輸入完成後請輸入空白行結束")
    print("─" * 50)

    entries = []
    while True:
        raw = input(f"  第 {len(entries)+1} 季 (格式: 2026-Q1 3.5)：").strip()
        if not raw:
            if len(entries) < 4:
                print(f"  ❌  至少需要 4 季 EPS 才能計算 TTM（目前 {len(entries)} 季）")
                continue
            break
        parts = raw.split()
        if len(parts) != 2:
            print("  ❌  格式錯誤，請重新輸入")
            continue
        try:
            quarter_str, eps_val = parts[0], float(parts[1])
            entries.append((quarter_str, eps_val))
        except ValueError:
            print("  ❌  EPS 必須是數字")
    return entries


def quarter_to_date(q_str: str) -> pd.Timestamp:
    """把 '2026-Q1' 這類格式轉成對應季末日期"""
    mapping = {'Q1': '03-31', 'Q2': '06-30', 'Q3': '09-30', 'Q4': '12-31'}
    try:
        year, q = q_str.upper().split('-')
        return pd.Timestamp(f"{year}-{mapping.get(q, '12-31')}")
    except Exception:
        return pd.Timestamp(q_str)


def build_ttm_series(price_df: pd.DataFrame,
                     eps_series: pd.Series) -> pd.DataFrame:
    """
    對每個交易日，找過去最近 4 季 EPS 加總為 TTM EPS。
    """
    df = price_df.copy()
    df['TTM_EPS'] = np.nan
    for date in df.index:
        past = eps_series[eps_series.index <= date].tail(4)
        if len(past) == 4:
            df.loc[date, 'TTM_EPS'] = past.sum()
    return df


def compute_pe_bands(df_pe: pd.DataFrame) -> dict:
    """
    用歷史 PE 的平均值 ± 標準差建立估值區間。
    回傳 dict。
    """
    pe_series = (df_pe['Close'] / df_pe['TTM_EPS']).replace([np.inf, -np.inf], np.nan).dropna()
    mean_pe = pe_series.mean()
    std_pe  = pe_series.std()
    return {
        'mean': mean_pe,
        'std':  std_pe,
        'b_bubble':  mean_pe + 2 * std_pe,
        'b_high':    mean_pe + 1 * std_pe,
        'b_mid':     mean_pe,
        'b_low':     mean_pe - 1 * std_pe,
        'b_bargain': mean_pe - 2 * std_pe,
    }


def price_spectrum_status(current_price: float,
                          center: float,
                          gap: float) -> tuple[str, dict]:
    """計算線性迴歸價格通道的位置"""
    bounds = {
        '💎 鑽石':   center + 2.0 * gap,
        '🔴 昂貴':   center + 1.0 * gap,
        '🟠 略高':   center + 0.5 * gap,
        '🟡 合理':   center - 0.5 * gap,
        '🟢 略低':   center - 1.0 * gap,
        '🟩 便宜':   center - 2.0 * gap,
    }
    if current_price >= bounds['💎 鑽石']:
        status = '💎 鑽石價 (極端高估)'
    elif current_price >= bounds['🔴 昂貴']:
        status = '🔴 昂貴'
    elif current_price >= bounds['🟠 略高']:
        status = '🟠 略高於合理'
    elif current_price >= bounds['🟡 合理']:
        status = '🟡 合理區間'
    elif current_price >= bounds['🟢 略低']:
        status = '🟢 略低於合理'
    elif current_price >= bounds['🟩 便宜']:
        status = '🟩 便宜'
    else:
        status = '📉 極度便宜 (跌破通道)'
    return status, bounds


def pe_status(now_pe: float, bands: dict) -> str:
    if now_pe >= bands['b_bubble']:
        return '🚨 瘋狂泡沫 (歷史極端值)'
    elif now_pe >= bands['b_high']:
        return '🔴 估值偏高'
    elif now_pe >= bands['b_low']:
        return '🟡 歷史常態區間'
    elif now_pe >= bands['b_bargain']:
        return '🟢 估值便宜'
    else:
        return '🟩 歷史大特價 (超跌)'


# ══════════════════════════════════════════════
#  視覺化
# ══════════════════════════════════════════════

BAND_COLORS = ['#E8F5E9', '#C8E6C9', '#A5D6A7', '#81C784']
BAND_LABELS = ['極度低估', '偏低', '合理', '偏高']


def plot_river_chart(df_pe: pd.DataFrame,
                     bands: dict,
                     ticker: str,
                     current_price: float,
                     now_pe: float,
                     price_status: str,
                     pe_status_str: str):
    """
    繪製 PE 河流圖 + 報告摘要。
    """
    fig = plt.figure(figsize=(15, 8), dpi=100)
    fig.patch.set_facecolor('#FAFAFA')

    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[2.5, 0.05, 1])
    ax_river  = fig.add_subplot(gs[0])
    ax_report = fig.add_subplot(gs[2])
    ax_report.axis('off')

    # ── 本益比區間帶 ──
    pe_levels = [
        bands['b_bargain'],
        bands['b_low'],
        bands['b_mid'],
        bands['b_high'],
        bands['b_bubble'],
    ]
    for i, color in enumerate(BAND_COLORS):
        lower_pe = pe_levels[i]
        upper_pe = pe_levels[i + 1]
        ax_river.fill_between(
            df_pe.index,
            df_pe['TTM_EPS'] * lower_pe,
            df_pe['TTM_EPS'] * upper_pe,
            color=color,
            alpha=0.75,
            label=f'{BAND_LABELS[i]} ({lower_pe:.1f}x–{upper_pe:.1f}x)',
            zorder=2
        )

    # ── 中心線 ──
    ax_river.plot(
        df_pe.index,
        df_pe['TTM_EPS'] * bands['mean'],
        color='#388E3C',
        linewidth=1.2,
        linestyle='--',
        alpha=0.6,
        label=f'歷史均值 PE ({bands["mean"]:.1f}x)',
        zorder=3
    )

    # ── 實際股價 ──
    ax_river.plot(
        df_pe.index,
        df_pe['Close'],
        color='#1A237E',
        linewidth=2.5,
        label='實際股價',
        zorder=5
    )

    # ── 目前價格水平線 ──
    ax_river.axhline(
        y=current_price,
        color='#D32F2F',
        linewidth=1.5,
        linestyle=':',
        label=f'今日收盤 {current_price:,.2f}',
        zorder=6
    )

    ax_river.set_title(f'{ticker}  PE 本益比河流圖', fontsize=15, fontweight='bold', pad=12)
    ax_river.set_xlabel('日期', fontsize=11)
    ax_river.set_ylabel('股價 / 估值區間', fontsize=11)
    ax_river.legend(loc='upper left', fontsize=8.5, framealpha=0.85)
    ax_river.grid(True, linestyle='--', alpha=0.3)
    ax_river.set_facecolor('#F9F9F9')

    # ── 右側報告摘要 ──
    report_lines = [
        ('標的', ticker),
        ('今日收盤', f'{current_price:,.2f}'),
        ('', ''),
        ('─── 基本面 PE ───', ''),
        ('當前 TTM PE', f'{now_pe:.1f}x'),
        ('歷史均值 PE', f'{bands["mean"]:.1f}x'),
        ('標準差', f'{bands["std"]:.1f}x'),
        ('', ''),
        ('▶ 估值區間', ''),
        ('泡沫線', f'>= {bands["b_bubble"]:.1f}x'),
        ('偏高線', f'>= {bands["b_high"]:.1f}x'),
        ('偏低線', f'>= {bands["b_low"]:.1f}x'),
        ('超跌線', f'>= {bands["b_bargain"]:.1f}x'),
        ('', ''),
        ('▶ PE 判定', pe_status_str),
        ('▶ 股價通道', price_status),
    ]

    y_pos = 0.97
    for label, value in report_lines:
        if label.startswith('──') or label.startswith('▶'):
            ax_report.text(0.05, y_pos, label if not value else f'{label}: {value}',
                           transform=ax_report.transAxes,
                           fontsize=9, fontweight='bold',
                           va='top', color='#333333')
        elif label == '':
            pass  # 空行
        else:
            ax_report.text(0.05, y_pos, f'{label}：',
                           transform=ax_report.transAxes,
                           fontsize=8.5, va='top', color='#555555')
            ax_report.text(0.55, y_pos, value,
                           transform=ax_report.transAxes,
                           fontsize=8.5, va='top', color='#1A237E', fontweight='bold')
        y_pos -= 0.048

    plt.tight_layout(pad=2)
    plt.savefig(f'{ticker}_river_chart.png', dpi=150, bbox_inches='tight')
    print(f"\n  💾  圖表已儲存為 {ticker}_river_chart.png")
    plt.show()


# ══════════════════════════════════════════════
#  主程式
# ══════════════════════════════════════════════

def main():
    print()
    print("=" * 55)
    print("  🌊  PE 本益比河流圖 + 估值分析器（穩健版）")
    print("=" * 55)

    # ── 1. 基本輸入 ──
    user_input = input("\n🎯 請輸入股票代號（例：2330 / NVDA / MU）：").strip().upper()
    is_tw = user_input.isdigit()
    ticker_symbol = f"{user_input}.TW" if is_tw else user_input

    period_map = {'1': 1, '3': 3, '5': 5, '10': 10}
    time_choice = input("📅 觀測年份（1 / 3 / 5 / 10）[預設 3]：").strip() or '3'
    period_years = period_map.get(time_choice, 3)

    try:
        current_price = float(input(f"💰 請輸入今日收盤價：").strip())
    except ValueError:
        print("❌ 收盤價格式錯誤")
        return

    # ── 2. 抓取歷史股價 ──
    print(f"\n📡 正在抓取 {ticker_symbol} 歷史股價（{period_years} 年）...")
    price_df = fetch_price_history(ticker_symbol, period_years)

    # 如果 .TW 失敗，試 .TWO（上櫃）
    if price_df.empty and is_tw:
        ticker_symbol = f"{user_input}.TWO"
        print(f"  嘗試上櫃格式 {ticker_symbol}...")
        price_df = fetch_price_history(ticker_symbol, period_years)

    if price_df.empty:
        print("\n  ⚠️  無法取得歷史股價，切換為純 PE 計算模式（不畫河流圖）")
        price_df = None

    # ── 3. 抓取 EPS ──
    print(f"\n📊 正在探測 {ticker_symbol} 季度 EPS...")
    eps_series = fetch_eps_from_yahoo(ticker_symbol)

    # 台股 EPS 單位可能是「分」而非「元」，做安全檢查
    if eps_series is not None and is_tw:
        # Yahoo 台股 EPS 有時以 NT dollar 直接呈現，有時需要 /100
        # 簡易判斷：如果 EPS 絕對值 > 500，高機率是分的單位，除以 100
        if eps_series.abs().median() > 500:
            print("  ℹ️  偵測到 EPS 值過大，自動除以 100（分 → 元）")
            eps_series = eps_series / 100

    # ── 4. 如果 Yahoo 抓不到 EPS，啟動手動輸入 ──
    if eps_series is None or len(eps_series) < 4:
        print("\n  📝  Yahoo Finance EPS 資料不足，切換手動輸入模式")
        manual_entries = manual_eps_input()
        dates  = [quarter_to_date(e[0]) for e in manual_entries]
        values = [e[1] for e in manual_entries]
        eps_series = pd.Series(values, index=dates).sort_index()

    # ── 5. 計算 TTM 與 PE ──
    latest_ttm = eps_series.tail(4).sum()
    now_pe = current_price / latest_ttm if latest_ttm > 0 else None

    print(f"\n  📈  最新 TTM EPS：{latest_ttm:.2f}")
    if now_pe:
        print(f"  📈  當前 PE：{now_pe:.1f}x")

    # ── 6. 股價光譜（線性迴歸通道）──
    price_status, price_bounds = '（需歷史股價資料）', {}
    center, gap = 0.0, 0.0
    if price_df is not None:
        lookback = min(252, len(price_df))
        df_recent = price_df.tail(lookback)
        closes = df_recent['Close'].values.astype(float)
        x = np.arange(len(closes))
        m, c_coef = np.polyfit(x, closes, 1)
        residuals = closes - (m * x + c_coef)
        gap    = float(np.std(residuals))
        center = float(m * len(closes) + c_coef)
        price_status, price_bounds = price_spectrum_status(current_price, center, gap)

    # ── 7. 建立 TTM 時間序列並計算 PE 區間 ──
    pe_bands_dict = None
    pe_status_str = '（需足夠歷史 EPS 資料）'
    df_pe = None

    if price_df is not None and len(eps_series) >= 4:
        df_with_ttm = build_ttm_series(price_df, eps_series)
        df_pe = df_with_ttm.dropna(subset=['TTM_EPS'])
        df_pe = df_pe[df_pe['TTM_EPS'] > 0]

        if not df_pe.empty and now_pe:
            pe_bands_dict = compute_pe_bands(df_pe)
            pe_status_str = pe_status(now_pe, pe_bands_dict)
    elif now_pe and len(eps_series) >= 4:
        # 只有 EPS 沒有股價歷史，用靜態 PE 估算
        pe_bands_dict = None

    # ── 8. 終端報告 ──
    print()
    print("█" * 55)
    print(f"  📊  [{ticker_symbol}]  估值綜合報告")
    print("█" * 55)
    print(f"  今日收盤：{current_price:,.2f}")
    print(f"  TTM EPS：{latest_ttm:.2f}")
    if now_pe:
        print(f"  當前 PE：{now_pe:.1f}x")

    if pe_bands_dict:
        print()
        print("  ── [A] 基本面 PE 估值 ──")
        print(f"  歷史均值 PE：{pe_bands_dict['mean']:.1f}x（±σ {pe_bands_dict['std']:.1f}x）")
        print(f"  🚨 泡沫線  >= {pe_bands_dict['b_bubble']:.1f}x")
        print(f"  🔴 偏高線  >= {pe_bands_dict['b_high']:.1f}x")
        print(f"  🟡 均值    >= {pe_bands_dict['b_mid']:.1f}x")
        print(f"  🟢 偏低線  >= {pe_bands_dict['b_low']:.1f}x")
        print(f"  🟩 超跌線  >= {pe_bands_dict['b_bargain']:.1f}x")
        print(f"\n  👉 PE 判定：【 {pe_status_str} 】")

    if center > 0:
        print()
        print("  ── [B] 股價通道（近252日線性迴歸）──")
        print(f"  通道中心：{center:.2f}  |  單位級距 Gap：{gap:.2f}")
        print(f"\n  👉 通道位置：【 {price_status} 】")

    print("█" * 55)

    # ── 9. 河流圖 ──
    if df_pe is not None and not df_pe.empty and pe_bands_dict and now_pe:
        plot_choice = input("\n🎨 是否繪製河流圖？(y/n) [預設 y]：").strip().lower() or 'y'
        if plot_choice == 'y':
            plot_river_chart(
                df_pe        = df_pe,
                bands        = pe_bands_dict,
                ticker       = ticker_symbol,
                current_price= current_price,
                now_pe       = now_pe,
                price_status = price_status,
                pe_status_str= pe_status_str,
            )
    else:
        print("\n  ℹ️  歷史 PE 資料不足，無法繪製河流圖")
        print(f"  可以手動對比：當前 PE {now_pe:.1f}x vs 同業或歷史自己查閱的均值")


if __name__ == "__main__":
    main()
