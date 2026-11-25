"""2026 Q2 起：台股核心／短債／動能衛星組合回測。

執行前請先設定 FINLAB_API_TOKEN；本檔只做研究回測，不會下單。
訊號用完整歷史資料計算，再從 2026-04-01 開始回測，避免 120 日動能
在期初沒有足夠資料所造成的暖機期偏誤。
"""

from pathlib import Path

import pandas as pd
from finlab import data
from finlab.backtest import sim


START_DATE = "2026-04-01"
REPORT_PATH = Path(__file__).with_name("regime_portfolio_q2_2026.html")

# 衛星池依 2026 Q2 後實際持股與交易方向建立；每月取其中動能最佳 8 檔。
SATELLITE_UNIVERSE = [
    "1101", "1504", "2002", "2301", "2303", "2308", "2317", "2327",
    "2330", "2344", "2368", "2379", "2382", "2383", "2395", "2408",
    "2412", "2449", "2454", "2481", "2492", "2727", "2801", "2834",
    "2880", "2883", "2884", "2885", "2887", "2890", "2891", "2897",
    "2912", "2913", "3006", "3026", "3037", "3105", "3231", "3260",
    "3374", "3443", "3653", "3711", "3714", "4958", "4979", "5289",
    "5347", "6023", "6173", "6442", "6488", "6533", "6669", "6757",
    "6770", "6789", "8046",
]


def build_position(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """建立月調整持倉；持倉權重總和為 100%。"""
    position = pd.DataFrame(0.0, index=close.index, columns=close.columns)

    # 以完整價格歷史計算訊號，之後才裁切回測區間。
    momentum_120d = close / close.shift(120) - 1
    above_ma60 = close > close.average(60)
    liquid = volume.average(20) > 1_000_000

    available_satellites = [s for s in SATELLITE_UNIVERSE if s in close.columns]
    satellite_score = momentum_120d[available_satellites].where(
        above_ma60[available_satellites] & liquid[available_satellites]
    )
    top8 = satellite_score.is_largest(8).astype(float)

    q2_onward = position.index >= pd.Timestamp(START_DATE)

    # 核心 25%：台灣高股息／大盤曝險；短天期美債 10%。
    position.loc[q2_onward, "00922"] = 0.25
    position.loc[q2_onward, "00859B"] = 0.10

    # ETF 分散層 20%。各項合計正好為 20%。
    etf_weights = {
        "00955": 0.05,
        "0056": 0.04,
        "00878": 0.04,
        "0052": 0.035,
        "00661": 0.035,
    }
    for stock_id, weight in etf_weights.items():
        if stock_id in position.columns:
            position.loc[q2_onward, stock_id] = weight

    # 動能衛星 45%：每月前八名各 5.625%，無合格標的時保留現金。
    position.loc[q2_onward, available_satellites] = (
        top8.loc[q2_onward] * (0.45 / 8)
    )

    return position.loc[START_DATE:]


def main() -> None:
    close = data.get("price:收盤價")
    volume = data.get("price:成交股數")
    position = build_position(close, volume)

    report = sim(
        position,
        resample="ME",
        trade_at_price="open",
        position_limit=0.25,
        upload=False,
    )
    report.to_html(str(REPORT_PATH), title="2026 Q2 Taiwan Tech Core-Satellite")

    stats = report.get_stats()
    print(f"回測區間：{stats['start']} ～ {stats['end']}")
    print(f"累積報酬：{stats['total_return']:.2%}")
    print(f"CAGR：{stats['cagr']:.2%}")
    print(f"月夏普：{stats['monthly_sharpe']:.2f}")
    print(f"最大回撤：{stats['max_drawdown']:.2%}")
    print(f"HTML 報告：{REPORT_PATH}")


if __name__ == "__main__":
    main()
