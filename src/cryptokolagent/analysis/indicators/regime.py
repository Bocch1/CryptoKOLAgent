import pandas as pd
import numpy as np
from typing import Dict, Any

class RegimeFilter:
    """
    市场宏观状态状态机 (动态 4H 回调保护版):
    - STRONG_BULL_TREND: 日线多头排列且 4H 价格稳居 4H EMA20 之上，只允许做多。
    - STRONG_BEAR_TREND: 日线空头排列且 4H 价格位于 4H EMA20 之下，只允许做空。
    - PULLBACK_RANGE: 日线虽牛，但 4H 价格跌破 EMA20 产生深度回调，允许顺应 4H 调整做空或极端折价试多。
    - REBOUND_RANGE: 日线虽熊，但 4H 出现强力反弹，允许双向博弈。
    - RANGE_BOUND: 宽幅整理，双向允许。
    """

    @staticmethod
    def calculate_ema(series: pd.Series, span: int) -> pd.Series:
        return series.ewm(span=span, adjust=False).mean()

    @staticmethod
    def detect_regime(df_1d: pd.DataFrame, df_4h: pd.DataFrame) -> Dict[str, Any]:
        if len(df_1d) < 30 or len(df_4h) < 30:
            return {"regime": "RANGE_BOUND", "allowed_directions": ["LONG", "SHORT"]}

        d_close = df_1d["close"]
        d_ema20 = RegimeFilter.calculate_ema(d_close, 20).iloc[-1]
        d_ema50 = RegimeFilter.calculate_ema(d_close, 50).iloc[-1]
        curr_d_close = d_close.iloc[-1]

        h4_close = df_4h["close"]
        h4_ema20 = RegimeFilter.calculate_ema(h4_close, 20).iloc[-1]
        h4_ema50 = RegimeFilter.calculate_ema(h4_close, 50).iloc[-1]
        curr_h4_close = h4_close.iloc[-1]

        # 宏观日线多空
        d_bull = (curr_d_close > d_ema20) and (d_ema20 > d_ema50)
        d_bear = (curr_d_close < d_ema20) and (d_ema20 < d_ema50)

        # 4H 真实动能：必须依托 4H EMA20
        h4_above_ema20 = curr_h4_close > h4_ema20
        h4_below_ema20 = curr_h4_close < h4_ema20
        h4_bull = h4_above_ema20 and (h4_ema20 > h4_ema50)
        h4_bear = h4_below_ema20 and (h4_ema20 < h4_ema50)

        if d_bull and h4_bull:
            regime = "STRONG_BULL_TREND"
            allowed = ["LONG"]
            desc = "日线多头且4H价格稳居EMA20上方，强单边上涨浪，仅顺势做多。"
        elif d_bear and h4_bear:
            regime = "STRONG_BEAR_TREND"
            allowed = ["SHORT"]
            desc = "日线空头且4H价格受制于EMA20下方，强单边下跌浪，仅顺势做空。"
        elif d_bull and h4_below_ema20:
            # 核心修正：日线牛市遭遇 4H 深度回调，解除做空限制，防止逆势接飞刀
            regime = "PULLBACK_RANGE"
            allowed = ["LONG", "SHORT"]
            desc = "大周期偏多但4H处于深度回调浪，允许顺应4H短空或关键折价试多。"
        elif d_bear and h4_above_ema20:
            regime = "REBOUND_RANGE"
            allowed = ["LONG", "SHORT"]
            desc = "大周期偏空但4H处于强势反弹浪，允许高抛低吸。"
        else:
            regime = "RANGE_BOUND"
            allowed = ["LONG", "SHORT"]
            desc = "宏观整理阶段，允许双向寻找高盈亏比机会。"

        return {
            "regime": regime,
            "allowed_directions": allowed,
            "description": desc,
            "metrics": {
                "daily_close": round(float(curr_d_close), 2),
                "daily_ema20": round(float(d_ema20), 2),
                "daily_ema50": round(float(d_ema50), 2),
                "h4_close": round(float(curr_h4_close), 2),
                "h4_ema20": round(float(h4_ema20), 2),
                "h4_ema50": round(float(h4_ema50), 2)
            }
        }