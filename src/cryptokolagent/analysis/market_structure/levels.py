from typing import Dict, List, Optional
import pandas as pd
import numpy as np

class LevelDetector:
    """
    SMC / 价格行为核心点位探测器:
    - 前日 / 前周关键流动性位 (PDH/PDL, PWH/PWL)
    - 亚洲盘流动性区间 (Asian Range: 00:00 - 08:00 UTC)
    - 未缓解公允价值缺口 (Unmitigated FVG) 与平衡点 (Consequent Encroachment, CE)
    - 机构订单块 (Order Block / OB) 识别与缓解追踪
    """

    @staticmethod
    def get_pd_levels(daily_df: pd.DataFrame) -> Dict[str, float]:
        """计算前日高低点 (PDH, PDL) 与前日收盘价 (PDC)"""
        if len(daily_df) < 1:
            return {}
        prev_day = daily_df.iloc[-1]
        return {
            "PDH": round(float(prev_day["high"]), 2),
            "PDL": round(float(prev_day["low"]), 2),
            "PDC": round(float(prev_day["close"]), 2),
            "date": str(prev_day["datetime"].date())
        }

    @staticmethod
    def get_pw_levels(daily_df: pd.DataFrame) -> Dict[str, float]:
        """根据日线计算前周高点 (PWH) 与前周低点 (PWL)"""
        if len(daily_df) < 8:
            return {}
        
        df = daily_df.copy()
        df["year_week"] = df["datetime"].dt.strftime("%Y-%U")
        weeks = df["year_week"].unique()
        if len(weeks) < 2:
            return {}
        
        prev_week_label = weeks[-2]
        prev_week_df = df[df["year_week"] == prev_week_label]
        
        return {
            "PWH": round(float(prev_week_df["high"].max()), 2),
            "PWL": round(float(prev_week_df["low"].min()), 2),
            "week": str(prev_week_label)
        }

    @staticmethod
    def get_asian_range(df_15m: pd.DataFrame) -> Optional[Dict[str, float]]:
        """
        计算最新一个自然日亚洲交易盘 (00:00 - 08:00 UTC) 的流动性高低点。
        伦敦与纽约交易时段常通过掠夺亚洲盘高低点流动性展开当日主趋势。
        """
        if df_15m.empty:
            return None
        
        latest_date = df_15m.iloc[-1]["datetime"].date()
        asian_bars = df_15m[
            (df_15m["datetime"].dt.date == latest_date) & 
            (df_15m["datetime"].dt.hour >= 0) & 
            (df_15m["datetime"].dt.hour < 8)
        ]
        
        if len(asian_bars) < 4:
            return None
        
        return {
            "ARH": round(float(asian_bars["high"].max()), 2),
            "ARL": round(float(asian_bars["low"].min()), 2),
            "range_size": round(float(asian_bars["high"].max() - asian_bars["low"].min()), 2)
        }

    @staticmethod
    def detect_unmitigated_fvg(df: pd.DataFrame, min_gap_pct: float = 0.0012) -> List[Dict]:
        """
        检测未被完全回补缓解 (Unmitigated) 的公允价值缺口。
        不仅识别缺口，还会遍历缺口出现之后的 K 线，若后续价格已经穿透 CE (50% 中轴) 或完全穿透，则剔除。
        """
        unmitigated_fvgs = []
        n = len(df)
        if n < 3:
            return []

        for i in range(2, n):
            k1 = df.iloc[i - 2]
            k2 = df.iloc[i - 1]
            k3 = df.iloc[i]
            
            fvg = None
            # 1. 看涨 FVG (Bullish FVG): K3 低点 > K1 高点
            if k3["low"] > k1["high"]:
                gap = (k3["low"] - k1["high"]) / float(k1["high"])
                if gap >= min_gap_pct:
                    top = float(k3["low"])
                    bottom = float(k1["high"])
                    mid = round((top + bottom) / 2.0, 2)
                    
                    # 验证后续 K 线是否已经缓解 (Mitigation)
                    future_bars = df.iloc[i + 1:]
                    is_mitigated = False
                    if not future_bars.empty:
                        # 若后续最低价跌破 50% CE 中轴，视为该 FVG 已被大部分回补缓解
                        if (future_bars["low"] <= mid).any():
                            is_mitigated = True
                    
                    if not is_mitigated:
                        fvg = {
                            "type": "BULLISH_FVG",
                            "top": round(top, 2),
                            "bottom": round(bottom, 2),
                            "ce_midpoint": mid,
                            "gap_pct": round(gap * 100, 2),
                            "created_time": str(k2["datetime"])
                        }

            # 2. 看跌 FVG (Bearish FVG): K3 高点 < K1 低点
            elif k3["high"] < k1["low"]:
                gap = (k1["low"] - k3["high"]) / float(k1["low"])
                if gap >= min_gap_pct:
                    top = float(k1["low"])
                    bottom = float(k3["high"])
                    mid = round((top + bottom) / 2.0, 2)
                    
                    future_bars = df.iloc[i + 1:]
                    is_mitigated = False
                    if not future_bars.empty:
                        if (future_bars["high"] >= mid).any():
                            is_mitigated = True
                    
                    if not is_mitigated:
                        fvg = {
                            "type": "BEARISH_FVG",
                            "top": round(top, 2),
                            "bottom": round(bottom, 2),
                            "ce_midpoint": mid,
                            "gap_pct": round(gap * 100, 2),
                            "created_time": str(k2["datetime"])
                        }

            if fvg:
                unmitigated_fvgs.append(fvg)

        # 仅保留距离当前时刻最近且仍旧生效的 3 个缺口
        return unmitigated_fvgs[-3:]

    @staticmethod
    def detect_order_blocks(df: pd.DataFrame, lookback: int = 40) -> Dict[str, Optional[Dict]]:
        """
        机构订单块 (Order Block) 识别:
        - 看涨 OB: 引发大阳线突破前高的最后一根阴线 (收盘 < 开盘)
        - 看跌 OB: 引发大阴线跌破前低的最后一根阳线 (收盘 > 开盘)
        同时追踪后续是否已被打穿失效。
        """
        if len(df) < lookback:
            return {"bullish_ob": None, "bearish_ob": None}

        subset = df.tail(lookback).reset_index(drop=True)
        n = len(subset)
        
        bullish_ob = None
        bearish_ob = None

        # 计算局部的平均实体大小
        body_size = (subset["close"] - subset["open"]).abs()
        mean_body = body_size.mean()

        for i in range(1, n - 2):
            curr_bar = subset.iloc[i]
            next_bar = subset.iloc[i + 1]
            future_bars = subset.iloc[i + 2:]

            # 寻找强冲破 K 线 (实体是平均的 1.6 倍以上)
            # 看涨 OB 候选: 当前阴线，下一根大阳线
            if curr_bar["close"] < curr_bar["open"]:
                if (next_bar["close"] > next_bar["open"]) and ((next_bar["close"] - next_bar["open"]) > mean_body * 1.6):
                    # 判断该 OB 是否被后续价格彻底踩穿
                    ob_high = float(curr_bar["high"])
                    ob_low = float(curr_bar["low"])
                    if not future_bars.empty:
                        if (future_bars["close"] < ob_low).any():
                            continue # 已经彻底失效
                    bullish_ob = {
                        "type": "BULLISH_OB",
                        "zone": [round(ob_low, 2), round(ob_high, 2)],
                        "mean_price": round((ob_low + ob_high) / 2.0, 2),
                        "created_time": str(curr_bar["datetime"])
                    }

            # 看跌 OB 候选: 当前阳线，下一根大阴线
            elif curr_bar["close"] > curr_bar["open"]:
                if (next_bar["close"] < next_bar["open"]) and ((next_bar["open"] - next_bar["close"]) > mean_body * 1.6):
                    ob_high = float(curr_bar["high"])
                    ob_low = float(curr_bar["low"])
                    if not future_bars.empty:
                        if (future_bars["close"] > ob_high).any():
                            continue
                    bearish_ob = {
                        "type": "BEARISH_OB",
                        "zone": [round(ob_low, 2), round(ob_high, 2)],
                        "mean_price": round((ob_low + ob_high) / 2.0, 2),
                        "created_time": str(curr_bar["datetime"])
                    }

        return {
            "bullish_ob": bullish_ob,
            "bearish_ob": bearish_ob
        }