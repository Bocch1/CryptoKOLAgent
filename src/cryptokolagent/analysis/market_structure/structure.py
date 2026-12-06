from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class StructureAnalyzer:
    """SMC 多周期结构对齐、分形拐点与位移突破分析引擎。"""

    _MIN_BODY_ATR_MULTIPLE = 0.75
    _MIN_BODY_RANGE_RATIO = 0.58

    @staticmethod
    def _numeric_ohlc(
        df: pd.DataFrame,
        require_open: bool = False,
    ) -> Optional[Dict[str, np.ndarray]]:
        """返回经过严格校验的 OHLC 数组；脏数据一律返回 None。"""
        if df is None or df.empty:
            return None

        columns = ["high", "low", "close"]
        if require_open:
            columns.insert(0, "open")
        if any(column not in df.columns for column in columns):
            return None

        values: Dict[str, np.ndarray] = {}
        for column in columns:
            numeric = pd.to_numeric(df[column], errors="coerce").to_numpy(
                dtype=float
            )
            if not np.isfinite(numeric).all():
                return None
            values[column] = numeric

        highs = values["high"]
        lows = values["low"]
        closes = values["close"]
        if np.any(highs < lows):
            return None
        if np.any(highs < closes) or np.any(lows > closes):
            return None

        if require_open:
            opens = values["open"]
            if np.any(highs < opens) or np.any(lows > opens):
                return None

        return values

    @staticmethod
    def _average_true_range(
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        period: int = 14,
    ) -> float:
        """计算简单移动平均口径的 True Range 均值。"""
        if len(highs) == 0:
            return 0.0
        if len(highs) == 1:
            return max(0.0, float(highs[0] - lows[0]))

        previous_closes = closes[:-1]
        true_ranges = np.maximum.reduce(
            (
                highs[1:] - lows[1:],
                np.abs(highs[1:] - previous_closes),
                np.abs(lows[1:] - previous_closes),
            )
        )
        sample = true_ranges[-max(1, int(period)) :]
        return float(np.mean(sample)) if len(sample) else 0.0

    @staticmethod
    def find_swing_points(
        df: pd.DataFrame,
        left: int = 5,
        right: int = 3,
        min_prominence_atr: float = 0.5,
    ) -> Tuple[List[Dict], List[Dict]]:
        """识别已由右侧 K 线确认的分形波段高低点。

        ``left`` 和 ``right`` 控制局部结构确认宽度。用于 15m 数据时，
        建议传入最近 144～192 根 K 线（36～48 小时）；市场结构分析的
        默认 ``window=6`` 会将 ``left`` 设置为 6，以过滤过密微结构噪声。
        """
        try:
            left = int(left)
            right = int(right)
            prominence_multiple = float(min_prominence_atr)
        except (TypeError, ValueError, OverflowError):
            return [], []

        if left < 1 or right < 1 or not np.isfinite(prominence_multiple):
            return [], []

        ohlc = StructureAnalyzer._numeric_ohlc(df)
        if ohlc is None:
            return [], []

        highs = ohlc["high"]
        lows = ohlc["low"]
        closes = ohlc["close"]
        number_of_bars = len(df)
        if number_of_bars < left + right + 1:
            return [], []

        atr = StructureAnalyzer._average_true_range(highs, lows, closes)
        minimum_distance = max(0.0, atr * max(0.0, prominence_multiple))

        swing_highs: List[Dict] = []
        swing_lows: List[Dict] = []

        for position in range(left, number_of_bars - right):
            current_high = float(highs[position])
            current_low = float(lows[position])
            window_start = position - left
            window_stop = position + right + 1

            is_swing_high = bool(
                np.all(current_high > highs[window_start:position])
                and np.all(current_high >= highs[position + 1 : window_stop])
            )
            if is_swing_high:
                local_low = float(np.min(lows[window_start:window_stop]))
                if current_high - local_low >= minimum_distance:
                    swing_highs.append(
                        {
                            "index": int(position),
                            "price": round(current_high, 2),
                            "datetime": StructureAnalyzer._bar_datetime(
                                df, position
                            ),
                        }
                    )

            is_swing_low = bool(
                np.all(current_low < lows[window_start:position])
                and np.all(current_low <= lows[position + 1 : window_stop])
            )
            if is_swing_low:
                local_high = float(np.max(highs[window_start:window_stop]))
                if local_high - current_low >= minimum_distance:
                    swing_lows.append(
                        {
                            "index": int(position),
                            "price": round(current_low, 2),
                            "datetime": StructureAnalyzer._bar_datetime(
                                df, position
                            ),
                        }
                    )

        return swing_highs, swing_lows

    @staticmethod
    def _bar_datetime(df: pd.DataFrame, position: int) -> str:
        if "datetime" in df.columns:
            return str(df.iloc[position]["datetime"])
        return str(df.index[position])

    @staticmethod
    def analyze_market_structure(
        df: pd.DataFrame,
        window: int = 6,
    ) -> Dict[str, Any]:
        """根据最近两组已确认波段点判断 HH/HL 或 LH/LL 结构。"""
        try:
            window = int(window)
        except (TypeError, ValueError, OverflowError):
            window = 6
        window = max(1, window)

        ohlc = StructureAnalyzer._numeric_ohlc(df)
        if ohlc is None:
            return {
                "trend": "RANGING",
                "last_swing_high": None,
                "last_swing_low": None,
            }

        swing_highs, swing_lows = StructureAnalyzer.find_swing_points(
            df,
            left=window,
            right=3,
            min_prominence_atr=0.6,
        )
        current_price = float(ohlc["close"][-1])

        trend = "RANGING"
        if len(swing_highs) >= 2 and len(swing_lows) >= 2:
            last_high = float(swing_highs[-1]["price"])
            previous_high = float(swing_highs[-2]["price"])
            last_low = float(swing_lows[-1]["price"])
            previous_low = float(swing_lows[-2]["price"])

            if current_price < last_low:
                trend = "BEARISH_BREAK"
            elif current_price > last_high:
                trend = "BULLISH_BREAK"
            elif last_high >= previous_high and last_low >= previous_low:
                trend = "BULLISH"
            elif last_high <= previous_high and last_low <= previous_low:
                trend = "BEARISH"

        return {
            "trend": trend,
            "last_swing_high": (
                swing_highs[-1]["price"] if swing_highs else None
            ),
            "last_swing_low": swing_lows[-1]["price"] if swing_lows else None,
        }

    @staticmethod
    def get_dealing_range(df_4h: pd.DataFrame) -> Dict[str, Any]:
        """从 4h 已确认波段点构造当前 dealing range。"""
        ohlc = StructureAnalyzer._numeric_ohlc(df_4h)
        if ohlc is None:
            return {
                "range_high": None,
                "range_low": None,
                "equilibrium": None,
                "current_zone": "UNKNOWN",
                "percent_in_range": None,
            }

        swing_highs, swing_lows = StructureAnalyzer.find_swing_points(
            df_4h,
            left=4,
            right=2,
            min_prominence_atr=0.8,
        )
        current_price = float(ohlc["close"][-1])

        if not swing_highs or not swing_lows:
            high_value = float(np.max(ohlc["high"]))
            low_value = float(np.min(ohlc["low"]))
        else:
            high_value = max(
                float(swing["price"]) for swing in swing_highs[-3:]
            )
            low_value = min(
                float(swing["price"]) for swing in swing_lows[-3:]
            )

        range_size = max(1.0, high_value - low_value)
        equilibrium = low_value + range_size * 0.5
        percent_position = (current_price - low_value) / range_size

        return {
            "range_high": round(high_value, 2),
            "range_low": round(low_value, 2),
            "equilibrium": round(equilibrium, 2),
            "current_zone": (
                "PREMIUM" if current_price >= equilibrium else "DISCOUNT"
            ),
            "percent_in_range": round(percent_position, 4),
        }

    @staticmethod
    def check_liquidity_sweep(
        df: pd.DataFrame,
        key_level: float,
        level_type: str = "HIGH",
        lookback: int = 8,
    ) -> bool:
        """检查近期是否刺穿关键流动性位后重新收回区间。"""
        ohlc = StructureAnalyzer._numeric_ohlc(df)
        if ohlc is None:
            return False

        try:
            key_level = float(key_level)
            lookback = int(lookback)
        except (TypeError, ValueError, OverflowError):
            return False
        if not np.isfinite(key_level) or key_level <= 0 or lookback <= 0:
            return False

        normalized_type = str(level_type).upper()
        start = max(0, len(df) - lookback)
        for position in range(start, len(df)):
            high = float(ohlc["high"][position])
            low = float(ohlc["low"][position])
            close = float(ohlc["close"][position])

            if normalized_type == "HIGH":
                if high > key_level and close < key_level:
                    return True
            elif normalized_type == "LOW":
                if low < key_level and close > key_level:
                    return True
            else:
                return False
        return False

    @staticmethod
    def detect_mss_with_displacement(
        df_15m: pd.DataFrame,
        expected_bias: str,
        atr_15m: float,
        lookback: int = 8,
        df_1h: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """检测带有饱满实体位移的市场结构转换（MSS）。

        确认突破必须同时满足：

        * 收盘价真实越过目标结构位；
        * K 线方向与预期方向一致；
        * ``abs(close-open) >= 0.75 * ATR(15m)``；
        * ``abs(close-open) / max(1.0, high-low) >= 0.58``。

        最后一项为硬约束，用于拒绝长影线刺破、实体狭小的诱多/诱空 Bar。
        """
        bias = str(expected_bias).upper()
        if bias not in {"LONG", "SHORT"}:
            return {"confirmed": False, "reason": "无明确方向预期"}

        ohlc_15m = StructureAnalyzer._numeric_ohlc(
            df_15m,
            require_open=True,
        )
        if ohlc_15m is None:
            return {"confirmed": False, "reason": "15m K 线数据为空或 OHLC 无效"}

        try:
            atr_value = float(atr_15m)
            lookback = int(lookback)
        except (TypeError, ValueError, OverflowError):
            return {"confirmed": False, "reason": "ATR 或回看周期无效"}
        if not np.isfinite(atr_value) or atr_value <= 0:
            return {"confirmed": False, "reason": "ATR 必须为有限正数"}
        if lookback <= 0:
            return {"confirmed": False, "reason": "回看周期必须大于零"}

        target_break_level: Optional[float] = None
        if df_1h is not None and len(df_1h) >= 20:
            swing_highs_1h, swing_lows_1h = (
                StructureAnalyzer.find_swing_points(
                    df_1h,
                    left=4,
                    right=2,
                    min_prominence_atr=0.6,
                )
            )
            if bias == "LONG" and swing_highs_1h:
                target_break_level = float(swing_highs_1h[-1]["price"])
            elif bias == "SHORT" and swing_lows_1h:
                target_break_level = float(swing_lows_1h[-1]["price"])

        if target_break_level is None:
            swing_highs_15m, swing_lows_15m = (
                StructureAnalyzer.find_swing_points(
                    df_15m,
                    left=5,
                    right=3,
                    min_prominence_atr=0.5,
                )
            )
            if bias == "LONG" and swing_highs_15m:
                target_break_level = float(swing_highs_15m[-1]["price"])
            elif bias == "SHORT" and swing_lows_15m:
                target_break_level = float(swing_lows_15m[-1]["price"])

        if target_break_level is None or not np.isfinite(target_break_level):
            return {"confirmed": False, "reason": "未找到有效结构点"}

        minimum_body = atr_value * StructureAnalyzer._MIN_BODY_ATR_MULTIPLE
        recent_start = max(0, len(df_15m) - lookback)

        for position in range(recent_start, len(df_15m)):
            open_price = float(ohlc_15m["open"][position])
            high_price = float(ohlc_15m["high"][position])
            low_price = float(ohlc_15m["low"][position])
            close_price = float(ohlc_15m["close"][position])

            body_size = abs(close_price - open_price)
            full_range = max(1.0, high_price - low_price)
            body_range_ratio = body_size / full_range

            # 方向、ATR 位移和 58% 实体饱满度必须在同一根 Bar 上同时成立。
            if bias == "LONG":
                directional_break = (
                    close_price > open_price
                    and close_price > target_break_level
                )
            else:
                directional_break = (
                    close_price < open_price
                    and close_price < target_break_level
                )

            if not directional_break:
                continue
            if body_size < minimum_body:
                continue
            if body_range_ratio < StructureAnalyzer._MIN_BODY_RANGE_RATIO:
                continue

            origin_start = max(0, position - 5)
            origin_stop = position + 1

            if bias == "LONG":
                origin_level = float(
                    np.min(ohlc_15m["low"][origin_start:origin_stop])
                )
                return {
                    "confirmed": True,
                    "mss_type": "BULLISH_MSS_WITH_DISPLACEMENT",
                    "break_level": target_break_level,
                    "origin_swing_level": round(origin_level, 2),
                    "body_size": round(body_size, 2),
                    "body_range_ratio": round(body_range_ratio, 4),
                    "message": (
                        "饱满位移阳线收破结构位 "
                        f"${target_break_level:,.1f}"
                    ),
                }

            origin_level = float(
                np.max(ohlc_15m["high"][origin_start:origin_stop])
            )
            return {
                "confirmed": True,
                "mss_type": "BEARISH_MSS_WITH_DISPLACEMENT",
                "break_level": target_break_level,
                "origin_swing_level": round(origin_level, 2),
                "body_size": round(body_size, 2),
                "body_range_ratio": round(body_range_ratio, 4),
                "message": (
                    "饱满位移阴线收破结构位 "
                    f"${target_break_level:,.1f}"
                ),
            }

        direction_text = "收破" if bias == "LONG" else "跌穿"
        return {
            "confirmed": False,
            "reason": (
                f"未满足{direction_text}结构位、0.75ATR 实体及 "
                "58% 实体饱满度的联合条件"
            ),
        }
