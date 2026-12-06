import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from cryptokolagent.analysis.market_structure.levels import LevelDetector
from cryptokolagent.analysis.indicators.momentum import MomentumAnalyzer
from cryptokolagent.analysis.indicators.regime import RegimeFilter
from cryptokolagent.analysis.market_structure.structure import StructureAnalyzer


class IntradayScreener:
    """日内微观结构初筛引擎。

    权限判定遵循“只减不增”原则：Regime 给出的方向必须继续通过 4H
    排列、15m EMA50 和 RSI 透支过滤。任何后续 POI 或 MSS 信号都不能
    重新授予已被上层趋势过滤器剥夺的交易方向。
    """

    _LONG_RSI_CEILING = 68.0
    _SHORT_RSI_FLOOR = 32.0
    _MIN_STOP_ATR = 1.25
    _MAX_STOP_ATR = 2.0
    _SHALLOW_RETEST = 0.15
    _DEEP_RETEST = 0.20

    def __init__(self):
        self.invalidated_zones: List[Dict[str, Any]] = []

    def _is_zone_invalidated(
        self,
        price: float,
        current_time: pd.Timestamp,
    ) -> bool:
        """清理过期区域，并判断价格是否仍处于失败区域内。"""
        try:
            price = float(price)
            current_time = pd.Timestamp(current_time)
        except (TypeError, ValueError, OverflowError):
            return True
        if not math.isfinite(price) or pd.isna(current_time):
            return True

        active_zones: List[Dict[str, Any]] = []
        for zone in self.invalidated_zones:
            try:
                expire_time = pd.Timestamp(zone["expire_time"])
                low = float(zone["low"])
                high = float(zone["high"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue

            # 时间戳时区不一致时，不让缓存维护异常中断筛选主流程。
            try:
                is_active = expire_time > current_time
            except TypeError:
                expire_time = expire_time.tz_localize(None)
                current_time_cmp = current_time.tz_localize(None)
                is_active = expire_time > current_time_cmp

            if is_active and all(math.isfinite(value) for value in (low, high)):
                active_zones.append(
                    {"low": min(low, high), "high": max(low, high), "expire_time": expire_time}
                )

        self.invalidated_zones = active_zones
        return any(
            zone["low"] <= price <= zone["high"]
            for zone in self.invalidated_zones
        )

    def mark_zone_failed(
        self,
        price_low: float,
        price_high: float,
        current_time: pd.Timestamp,
    ):
        """将失败交易区扩大少量缓冲后冻结 24 小时。"""
        try:
            low = float(price_low)
            high = float(price_high)
            timestamp = pd.Timestamp(current_time)
        except (TypeError, ValueError, OverflowError):
            return
        if not all(math.isfinite(value) for value in (low, high)) or pd.isna(timestamp):
            return

        low, high = min(low, high), max(low, high)
        self.invalidated_zones.append(
            {
                "low": low * 0.998,
                "high": high * 1.002,
                "expire_time": timestamp + pd.Timedelta(hours=24),
            }
        )

    @staticmethod
    def _valid_frame(
        frame: Any,
        required_columns: Tuple[str, ...],
        minimum_rows: int = 1,
    ) -> bool:
        if not isinstance(frame, pd.DataFrame) or len(frame) < minimum_rows:
            return False
        if any(column not in frame.columns for column in required_columns):
            return False
        numeric_columns = [
            column for column in required_columns if column != "datetime"
        ]
        for column in numeric_columns:
            values = pd.to_numeric(frame[column], errors="coerce")
            if values.isna().any():
                return False
        return True

    @staticmethod
    def _finite_float(value: Any) -> Optional[float]:
        try:
            converted = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return converted if math.isfinite(converted) else None

    @staticmethod
    def _zone_pair(order_block: Any) -> Optional[Tuple[float, float]]:
        if not isinstance(order_block, dict):
            return None
        zone = order_block.get("zone")
        if not isinstance(zone, (list, tuple)) or len(zone) < 2:
            return None
        low = IntradayScreener._finite_float(zone[0])
        high = IntradayScreener._finite_float(zone[1])
        if low is None or high is None:
            return None
        return min(low, high), max(low, high)

    def screen(
        self,
        snapshots: Dict[str, pd.DataFrame],
    ) -> Optional[Dict[str, Any]]:
        """筛选一个具备顺势权限、POI 和 MSS 位移确认的日内机会。"""
        if not isinstance(snapshots, dict):
            return None

        df_1d = snapshots.get("1d")
        df_4h = snapshots.get("4h")
        df_1h = snapshots.get("1h")
        df_15m = snapshots.get("15m")

        if not self._valid_frame(
            df_1d,
            ("high", "low", "close", "datetime"),
        ):
            return None
        if not self._valid_frame(
            df_4h,
            ("high", "low", "close", "datetime"),
            minimum_rows=50,
        ):
            return None
        if not self._valid_frame(
            df_15m,
            ("open", "high", "low", "close", "datetime"),
            minimum_rows=50,
        ):
            return None
        if df_1h is not None and not self._valid_frame(
            df_1h,
            ("high", "low", "close", "datetime"),
        ):
            df_1h = None

        last_15m = df_15m.iloc[-1]
        curr_price_raw = self._finite_float(last_15m["close"])
        if curr_price_raw is None or curr_price_raw <= 0:
            return None
        curr_price = round(curr_price_raw, 2)
        curr_time = pd.to_datetime(last_15m["datetime"], errors="coerce")
        if pd.isna(curr_time):
            return None

        # 1. 大周期 Regime 只负责授予初始候选权限。
        regime_info = RegimeFilter.detect_regime(df_1d, df_4h)
        if not isinstance(regime_info, dict):
            return None
        raw_directions = regime_info.get("allowed_directions", [])
        if not isinstance(raw_directions, (list, tuple, set)):
            return None
        allowed_by_regime = [
            direction
            for direction in ("LONG", "SHORT")
            if direction in {str(item).upper() for item in raw_directions}
        ]
        if not allowed_by_regime:
            return None

        h4_closes = pd.to_numeric(df_4h["close"], errors="coerce")
        h4_ema20 = self._finite_float(
            RegimeFilter.calculate_ema(h4_closes, 20).iloc[-1]
        )
        h4_ema50 = self._finite_float(
            RegimeFilter.calculate_ema(h4_closes, 50).iloc[-1]
        )
        if h4_ema20 is None or h4_ema50 is None:
            return None

        # 4H 空头排列是做多绝对禁区；对称牛市排列同样禁止逆势做空。
        h4_bear_trend = curr_price < h4_ema20 and h4_ema20 < h4_ema50
        h4_bull_trend = curr_price > h4_ema20 and h4_ema20 > h4_ema50
        if h4_bear_trend:
            allowed_by_regime = [
                direction for direction in allowed_by_regime if direction != "LONG"
            ]
        if h4_bull_trend:
            allowed_by_regime = [
                direction for direction in allowed_by_regime if direction != "SHORT"
            ]
        if not allowed_by_regime:
            return None

        closes_15m = pd.to_numeric(df_15m["close"], errors="coerce")
        ema50_15m = self._finite_float(
            RegimeFilter.calculate_ema(closes_15m, 50).iloc[-1]
        )
        if ema50_15m is None:
            return None

        # 15m EMA50 是多头执行门：均线下方绝不允许抄底做多。
        # 此处不对 SHORT 做镜像删除，否则多空 POI 永远无法同时进入
        # 后续的 4H EMA20 仲裁分支。
        if curr_price <= ema50_15m:
            allowed_by_regime = [
                direction for direction in allowed_by_regime if direction != "LONG"
            ]
        if not allowed_by_regime:
            return None

        atr_15m = self._finite_float(MomentumAnalyzer.calculate_atr(df_15m))
        rsi_15m = self._finite_float(MomentumAnalyzer.calculate_rsi(df_15m))
        if atr_15m is None or atr_15m <= 0 or rsi_15m is None:
            return None

        # 动能透支硬拦截，边界值本身也不允许开仓。
        if rsi_15m >= self._LONG_RSI_CEILING:
            allowed_by_regime = [
                direction for direction in allowed_by_regime if direction != "LONG"
            ]
        if rsi_15m <= self._SHORT_RSI_FLOOR:
            allowed_by_regime = [
                direction for direction in allowed_by_regime if direction != "SHORT"
            ]
        if not allowed_by_regime:
            return None

        if "taker_ratio" in df_15m.columns:
            taker_mean = self._finite_float(
                pd.to_numeric(df_15m["taker_ratio"], errors="coerce")
                .tail(3)
                .mean()
            )
            taker_ratio = round(taker_mean, 3) if taker_mean is not None else 0.0
        else:
            taker_ratio = 0.0

        pd_levels = LevelDetector.get_pd_levels(df_1d) or {}
        asian_range = LevelDetector.get_asian_range(df_15m) or {}
        obs_4h = LevelDetector.detect_order_blocks(df_4h, lookback=40) or {}

        recent_15m = df_15m.tail(8)
        recent_high = float(recent_15m["high"].max())
        recent_low = float(recent_15m["low"].min())
        zone_is_invalidated = self._is_zone_invalidated(curr_price, curr_time)

        bullish_poi: List[str] = []
        bearish_poi: List[str] = []

        if "LONG" in allowed_by_regime and not zone_is_invalidated:
            previous_day_low = self._finite_float(pd_levels.get("PDL"))
            asian_low = self._finite_float(asian_range.get("ARL"))
            if previous_day_low is not None and StructureAnalyzer.check_liquidity_sweep(
                df_15m, previous_day_low, "LOW", lookback=8
            ):
                bullish_poi.append("SWEEP_PREVIOUS_DAY_LOW")
            if asian_low is not None and StructureAnalyzer.check_liquidity_sweep(
                df_15m, asian_low, "LOW", lookback=8
            ):
                bullish_poi.append("SWEEP_ASIAN_LOW")

            bullish_ob = self._zone_pair(obs_4h.get("bullish_ob"))
            if bullish_ob is not None:
                zone_low, zone_high = bullish_ob
                if recent_low <= zone_high * 1.002 and recent_high >= zone_low * 0.998:
                    bullish_poi.append("TESTING_4H_BULLISH_OB")

        if "SHORT" in allowed_by_regime and not zone_is_invalidated:
            previous_day_high = self._finite_float(pd_levels.get("PDH"))
            asian_high = self._finite_float(asian_range.get("ARH"))
            if previous_day_high is not None and StructureAnalyzer.check_liquidity_sweep(
                df_15m, previous_day_high, "HIGH", lookback=8
            ):
                bearish_poi.append("SWEEP_PREVIOUS_DAY_HIGH")
            if asian_high is not None and StructureAnalyzer.check_liquidity_sweep(
                df_15m, asian_high, "HIGH", lookback=8
            ):
                bearish_poi.append("SWEEP_ASIAN_HIGH")

            bearish_ob = self._zone_pair(obs_4h.get("bearish_ob"))
            if bearish_ob is not None:
                zone_low, zone_high = bearish_ob
                if recent_high >= zone_low * 0.998 and recent_low <= zone_high * 1.002:
                    bearish_poi.append("TESTING_4H_BEARISH_OB")

        # 2. 多空 POI 仲裁。双向同时出现时不得默认做多。
        candidate_bias: Optional[str] = None
        evidence: List[str] = []
        if bullish_poi and not bearish_poi:
            candidate_bias = "LONG"
            evidence = bullish_poi
        elif bearish_poi and not bullish_poi:
            candidate_bias = "SHORT"
            evidence = bearish_poi
        elif bullish_poi and bearish_poi:
            if curr_price > h4_ema20:
                candidate_bias = "LONG"
                evidence = bullish_poi
            elif curr_price < h4_ema20:
                candidate_bias = "SHORT"
                evidence = bearish_poi
            else:
                return None

        if candidate_bias is None or candidate_bias not in allowed_by_regime:
            return None

        # 3. 15m MSS 必须通过实体位移确认。
        mss_result = StructureAnalyzer.detect_mss_with_displacement(
            df_15m,
            expected_bias=candidate_bias,
            atr_15m=atr_15m,
            lookback=8,
            df_1h=df_1h,
        )
        if not isinstance(mss_result, dict) or not mss_result.get("confirmed", False):
            return None

        origin_level = self._finite_float(mss_result.get("origin_swing_level"))
        break_level = self._finite_float(mss_result.get("break_level"))
        mss_type = mss_result.get("mss_type")
        if origin_level is None or break_level is None or not isinstance(mss_type, str):
            return None

        # 已确认突破若又收回结构位，不再追击已经失效的位移。
        if candidate_bias == "LONG" and curr_price <= break_level:
            return None
        if candidate_bias == "SHORT" and curr_price >= break_level:
            return None

        # 4. 反向 4H 阻力/支撑至少留出 1.5 ATR 空间。
        bearish_ob = self._zone_pair(obs_4h.get("bearish_ob"))
        bullish_ob = self._zone_pair(obs_4h.get("bullish_ob"))
        if candidate_bias == "LONG" and bearish_ob is not None:
            bearish_ob_bottom = bearish_ob[0]
            if (
                curr_price < bearish_ob_bottom
                and bearish_ob_bottom - curr_price < atr_15m * 1.5
            ):
                return None
        elif candidate_bias == "SHORT" and bullish_ob is not None:
            bullish_ob_top = bullish_ob[1]
            if (
                curr_price > bullish_ob_top
                and curr_price - bullish_ob_top < atr_15m * 1.5
            ):
                return None

        # 5. 以突破幅度构造 15%～20% 浅回抽带，目标放在 15% 前沿。
        if candidate_bias == "LONG":
            breakout_distance = curr_price - break_level
            retest_15 = curr_price - breakout_distance * self._SHALLOW_RETEST
            retest_20 = curr_price - breakout_distance * self._DEEP_RETEST
            entry_target = round(retest_15, 2)
            entry_zone = [round(retest_20, 2), entry_target]
        else:
            breakout_distance = break_level - curr_price
            retest_15 = curr_price + breakout_distance * self._SHALLOW_RETEST
            retest_20 = curr_price + breakout_distance * self._DEEP_RETEST
            entry_target = round(retest_15, 2)
            entry_zone = [entry_target, round(retest_20, 2)]

        if breakout_distance <= 0 or entry_target <= 0:
            return None

        # 6. 结构止损只提供方向，最终物理距离强制钳制在安全带内。
        minimum_safe_sl = round(atr_15m * self._MIN_STOP_ATR, 2)
        maximum_safe_sl = round(atr_15m * self._MAX_STOP_ATR, 2)

        if candidate_bias == "LONG":
            raw_structural_sl = origin_level - atr_15m * 0.25
            raw_distance = entry_target - raw_structural_sl
            bounded_distance = min(
                max(raw_distance, minimum_safe_sl), maximum_safe_sl
            )
            structural_sl = round(entry_target - bounded_distance, 2)
        else:
            raw_structural_sl = origin_level + atr_15m * 0.25
            raw_distance = raw_structural_sl - entry_target
            bounded_distance = min(
                max(raw_distance, minimum_safe_sl), maximum_safe_sl
            )
            structural_sl = round(entry_target + bounded_distance, 2)

        final_sl_distance = round(abs(entry_target - structural_sl), 2)
        if not minimum_safe_sl <= final_sl_distance <= maximum_safe_sl:
            # 理论上只可能由价格保留两位小数造成，按边界重新对齐。
            corrected_distance = min(
                max(final_sl_distance, minimum_safe_sl), maximum_safe_sl
            )
            structural_sl = round(
                entry_target - corrected_distance
                if candidate_bias == "LONG"
                else entry_target + corrected_distance,
                2,
            )
            final_sl_distance = round(abs(entry_target - structural_sl), 2)

        return {
            "current_price": curr_price,
            "style": "INTRADAY",
            "directional_bias": candidate_bias,
            "allowed_actions": [candidate_bias, "WAIT"],
            "regime_context": {
                "regime": regime_info.get("regime", "UNKNOWN"),
                "description": regime_info.get("description", ""),
            },
            "deterministic_trade_setup": {
                "suggested_entry_zone": entry_zone,
                "suggested_structural_sl": structural_sl,
                "sl_distance_points": final_sl_distance,
                # 保留原字段供下游兼容，同时明确它就是挂单目标。
                "entry_midpoint": entry_target,
                "entry_target": entry_target,
            },
            "volatility_constraints": {
                "atr_15m": atr_15m,
                "minimum_safe_sl_distance": minimum_safe_sl,
                "maximum_safe_sl_distance": maximum_safe_sl,
            },
            "poi_evidence": evidence,
            "ltf_confirmation": {
                "mss_confirmed": True,
                "mss_detail": mss_result,
                "order_flow_taker_ratio": taker_ratio,
                "rsi_15m": rsi_15m,
            },
            "triggers_detected": evidence + [mss_type],
        }
