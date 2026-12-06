"""独立的 Swing 结构事件撮合评估器。

本模块不继承 Intraday 评估器。Swing 使用自己的订单等待、结构失效、
持仓管理和 MFE/MAE 统计逻辑。

回测器应当只传入决策时间之后的执行周期数据。参数名
``future_df_4h`` 为兼容旧调用保留，但实际可以是 1H 或 15m 数据。
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from agent.schemas import TradePlan


SWING_EVALUATOR_VERSION = "swing-evaluator-2026-10-v23.33.2-order-scoped-continuity"


class SwingTradeEvaluator:
    """独立 Swing 撮合器，所有返回路径使用统一结果契约。"""

    BREAK_RE = re.compile(
        r"(?:BREAK_LEVEL|PROTECTED_LEVEL|INVALIDATION_LEVEL|SWING_BREAK_LEVEL)"
        r"\s*=\s*([-+]?\d+(?:\.\d+)?)"
        r"(?:;(?:CONFIRM_BARS|CLOSE_CONFIRM_BARS)\s*=\s*(\d+))?"
        r"(?:;EVENT_ID=([^;]+))?"
    )

    DEFAULT_CONFIRM_BARS = 3
    EXECUTION_BUFFER_BARS = 8
    STAGNANT_SIGNAL_BARS = 12
    STAGNANT_MFE_R = 0.50
    EPS = 1e-10

    def __init__(
        self,
        max_wait_bars: int = 6,
        max_hold_bars: int = 36,
        tp1_ratio: float = 0.0,
        tp2_ratio: float = 0.35,
        entry_protection_buffer_r: float = 0.10,
        target_trail_buffer_r: float = 0.10,
    ) -> None:
        self.max_wait_bars = max(1, int(max_wait_bars))
        self.max_hold_bars = max(1, int(max_hold_bars))
        self.tp1_ratio = float(tp1_ratio)
        self.tp2_ratio = float(tp2_ratio)
        self.entry_protection_buffer_r = float(entry_protection_buffer_r)
        self.target_trail_buffer_r = float(target_trail_buffer_r)

    @staticmethod
    def _result(status: str, **values: Any) -> Dict[str, Any]:
        """统一结果契约，任何状态都必须包含这些字段。"""
        result: Dict[str, Any] = {
            "status": status,
            "r_multiple": 0.0,             # NET executed whole-trade R
            "gross_r_multiple": 0.0,
            "net_r_multiple": 0.0,
            "cost_r_multiple": 0.0,
            "exit_reason": None,
            "net_outcome": None,
            "fixed_1r_trigger_hit": False,
            "structural_tp1_hit": False,
            "structural_tp2_hit": False,
            "execution_events": [],
            "position_quantity": 0.0,
            "position_quantity_source": None,
            "initial_stop_loss": None,
            "actual_initial_risk_usd": 0.0,
            "cost_semantics": "ESTIMATED_POSITION_LEVEL_ROUND_TRIP",
            "pnl_usd": 0.0,
            "gross_pnl_usd": 0.0,
            "estimated_cost_usd": 0.0,
            "estimated_cost_usd_raw": 0.0,  # exact estimated fee used in R calculation
            "fill_price": 0.0,
            "exit_price": 0.0,
            "fill_time": None,
            "exit_time": None,
            "cancel_time": None,
            "mfe_r": 0.0,
            "mae_r": 0.0,
            "remaining_position_ratio": 0.0,
            "active_bar_count": 0,
            "message": "",
            "same_bar_ambiguous": False,
            "same_bar_policy": "CONSERVATIVE_WITH_AMBIGUITY_FLAG",
            "structure_event_id": None,
            "structure_event_type": None,
            "entry_execution_model": None,
            "interaction_time": None,
            "confirmation_time": None,
            "confirmation_type": None,
            "retest_window_bars": None,
        }

        result.update(values)
        return result

    @staticmethod
    def _number(value: Any, default: float = 0.0) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return default

        return number if math.isfinite(number) else default

    @classmethod
    def _read_bar(
        cls,
        bar: pd.Series,
    ) -> Tuple[float, float, float, str]:
        try:
            high = float(bar["high"])
            low = float(bar["low"])
            close = float(bar["close"])
            timestamp = str(bar["datetime"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"执行K线字段无效: {exc}"
            ) from exc

        if not all(
            math.isfinite(value)
            for value in (high, low, close)
        ):
            raise ValueError("执行K线含有非有限价格")

        if low <= 0 or low > high or not low <= close <= high:
            raise ValueError("执行K线价格必须为正且 low <= close <= high")

        return high, low, close, timestamp

    @staticmethod
    def _entry_close_state(
        action: str,
        close: float,
        zone_low: float,
        zone_high: float,
    ) -> str:
        """Classify a closed execution bar against the published entry zone.

        FULL_DEFEND means price closed back on the favorable side of the
        complete zone. INSIDE_ZONE is unresolved. ADVERSE_SIDE means the
        market closed through the zone and needs a fast reclaim before a
        confirmed-retest order may be armed.
        """
        if action == "LONG":
            if close >= zone_high:
                return "FULL_DEFEND"
            if close >= zone_low:
                return "INSIDE_ZONE"
            return "ADVERSE_SIDE"
        if close <= zone_low:
            return "FULL_DEFEND"
        if close <= zone_high:
            return "INSIDE_ZONE"
        return "ADVERSE_SIDE"

    @classmethod
    def _break_rule(
        cls,
        plan: TradePlan,
    ) -> Optional[Tuple[float, int]]:
        typed_level = getattr(
            plan.plan,
            "break_level",
            None,
        )
        typed_bars = getattr(
            plan.plan,
            "confirm_bars",
            None,
        )

        if typed_level is not None:
            level = cls._number(typed_level)
            try:
                bars = int(typed_bars or cls.DEFAULT_CONFIRM_BARS)
            except (TypeError, ValueError, OverflowError):
                bars = cls.DEFAULT_CONFIRM_BARS

            if level > 0 and bars > 0:
                return level, bars

        condition = str(
            getattr(
                plan.plan,
                "invalidation_condition",
                "",
            )
            or ""
        )

        match = cls.BREAK_RE.search(condition)

        if not match:
            return None

        level = cls._number(match.group(1))
        bars = int(
            match.group(2)
            or cls.DEFAULT_CONFIRM_BARS
        )

        if level <= 0 or bars <= 0:
            return None

        return level, bars

    @staticmethod
    def _invalid_close(
        action: str,
        close: float,
        level: float,
    ) -> bool:
        return (
            close < level
            if action == "LONG"
            else close > level
        )

    @classmethod
    def _targets(
        cls,
        plan: TradePlan,
    ) -> List[float]:
        values: List[float] = []

        for item in getattr(
            plan.plan,
            "take_profit_targets",
            None,
        ) or []:
            value = cls._number(item)

            if value > 0:
                values.append(value)

        return values

    @classmethod
    def _cost(
        cls,
        plan: TradePlan,
    ) -> float:
        metrics = getattr(
            plan,
            "risk_metrics",
            None,
        )

        return max(
            cls._number(
                getattr(
                    metrics,
                    "estimated_cost_usd",
                    0.0,
                )
            ),
            0.0,
        )

    def _finalize(
        self,
        status: str,
        *,
        entry: float,
        exit_price: float,
        risk_usd: float,
        realized_r: float,
        mfe_r: float,
        mae_r: float,
        fill_time: Optional[str],
        exit_time: Optional[str],
        remaining: float,
        active_bar_count: int,
        cost_usd: float,
        event_id: Optional[str],
        event_type: Optional[str],
        same_bar_ambiguous: bool = False,
        same_bar_policy: str = (
            "CONSERVATIVE_WITH_AMBIGUITY_FLAG"
        ),
        message: str = "",
        entry_execution_model: Optional[str] = None,
        interaction_time: Optional[str] = None,
        confirmation_time: Optional[str] = None,
        confirmation_type: Optional[str] = None,
        retest_window_bars: Optional[int] = None,
        execution_events: Optional[List[Dict[str, Any]]] = None,
        fixed_1r_trigger_hit: bool = False,
        structural_tp1_hit: bool = False,
        structural_tp2_hit: bool = False,
        position_quantity: float = 0.0,
        position_quantity_source: str = "UNKNOWN",
        initial_stop_loss: Optional[float] = None,
    ) -> Dict[str, Any]:
        realized_r = float(realized_r)
        mfe_r = max(0.0, float(mfe_r))

        if (
            realized_r > mfe_r
            and realized_r - mfe_r <= 1e-8
        ):
            mfe_r = realized_r

        if realized_r > mfe_r + 1e-8:
            raise RuntimeError(
                "Swing realized R 不得大于真实持仓期 MFE"
            )

        gross = realized_r * max(
            float(risk_usd),
            0.0,
        )

        net = gross - max(
            float(cost_usd),
            0.0,
        )
        cost_r = max(float(cost_usd), 0.0) / max(float(risk_usd), 1e-12)
        net_r = realized_r - cost_r
        tolerance = 1e-8
        net_outcome = (
            "WIN" if net_r > tolerance else
            "LOSS" if net_r < -tolerance else "BREAK_EVEN"
        )
        exit_reason = {
            "STOPPED_OUT": "INITIAL_STOP",
            "PROTECTION_STOP": "PROTECTION_STOP",
            "TARGET_HIT": "FULL_TARGET_EXIT",
            "TP1_PROFIT_LOCKED": "TARGET_EXIT",
            "TP2_PROFIT_RUN": "PROTECTION_STOP_AFTER_TARGET",
            "HOLD_TIMEOUT": "TIME_EXIT",
            "HOLDING_TIMEOUT": "TIME_EXIT",
            "TP_TIMEOUT_CLOSE": "TIME_EXIT_AFTER_TARGET",
            "TP2_TIMEOUT_CLOSE": "TIME_EXIT_AFTER_TARGET",
            "BREAKOUT_FAILED": "STRUCTURE_INVALIDATION_EXIT",
            "STAGNANT_EXIT": "STAGNATION_EXIT",
            "DATA_TRUNCATED": "UNRESOLVED_DATA_TRUNCATED",
        }.get(status, str(status))

        return self._result(
            status,
            r_multiple=round(net_r, 8),
            gross_r_multiple=round(realized_r, 8),
            net_r_multiple=round(net_r, 8),
            cost_r_multiple=round(cost_r, 8),
            net_outcome=net_outcome if remaining <= self.EPS else "UNRESOLVED",
            exit_reason=exit_reason,
            fixed_1r_trigger_hit=bool(fixed_1r_trigger_hit),
            structural_tp1_hit=bool(structural_tp1_hit),
            structural_tp2_hit=bool(structural_tp2_hit),
            execution_events=list(execution_events or []),
            position_quantity=float(position_quantity),
            position_quantity_source=position_quantity_source,
            initial_stop_loss=initial_stop_loss,
            actual_initial_risk_usd=round(risk_usd, 8),
            pnl_usd=round(net, 2),
            gross_pnl_usd=round(gross, 2),
            # Presentation amount stays cent-rounded; the auditor MUST use
            # the full fee estimate that was used in net_r/pnl calculations.
            estimated_cost_usd=round(cost_usd, 2),
            estimated_cost_usd_raw=float(cost_usd),
            fill_price=round(entry, 8),
            exit_price=round(exit_price, 8),
            fill_time=fill_time,
            exit_time=exit_time,
            mfe_r=round(mfe_r, 8),
            mae_r=round(
                max(0.0, float(mae_r)),
                8,
            ),
            remaining_position_ratio=round(
                max(0.0, remaining),
                8,
            ),
            active_bar_count=int(active_bar_count),
            same_bar_ambiguous=bool(
                same_bar_ambiguous
            ),
            same_bar_policy=same_bar_policy,
            structure_event_id=event_id,
            structure_event_type=event_type,
            entry_execution_model=entry_execution_model,
            interaction_time=interaction_time,
            confirmation_time=confirmation_time,
            confirmation_type=confirmation_type,
            retest_window_bars=retest_window_bars,
            message=(
                message
                or (
                    f"{status} | "
                    f"net {net_r:+.2f}R "
                    f"(${net:+,.2f})"
                )
            ),
        )

    def evaluate(
        self,
        plan: TradePlan,
        future_df_4h: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Replay only a *continuous* execution prefix.

        The earlier full-window precheck rejected orders already CLOSED before
        an unrelated missing hour later in the supplied max-hold window.  A
        gap AFTER a terminal result must not invalidate the order; a gap WHILE
        an order is pending/open must never be treated as normal market data.
        """
        if (future_df_4h is None or future_df_4h.empty
                or "datetime" not in future_df_4h.columns):
            return self._evaluate_contiguous(plan, future_df_4h)

        intervals = {"1h": "1h", "60m": "1h", "15m": "15min", "4h": "4h"}
        timeframe = str(future_df_4h.attrs.get("execution_timeframe", "") or "").lower().strip()
        if timeframe not in intervals:
            return self._evaluate_contiguous(plan, future_df_4h)

        try:
            timestamps = pd.to_datetime(future_df_4h["datetime"], utc=True, errors="raise")
            if timestamps.isna().any():
                raise ValueError("NaT timestamp")
            ordered = future_df_4h.iloc[timestamps.argsort(kind="stable")].copy().reset_index(drop=True)
            ordered.attrs.update(future_df_4h.attrs)
            times = timestamps.sort_values(kind="stable").reset_index(drop=True)
            decision = pd.to_datetime(getattr(plan, "timestamp", None), utc=True, errors="coerce")
            if pd.isna(decision):
                return self._evaluate_contiguous(plan, future_df_4h)
        except (TypeError, ValueError, OverflowError) as exc:
            return self._result("INVALID_DATA", message=f"执行K线时间解析失败: {exc}")

        step = pd.Timedelta(intervals[timeframe])
        # The first bar must close exactly one execution interval after the
        # decision close. Checking only adjacent rows misses a missing first bar.
        if (times.iloc[0] > decision and
                abs(times.iloc[0] - (decision + step)) > pd.Timedelta(milliseconds=1)):
            return self._result(
                "INVALID_DATA",
                message=("执行K线起始缺口: "
                         f"决策收盘={decision.isoformat()}, "
                         f"预计首根收盘={(decision + step).isoformat()}, "
                         f"实际首根收盘={times.iloc[0].isoformat()}; "
                         "订单是否成交无法确定"),
            )

        differences = times.diff()
        # Accept the two standard inclusive-close timestamp representations:
        # HH:59:59.999 and HH+1:00:00.000. This is a 1ms timestamp
        # convention difference, NOT a missing execution candle.
        epsilon = pd.Timedelta(milliseconds=1)
        bad = (differences - step).abs().gt(epsilon)
        if len(bad):
            bad.iloc[0] = False
        if not bad.any():
            return self._evaluate_contiguous(plan, ordered)

        first_bad = int(bad[bad].index[0])
        left = times.iloc[first_bad - 1]
        right = times.iloc[first_bad]
        prefix = ordered.iloc[:first_bad].copy()
        prefix.attrs.update(future_df_4h.attrs)
        result = self._evaluate_contiguous(plan, prefix)
        if result.get("status") == "DATA_TRUNCATED":
            return self._result(
                "INVALID_DATA",
                message=("订单未完成时遇到执行K线缺口: "
                         f"上根收盘={left.isoformat()}, "
                         f"下根收盘={right.isoformat()}, "
                         f"预期间隔={step}; "
                         "禁止跨缺失行情假定挂单未成交或持仓安全退出"),
            )
        return result

    def _evaluate_contiguous(
        self,
        plan: TradePlan,
        future_df_4h: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Core legacy execution logic; input is the validated usable prefix."""

        try:
            action = str(
                plan.plan.action
            ).upper()
        except (
            AttributeError,
            TypeError,
            ValueError,
        ):
            return self._result(
                "INVALID_PLAN",
                message="交易计划结构异常",
            )

        if action == "WAIT":
            return self._result(
                "SKIPPED_WAIT",
                message="策略给出观望信号",
            )

        if action not in {"LONG", "SHORT"}:
            return self._result(
                "INVALID_PLAN",
                message="方向必须为 LONG、SHORT 或 WAIT",
            )

        if future_df_4h is None or future_df_4h.empty:
            return self._result(
                "NO_DATA",
                message="未来执行数据为空",
            )

        required_columns = {
            "datetime",
            "open",
            "high",
            "low",
            "close",
        }

        if not required_columns.issubset(
            future_df_4h.columns
        ):
            return self._result(
                "INVALID_DATA",
                message="未来执行数据缺少 OHLC 字段",
            )

        if (
            not math.isfinite(self.tp1_ratio)
            or not math.isfinite(self.tp2_ratio)
            or self.tp1_ratio < 0
            or self.tp2_ratio < 0
            or not math.isfinite(self.entry_protection_buffer_r)
            or not math.isfinite(self.target_trail_buffer_r)
            or self.entry_protection_buffer_r < 0
            or self.target_trail_buffer_r < 0
        ):
            return self._result(
                "INVALID_PLAN",
                message="止盈比例和保护缓冲必须为有限非负数",
            )

        if (
            self.entry_protection_buffer_r > 0.50
            or self.target_trail_buffer_r > 0.50
        ):
            return self._result(
                "INVALID_PLAN",
                message="保护缓冲不得超过 0.50R",
            )

        if self.tp1_ratio + self.tp2_ratio > 1.0:
            return self._result(
                "INVALID_PLAN",
                message="止盈比例总和不能超过1",
            )

        zone = list(
            plan.plan.entry_zone or []
        )

        explicit_entry = getattr(
            plan.plan,
            "entry_target",
            None,
        )

        try:
            entry = (
                float(explicit_entry)
                if explicit_entry is not None
                else float(
                    zone[1]
                    if action == "LONG"
                    else zone[0]
                )
            )

            initial_sl = float(
                plan.plan.stop_loss
            )

            metrics = getattr(
                plan,
                "risk_metrics",
                None,
            )

            risk_usd = float(
                getattr(
                    metrics,
                    "actual_stop_risk_usd",
                    0.0,
                )
                or getattr(
                    metrics,
                    "risk_budget_usd",
                    0.0,
                )
                or 0.0
            )
        except (
            AttributeError,
            TypeError,
            ValueError,
            IndexError,
        ):
            return self._result(
                "INVALID_PLAN",
                message="入场区、止损或风险预算无效",
            )

        if risk_usd <= 0:
            return self._result(
                "INVALID_PLAN",
                message="风险预算必须大于0",
            )

        if not all(
            math.isfinite(value)
            for value in (
                entry,
                initial_sl,
                risk_usd,
            )
        ):
            return self._result(
                "INVALID_PLAN",
                message="计划价格或风险预算不是有限数",
            )

        if entry <= 0 or initial_sl <= 0:
            return self._result(
                "INVALID_PLAN",
                message="入场价和止损必须为正",
            )

        if action == "LONG" and initial_sl >= entry:
            return self._result(
                "INVALID_PLAN",
                message="多单止损必须低于入场价",
            )

        if action == "SHORT" and initial_sl <= entry:
            return self._result(
                "INVALID_PLAN",
                message="空单止损必须高于入场价",
            )

        order_type = str(
            getattr(plan.plan, "order_type", "LIMIT")
            or "LIMIT"
        ).upper().strip()
        if order_type not in {"LIMIT", "MARKET"}:
            return self._result(
                "INVALID_PLAN",
                message=f"不支持的订单类型: {order_type}",
            )

        raw_targets = self._targets(plan)

        if not raw_targets:
            return self._result(
                "INVALID_PLAN",
                message=(
                    "计划缺少真实目标，"
                    "不允许撮合器伪造目标"
                ),
            )

        data = future_df_4h.copy()

        try:
            data["datetime"] = pd.to_datetime(
                data["datetime"],
                errors="raise",
                utc=True,
            )

            if data["datetime"].isna().any():
                raise ValueError("执行K线包含缺失时间，不允许静默删除")
            data = (
                data.sort_values("datetime", kind="stable")
                .reset_index(drop=True)
            )
        except Exception as exc:
            return self._result(
                "INVALID_DATA",
                message=f"时间字段无效: {exc}",
            )

        decision_time = pd.to_datetime(
            getattr(plan, "timestamp", None),
            errors="coerce",
            utc=True,
        )

        if pd.isna(decision_time):
            return self._result(
                "INVALID_PLAN",
                message="计划时间无效，无法建立执行边界",
            )

        if (data["datetime"] <= decision_time).any():
            return self._result(
                "INVALID_DATA",
                message=(
                    "执行数据必须严格晚于决策时间，"
                    "禁止将决策 K 线用于撮合"
                ),
            )

        if data["datetime"].duplicated().any():
            return self._result("INVALID_DATA", message="执行数据存在重复 K 线时间")
        # Gaps or damaged OHLC make an order's chronological replay unreliable.
        bar_intervals = {"1h": "1h", "60m": "1h", "15m": "15min", "4h": "4h"}
        declared_timeframe = str(future_df_4h.attrs.get("execution_timeframe", "") or "").lower().strip()
        expected_delta = bar_intervals.get(declared_timeframe)
        if expected_delta is not None and len(data) > 1:
            delta = pd.Timedelta(expected_delta)
            gaps = (data["datetime"].diff().iloc[1:] - delta).abs()
            if not gaps.le(pd.Timedelta(milliseconds=1)).all():
                return self._result("INVALID_DATA", message="执行K线时间不连续，无法可靠回放")
        try:
            opens = pd.to_numeric(data["open"], errors="raise")
            highs = pd.to_numeric(data["high"], errors="raise")
            lows = pd.to_numeric(data["low"], errors="raise")
            closes = pd.to_numeric(data["close"], errors="raise")
            if not (opens.gt(0) & lows.gt(0) & lows.le(opens) & opens.le(highs)
                    & lows.le(closes) & closes.le(highs) & lows.le(highs)).all():
                raise ValueError("OHLC bounds invalid")
            if not all(pd.Series(v).map(math.isfinite).all() for v in (opens, highs, lows, closes)):
                raise ValueError("nonfinite OHLC")
        except (ValueError, TypeError, OverflowError) as exc:
            return self._result("INVALID_DATA", message=f"执行K线OHLC无效: {exc}")

        bars_per_signal = max(
            1,
            int(
                future_df_4h.attrs.get(
                    "bars_per_signal_bar",
                    1,
                )
            ),
        )
        execution_timeframe = str(
            future_df_4h.attrs.get("execution_timeframe", "") or ""
        ).lower().strip()

        wait_limit = max(
            1,
            self.max_wait_bars
            * bars_per_signal,
        )

        hold_limit = max(
            1,
            self.max_hold_bars
            * bars_per_signal,
        )

        stagnant_limit = max(
            1,
            self.STAGNANT_SIGNAL_BARS
            * bars_per_signal,
        )

        # A MOMENTUM/MARKET signal is known only at the decision close.
        # Execution therefore occurs at the next available execution-bar open,
        # never on the decision bar.  This is the causal counterpart to the
        # planner's decision-close reference price.
        if order_type == "MARKET":
            first_bar = data.iloc[0]
            market_open = self._number(first_bar.get("open"), 0.0)
            if market_open <= 0:
                _, _, market_close, _ = self._read_bar(first_bar)
                market_open = market_close
            entry = float(market_open)
            if (
                (action == "LONG" and initial_sl >= entry)
                or (action == "SHORT" and initial_sl <= entry)
            ):
                return self._result(
                    "BREAKOUT_INVALIDATED",
                    message="下一执行 Bar 开盘已越过结构止损，取消 Momentum 入场",
                )

        initial_risk = abs(
            entry - initial_sl
        )

        direction = (
            1.0
            if action == "LONG"
            else -1.0
        )

        def r_at(price: float) -> float:
            return (
                direction
                * (float(price) - entry)
                / initial_risk
            )

        def price_at(
            r_multiple: float,
        ) -> float:
            return (
                entry
                + direction
                * initial_risk
                * r_multiple
            )

        break_rule = self._break_rule(plan)
        break_level, confirm_bars = (
            break_rule if break_rule is not None else (None, 0)
        )

        # 仅在已收盘的 4H 边界检查结构失效。12 根 1H 连续收盘失效
        # 并不等价于 3 根 4H 收盘失效（周期内反弹不应重置 4H 计数）。
        def signal_bar_closed(timestamp: str) -> bool:
            if bars_per_signal == 1:
                return True
            # Historical candles use inclusive close timestamps ...:59:59.999;
            # adding a whole execution bar incorrectly misses 4H boundaries.
            close_time = pd.Timestamp(timestamp)
            if close_time.tzinfo is None:
                close_time = close_time.tz_localize("UTC")
            # Also accept exact 4H boundaries for synthetic/provider compatibility.
            boundary = pd.Timedelta(hours=4).value
            return (close_time.value % boundary == 0 or
                    (close_time + pd.Timedelta(milliseconds=1)).value % boundary == 0)

        # Compatibility note: the current TradeAction schema has no dedicated
        # management-trigger field, so the planner still encodes the fixed 1R
        # protection trigger as the first target.  v22 keeps its allocation at
        # 0% and uses a buffered step-protection stop rather than pinning the
        # stop at/above entry immediately.
        # For MARKET momentum fills, re-anchor this trigger to the actual next-
        # bar fill so 1R remains exactly 1R after execution slippage.
        if order_type == "MARKET" and raw_targets:
            raw_targets[0] = price_at(1.0)

        targets = [
            value
            for value in raw_targets
            if r_at(value) > 0
        ]

        if not targets:
            return self._result(
                "INVALID_PLAN",
                message="目标必须位于交易方向的盈利侧",
            )

        targets = sorted(
            set(targets),
            reverse=action == "SHORT",
        )

        target1 = targets[0]
        target2 = (
            targets[1]
            if len(targets) > 1
            else None
        )
        target3 = (
            targets[2]
            if len(targets) > 2
            else None
        )

        event_id = getattr(
            plan.plan,
            "structure_event_id",
            None,
        )

        event_type = getattr(
            plan.plan,
            "structure_event_type",
            None,
        )

        same_bar_policy = str(
            getattr(
                plan.plan,
                "same_bar_policy",
                None,
            )
            or "CONSERVATIVE_WITH_AMBIGUITY_FLAG"
        )

        fill_idx: Optional[int] = None
        invalid_streak = 0
        interaction_time: Optional[str] = None
        confirmation_time: Optional[str] = None
        confirmation_type: Optional[str] = None
        retest_window_bars: Optional[int] = None
        entry_execution_model = (
            "CONFIRMED_RETEST_LIMIT_1H"
            if str(getattr(plan.plan, "entry_mode", "") or "").upper()
            == "SR_CONFIRMED_RETEST_LIMIT"
            else (
                "NEXT_BAR_OPEN_MARKET"
                if order_type == "MARKET"
                else "FIRST_TOUCH_LIMIT"
            )
        )
        confirmed_retest_mode = entry_execution_model == "CONFIRMED_RETEST_LIMIT_1H"

        if confirmed_retest_mode and execution_timeframe not in {"1h", "60m", "1hour", "1hr"}:
            return self._result(
                "INVALID_DATA",
                message=(
                    "SR_CONFIRMED_RETEST_LIMIT 当前契约要求 1H execution bars; "
                    f"收到 {execution_timeframe or 'UNKNOWN'}"
                ),
                entry_execution_model=entry_execution_model,
            )

        # 这里只处理传入的未来执行窗口。
        # 回测器必须使用 execution_datetime > decision_time 的数据调用本方法。
        if order_type == "MARKET":
            fill_idx = 0
        elif confirmed_retest_mode:
            # v23.21 active execution contract:
            #   original LIMIT first touch -> observe closed 1H response
            #   immediate FULL_DEFEND, or ADVERSE then one-bar FULL_DEFEND reclaim
            #   -> only then arm the original LIMIT for exactly the next 1H bar
            #   -> no retest in that bar means the setup expires.
            # The confirmation bar itself can never fill the post-confirmation
            # LIMIT, which keeps the path strictly causal.
            zone_low = float(min(zone))
            zone_high = float(max(zone))
            retest_window_bars = 1
            interaction_idx: Optional[int] = None

            for index in range(min(wait_limit, len(data))):
                try:
                    high, low, close, timestamp = self._read_bar(data.iloc[index])
                except ValueError as exc:
                    return self._result(
                        "INVALID_DATA",
                        message=str(exc),
                        entry_execution_model=entry_execution_model,
                    )

                touched_entry = low <= entry if action == "LONG" else high >= entry
                if touched_entry:
                    interaction_idx = index
                    interaction_time = timestamp
                    state = self._entry_close_state(
                        action, close, zone_low, zone_high
                    )

                    if state == "FULL_DEFEND":
                        confirmation_idx = index
                        confirmation_type = "IMMEDIATE_DEFEND"
                    elif state == "ADVERSE_SIDE":
                        reclaim_idx = index + 1
                        if reclaim_idx >= len(data):
                            return self._result(
                                "DATA_TRUNCATED",
                                message=(
                                    "首次触碰后收盘穿越 entry zone，但执行数据不足以"
                                    "判断下一根 1H 是否 fast reclaim"
                                ),
                                entry_execution_model=entry_execution_model,
                                interaction_time=interaction_time,
                                confirmation_type="FAST_RECLAIM_PENDING",
                                retest_window_bars=retest_window_bars,
                            )
                        try:
                            _, _, reclaim_close, reclaim_time = self._read_bar(
                                data.iloc[reclaim_idx]
                            )
                        except ValueError as exc:
                            return self._result(
                                "INVALID_DATA",
                                message=str(exc),
                                entry_execution_model=entry_execution_model,
                                interaction_time=interaction_time,
                            )
                        reclaim_state = self._entry_close_state(
                            action, reclaim_close, zone_low, zone_high
                        )
                        if reclaim_state != "FULL_DEFEND":
                            return self._result(
                                "TIMING_REJECTED",
                                message=(
                                    "首次触碰后收盘位于 adverse side，且下一根 1H "
                                    "未完整 reclaim，取消该 setup"
                                ),
                                entry_execution_model=entry_execution_model,
                                interaction_time=interaction_time,
                                confirmation_time=reclaim_time,
                                confirmation_type="FAST_RECLAIM_FAILED",
                                retest_window_bars=retest_window_bars,
                            )
                        confirmation_idx = reclaim_idx
                        confirmation_type = "FAST_RECLAIM"
                    else:
                        return self._result(
                            "TIMING_REJECTED",
                            message=(
                                "首次触碰 1H 收盘仍停留在 entry zone 内，"
                                "没有形成完整 defend/reclaim"
                            ),
                            entry_execution_model=entry_execution_model,
                            interaction_time=interaction_time,
                            confirmation_time=timestamp,
                            confirmation_type="INSIDE_ZONE_UNRESOLVED",
                            retest_window_bars=retest_window_bars,
                        )

                    confirmation_time = str(data.iloc[confirmation_idx]["datetime"])
                    retest_idx = confirmation_idx + 1
                    if retest_idx >= len(data):
                        return self._result(
                            "DATA_TRUNCATED",
                            message=(
                                "确认已成立，但执行数据不足以覆盖后续 1H retest window"
                            ),
                            entry_execution_model=entry_execution_model,
                            interaction_time=interaction_time,
                            confirmation_time=confirmation_time,
                            confirmation_type=confirmation_type,
                            retest_window_bars=retest_window_bars,
                        )

                    try:
                        retest_high, retest_low, _, retest_time = self._read_bar(
                            data.iloc[retest_idx]
                        )
                    except ValueError as exc:
                        return self._result(
                            "INVALID_DATA",
                            message=str(exc),
                            entry_execution_model=entry_execution_model,
                            interaction_time=interaction_time,
                            confirmation_time=confirmation_time,
                            confirmation_type=confirmation_type,
                            retest_window_bars=retest_window_bars,
                        )

                    retested = (
                        retest_low <= entry
                        if action == "LONG"
                        else retest_high >= entry
                    )
                    if not retested:
                        return self._result(
                            "CONFIRMED_RETEST_UNFILLED",
                            message=(
                                "1H defend/reclaim 已确认，但下一根 1H 未回踩原结构 entry；"
                                "不追价，setup 失效"
                            ),
                            entry_execution_model=entry_execution_model,
                            interaction_time=interaction_time,
                            confirmation_time=confirmation_time,
                            confirmation_type=confirmation_type,
                            retest_window_bars=retest_window_bars,
                        )

                    fill_idx = retest_idx
                    break

                if break_level is not None and signal_bar_closed(timestamp):
                    if self._invalid_close(action, close, break_level):
                        invalid_streak += 1
                        if invalid_streak >= confirm_bars:
                            return self._result(
                                "BREAKOUT_INVALIDATED",
                                cancel_time=str(timestamp),
                                message=(
                                    f"{timestamp} 连续{confirm_bars}个信号周期"
                                    "收盘失效，取消等待确认的 setup"
                                ),
                                entry_execution_model=entry_execution_model,
                            )
                    else:
                        invalid_streak = 0

            if interaction_idx is None:
                # Fall through to the common unfilled/expiry handling below.
                fill_idx = None
        else:
            for index in range(
                min(
                    wait_limit,
                    len(data),
                )
            ):
                try:
                    high, low, close, timestamp = (
                        self._read_bar(
                            data.iloc[index]
                        )
                    )
                except ValueError as exc:
                    return self._result(
                        "INVALID_DATA",
                        message=str(exc),
                    )

                touched_entry = (
                    low <= entry
                    if action == "LONG"
                    else high >= entry
                )

                if touched_entry:
                    fill_idx = index
                    break

                if break_level is not None and signal_bar_closed(timestamp):
                    if self._invalid_close(
                        action,
                        close,
                        break_level,
                    ):
                        invalid_streak += 1

                        if invalid_streak >= confirm_bars:
                            return self._result(
                                "BREAKOUT_INVALIDATED",
                                cancel_time=str(timestamp),
                                message=(
                                    f"{timestamp} "
                                    f"连续{confirm_bars}个信号周期"
                                    "收盘失效，取消挂单"
                                ),
                            )
                    else:
                        invalid_streak = 0

        if fill_idx is None:
            if len(data) < wait_limit:
                return self._result(
                    "DATA_TRUNCATED",
                    message=(
                        "执行数据不足以覆盖完整挂单窗口，"
                        "无法判定订单是否真正过期"
                    ),
                )

            return self._result(
                "EXPIRED_UNFILLED",
                cancel_time=str(data.iloc[wait_limit - 1]["datetime"]),
                message=(
                    "等待首次结构触碰的有效窗口内未触发"
                    if confirmed_retest_mode
                    else "挂单在有效窗口内未成交"
                ),
                entry_execution_model=entry_execution_model,
                interaction_time=interaction_time,
                confirmation_time=confirmation_time,
                confirmation_type=confirmation_type,
                retest_window_bars=retest_window_bars,
            )

        fill_high, fill_low, fill_close, fill_time = (
            self._read_bar(data.iloc[fill_idx])
        )
        fill_open = float(data.iloc[fill_idx]["open"])
        if order_type == "LIMIT":
            # A resting limit order fills at the opening price if it gaps
            # favorably through the limit, not at an artificially worse limit.
            if (action == "LONG" and fill_open <= entry) or (
                action == "SHORT" and fill_open >= entry
            ):
                entry = fill_open
            # A bar opening past the protective stop cannot be priced with a
            # valid initial SL; do not silently invent a -1R fill.
            if (action == "LONG" and entry <= initial_sl) or (
                action == "SHORT" and entry >= initial_sl
            ):
                return self._result(
                    "GAP_THROUGH_STOP_UNRESOLVED",
                    message="挂单价格在开盘跳空时已越过止损，无法可靠重建入场风险",
                    entry_execution_model=entry_execution_model,
                )
        initial_risk = abs(entry - initial_sl)
        actual_quantity = self._number(
            getattr(metrics, "position_quantity", 0.0), 0.0
        )
        quantity_source = "RISK_METRICS_POSITION_QUANTITY"
        if actual_quantity <= 0:
            # Compatibility with old synthetic research fixtures; all
            # production plans should carry explicit position quantity.
            actual_quantity = risk_usd / initial_risk
            quantity_source = "INFERRED_FROM_RISK_METRICS_COMPATIBILITY"
        risk_usd = actual_quantity * initial_risk
        execution_events: List[Dict[str, Any]] = [{
            "type": "LIMIT_FILLED" if order_type == "LIMIT" else "MARKET_FILLED",
            "timestamp": str(fill_time),
            "price": float(entry),
            "quantity": float(actual_quantity),
            "fraction": 1.0,
            "remaining_fraction": 1.0,
            "net_r_contribution_before_cost": 0.0,
        }]

        same_bar_stop = (
            fill_low <= initial_sl
            if action == "LONG"
            else fill_high >= initial_sl
        )

        fill_target1_hit = (
            fill_high >= target1
            if action == "LONG"
            else fill_low <= target1
        )
        fill_target2_hit = (
            target2 is not None
            and (
                fill_high >= target2
                if action == "LONG"
                else fill_low <= target2
            )
        )
        fill_target3_hit = (
            target3 is not None
            and (
                fill_high >= target3
                if action == "LONG"
                else fill_low <= target3
            )
        )
        same_bar_ambiguous = bool(
            same_bar_stop
            or fill_target1_hit
            or fill_target2_hit
            or fill_target3_hit
        )

        if same_bar_stop:
            return self._finalize(
                "STOPPED_OUT",
                entry=entry,
                exit_price=initial_sl,
                risk_usd=risk_usd,
                realized_r=-1.0,
                mfe_r=0.0,
                mae_r=1.0,
                fill_time=fill_time,
                exit_time=fill_time,
                remaining=0.0,
                active_bar_count=1,
                cost_usd=self._cost(plan),
                position_quantity=actual_quantity,
                position_quantity_source=quantity_source,
                initial_stop_loss=initial_sl,
                event_id=event_id,
                event_type=event_type,
                same_bar_ambiguous=True,
                same_bar_policy=same_bar_policy,
                entry_execution_model=entry_execution_model,
                interaction_time=interaction_time,
                confirmation_time=confirmation_time,
                confirmation_type=confirmation_type,
                retest_window_bars=retest_window_bars,
                execution_events=execution_events + [{
                    "type": "INITIAL_STOP",
                    "timestamp": str(fill_time), "price": float(initial_sl),
                    "fraction": 1.0, "remaining_fraction": 0.0,
                    "quantity": float(actual_quantity),
                    "net_r_contribution_before_cost": -1.0,
                }],
                message=(
                    "成交 Bar 同时触及初始止损，"
                    "按保守规则止损"
                ),
            )

        current_stop = initial_sl
        remaining = 1.0
        realized_r = 0.0
        mfe_r = max(
            0.0,
            r_at(fill_close),
        )
        mae_r = max(
            0.0,
            -r_at(
                fill_low
                if action == "LONG"
                else fill_high
            ),
        )

        tp1_done = False
        tp2_done = False
        tp3_done = False
        be_armed = False

        last_exit_price = entry
        last_exit_time = fill_time
        current_bar_timestamp = fill_time
        status = "HOLDING_TIMEOUT"
        processed_bars = 1
        post_fill_invalid_streak = 0

        def realize(
            price: float,
            portion: float,
            *,
            reason: str = "POSITION_EXIT",
        ) -> None:
            nonlocal remaining
            nonlocal realized_r
            nonlocal last_exit_price

            portion = min(
                max(float(portion), 0.0),
                remaining,
            )

            if portion <= self.EPS:
                return

            contribution = r_at(price) * portion
            realized_r += contribution

            remaining -= portion
            last_exit_price = float(price)
            execution_events.append({
                "type": reason,
                "timestamp": str(current_bar_timestamp),
                "price": float(price),
                "fraction": float(portion),
                "quantity": float(actual_quantity * portion),
                "remaining_fraction": round(max(0.0, remaining), 10),
                "net_r_contribution_before_cost": round(contribution, 10),
            })

        def tighten(
            r_multiple: float,
            reason: str = "STOP_TIGHTENED",
        ) -> None:
            nonlocal current_stop

            previous = current_stop
            candidate = price_at(r_multiple)

            if action == "LONG":
                current_stop = max(
                    current_stop,
                    candidate,
                )
            else:
                current_stop = min(
                    current_stop,
                    candidate,
                )
            if abs(current_stop - previous) > 1e-12:
                execution_events.append({
                    "type": reason,
                    "timestamp": str(current_bar_timestamp),
                    "previous_stop": float(previous),
                    "new_stop": float(current_stop),
                    "new_stop_r": round(r_at(current_stop), 10),
                    "remaining_fraction": round(remaining, 10),
                })

        holding = data.iloc[
            fill_idx : fill_idx + hold_limit
        ]

        for held_count, (_, bar) in enumerate(
            holding.iterrows(),
            start=1,
        ):
            processed_bars = held_count

            try:
                high, low, close, timestamp = (
                    self._read_bar(bar)
                )
            except ValueError as exc:
                return self._result(
                    "INVALID_DATA",
                    message=str(exc),
                )

            current_bar_timestamp = timestamp

            # LIMIT fills have unknown intrabar path, so the fill bar remains
            # conservative. MARKET momentum fills occur at the bar open; the
            # rest of that bar is therefore valid post-fill price action.
            if held_count == 1 and order_type != "MARKET":
                continue

            # The 1H OPEN is chronologically known before the hour's
            # unknown high/low path. If it gaps favorably THROUGH a target,
            # settle the resting target at the OPEN before checking lows/highs.
            # By contrast, if it opens through the active stop, the stop
            # executes first at the opening price. Never infer the ordering
            # of *intrabar* target/stop crosses from OHLC.
            opening_price = float(bar["open"])
            opening_stop = (
                opening_price <= current_stop if action == "LONG"
                else opening_price >= current_stop
            )
            if not opening_stop:
                favorable_open = r_at(opening_price)
                mfe_r = max(mfe_r, favorable_open, 0.0)
                if not tp1_done and (
                    opening_price >= target1 if action == "LONG"
                    else opening_price <= target1
                ):
                    tp1_done = True
                    realize(opening_price, self.tp1_ratio, reason="FIXED_1R_PARTIAL")
                    last_exit_time = timestamp
                    tighten(-self.entry_protection_buffer_r, "FIXED_1R_PROTECTION")
                    be_armed = True
                if target2 is not None and not tp2_done and remaining > self.EPS and (
                    opening_price >= target2 if action == "LONG"
                    else opening_price <= target2
                ):
                    tp2_done = True
                    realize(opening_price, self.tp2_ratio, reason="STRUCTURAL_TP1_PARTIAL")
                    last_exit_time = timestamp
                if target3 is not None and not tp3_done and remaining > self.EPS and (
                    opening_price >= target3 if action == "LONG"
                    else opening_price <= target3
                ):
                    tp3_done = True
                    tighten(r_at(target2)-self.target_trail_buffer_r,
                            "STRUCTURAL_TP2_TRAIL")
                if remaining <= self.EPS:
                    status = "TARGET_HIT"
                    break

            # For unknown intrabar ordering, conservatively test the active
            # stop before crediting targets hit *during* the same candle.
            stop_hit = (
                low <= current_stop
                if action == "LONG"
                else high >= current_stop
            )

            target1_hit_in_bar = (
                not tp1_done
                and (
                    high >= target1
                    if action == "LONG"
                    else low <= target1
                )
            )
            target2_hit_in_bar = (
                target2 is not None
                and not tp2_done
                and (
                    high >= target2
                    if action == "LONG"
                    else low <= target2
                )
            )
            target3_hit_in_bar = (
                target3 is not None
                and not tp3_done
                and (
                    high >= target3
                    if action == "LONG"
                    else low <= target3
                )
            )

            if stop_hit:
                same_bar_ambiguous = bool(
                    same_bar_ambiguous
                    or target1_hit_in_bar
                    or target2_hit_in_bar
                    or target3_hit_in_bar
                )

                opening = self._number(bar.get("open"), current_stop)
                if opening <= 0:
                    opening = current_stop
                stop_fill = (
                    min(current_stop, opening)
                    if action == "LONG"
                    else max(current_stop, opening)
                )
                mfe_r = max(mfe_r, r_at(stop_fill), 0.0)
                mae_r = max(mae_r, -r_at(stop_fill), 0.0)
                realize(stop_fill, remaining, reason=(
                    "PROTECTION_STOP" if (tp1_done or be_armed) else "INITIAL_STOP"
                ))

                last_exit_time = timestamp

                if tp3_done:
                    status = "TP2_PROFIT_RUN"
                elif tp2_done:
                    status = "TP2_PROFIT_RUN"
                elif tp1_done or be_armed:
                    status = "PROTECTION_STOP"
                else:
                    status = "STOPPED_OUT"

                break

            favorable = (
                high
                if action == "LONG"
                else low
            )

            adverse = (
                low
                if action == "LONG"
                else high
            )

            mfe_r = max(
                mfe_r,
                r_at(favorable),
                0.0,
            )

            mae_r = max(
                mae_r,
                -r_at(adverse),
                0.0,
            )

            if not tp1_done:
                hit_tp1 = (
                    high >= target1
                    if action == "LONG"
                    else low <= target1
                )

                if hit_tp1:
                    tp1_done = True

                    realize(
                        max(target1, float(bar["open"])) if action == "LONG"
                        else min(target1, float(bar["open"])),
                        self.tp1_ratio,
                        reason="FIXED_1R_PARTIAL",
                    )

                    last_exit_time = timestamp
                    # v22: after +1R, protect the trade while still leaving
                    # normal swing retracement room.  For LONG this is below
                    # entry; for SHORT the symmetric price lies above entry.
                    tighten(-self.entry_protection_buffer_r, "FIXED_1R_PROTECTION")
                    be_armed = True

            hit_tp2 = (
                target2 is not None
                and (
                    high >= target2
                    if action == "LONG"
                    else low <= target2
                )
            )

            if (
                remaining > self.EPS
                and not tp2_done
                and hit_tp2
            ):
                tp2_done = True

                realize(
                    max(target2, float(bar["open"])) if action == "LONG"
                    else min(target2, float(bar["open"])),
                    self.tp2_ratio,
                    reason="STRUCTURAL_TP1_PARTIAL",
                )

                last_exit_time = timestamp
                # Structural TP1 takes the configured partial.  Keep the
                # existing post-1R protection stop until structural TP2 is
                # actually reached; do not over-tighten the runner here.

            hit_tp3 = (
                target3 is not None
                and (
                    high >= target3
                    if action == "LONG"
                    else low <= target3
                )
            )
            if (
                remaining > self.EPS
                and not tp3_done
                and hit_tp3
            ):
                tp3_done = True
                # v22: structural TP2 is a runner-management milestone.
                # Do not force-close the remaining position.  Instead trail
                # the stop to just behind structural TP1.
                tighten(
                    r_at(target2)
                    - self.target_trail_buffer_r,
                    "STRUCTURAL_TP2_TRAIL",
                )

            if remaining <= self.EPS:
                status = (
                    "TARGET_HIT"
                    if tp3_done
                    else (
                        "TP2_PROFIT_RUN"
                        if tp2_done
                        else "TP1_PROFIT_LOCKED"
                    )
                )
                break

            if break_level is not None and signal_bar_closed(timestamp):
                if self._invalid_close(
                    action,
                    close,
                    break_level,
                ):
                    post_fill_invalid_streak += 1

                    if (
                        post_fill_invalid_streak
                        >= confirm_bars
                    ):
                        realize(
                            close,
                            remaining,
                            reason="STRUCTURE_INVALIDATION_EXIT",
                        )
                        last_exit_time = timestamp
                        status = "BREAKOUT_FAILED"
                        break
                else:
                    post_fill_invalid_streak = 0

            if mfe_r >= 1.0 and not be_armed:
                tighten(-self.entry_protection_buffer_r, "FIXED_1R_PROTECTION")
                be_armed = True

            if mfe_r >= 5.0:
                tighten(3.5, "MFE_TRAIL")

            if mfe_r >= 8.0:
                tighten(6.0, "MFE_TRAIL")

            if mfe_r >= 12.0:
                tighten(9.5, "MFE_TRAIL")

            if (
                held_count >= stagnant_limit
                and mfe_r < self.STAGNANT_MFE_R
            ):
                realize(
                    close,
                    remaining,
                    reason="STAGNATION_EXIT",
                )
                last_exit_time = timestamp
                status = "STAGNANT_EXIT"
                break

        if (
            remaining > self.EPS
            and len(holding) < hold_limit
        ):
            return self._finalize(
                "DATA_TRUNCATED",
                entry=entry,
                exit_price=last_exit_price,
                risk_usd=risk_usd,
                realized_r=realized_r,
                mfe_r=mfe_r,
                mae_r=mae_r,
                fill_time=fill_time,
                exit_time=None,
                remaining=remaining,
                active_bar_count=processed_bars,
                cost_usd=self._cost(plan),
                position_quantity=actual_quantity,
                position_quantity_source=quantity_source,
                initial_stop_loss=initial_sl,
                event_id=event_id,
                event_type=event_type,
                same_bar_ambiguous=same_bar_ambiguous,
                same_bar_policy=same_bar_policy,
                entry_execution_model=entry_execution_model,
                interaction_time=interaction_time,
                confirmation_time=confirmation_time,
                confirmation_type=confirmation_type,
                retest_window_bars=retest_window_bars,
                execution_events=execution_events,
                fixed_1r_trigger_hit=be_armed,
                structural_tp1_hit=tp2_done,
                structural_tp2_hit=tp3_done,
                message="执行数据不足以覆盖完整持仓窗口，结果不纳入已完成交易统计",
            )

        if remaining > self.EPS:
            final_bar = holding.iloc[-1]

            _, _, final_close, final_time = (
                self._read_bar(final_bar)
            )

            mfe_r = max(
                mfe_r,
                r_at(final_close),
                0.0,
            )

            current_bar_timestamp = final_time
            realize(
                final_close,
                remaining,
                reason="TIME_EXIT",
            )

            last_exit_price = final_close
            last_exit_time = final_time

            if (
                status == "HOLDING_TIMEOUT"
                and tp3_done
            ):
                status = "TP2_TIMEOUT_CLOSE"
            elif (
                status == "HOLDING_TIMEOUT"
                and tp2_done
            ):
                status = "TP2_TIMEOUT_CLOSE"
            elif (
                status == "HOLDING_TIMEOUT"
                and tp1_done
            ):
                status = "TP_TIMEOUT_CLOSE"

        return self._finalize(
            status,
            entry=entry,
            exit_price=last_exit_price,
            risk_usd=risk_usd,
            realized_r=realized_r,
            mfe_r=mfe_r,
            mae_r=mae_r,
            fill_time=fill_time,
            exit_time=last_exit_time,
            remaining=remaining,
            active_bar_count=processed_bars,
            cost_usd=self._cost(plan),
            position_quantity=actual_quantity,
            position_quantity_source=quantity_source,
            initial_stop_loss=initial_sl,
            event_id=event_id,
            event_type=event_type,
            same_bar_ambiguous=same_bar_ambiguous,
            same_bar_policy=same_bar_policy,
            entry_execution_model=entry_execution_model,
            interaction_time=interaction_time,
            confirmation_time=confirmation_time,
            confirmation_type=confirmation_type,
            retest_window_bars=retest_window_bars,
            execution_events=execution_events,
            fixed_1r_trigger_hit=be_armed,
            structural_tp1_hit=tp2_done,
            structural_tp2_hit=tp3_done,
        )


__all__ = [
    "SWING_EVALUATOR_VERSION",
    "SwingTradeEvaluator",
]
