from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from agent.schemas import TradePlan


class TradeEvaluator:
    """交易计划撮合与验真引擎。

    撮合采用保守且确定的 Bar 级因果顺序：

    1. 先检查本 Bar 是否触发上一 Bar 已生效的止损；
    2. 未止损时，再检查本 Bar 的最大顺行价格及阶梯止盈；
    3. 本 Bar 产生的新止损只从下一根 Bar 开始生效；
    4. 最后在 Bar 收盘时检查动能衰竭退出。

    所有已实现收益均直接由退出点位相对初始风险距离计算，绝不从
    美元盈亏、仓位名义价值或调整后的仓位规模反推 R 倍数。
    """

    _ABSOLUTE_MAX_HOLD_BARS = 36
    _STAGNANT_CHECK_BAR = 16
    _STAGNANT_MFE_R = 0.5
    _EPSILON = 1e-12

    def __init__(
        self,
        max_wait_bars: int = 12,
        max_hold_bars: int = 36,
        tp1_ratio: float = 0.35,
        tp2_ratio: float = 0.35,
    ):
        # 允许调用方缩短时限，但最长持仓硬性限制为 36 根 15m Bar。
        self.max_wait_bars = max(0, int(max_wait_bars))
        self.max_hold_bars = min(
            max(0, int(max_hold_bars)), self._ABSOLUTE_MAX_HOLD_BARS
        )
        self.tp1_ratio = float(tp1_ratio)
        self.tp2_ratio = float(tp2_ratio)

    def evaluate(
        self, plan: TradePlan, future_df_15m: pd.DataFrame
    ) -> Dict[str, Any]:
        """撮合一个交易计划并返回最终交易结果。"""

        def result(
            status: str,
            r_multiple: float = 0.0,
            pnl_usd: float = 0.0,
            fill_price: float = 0.0,
            exit_price: float = 0.0,
            message: str = "",
            fill_time: Optional[str] = None,
            exit_time: Optional[str] = None,
        ) -> Dict[str, Any]:
            payload: Dict[str, Any] = {
                "status": status,
                "r_multiple": r_multiple,
                "pnl_usd": pnl_usd,
                "fill_price": fill_price,
                "exit_price": exit_price,
                "message": message,
            }
            if fill_time is not None:
                payload["fill_time"] = fill_time
            if exit_time is not None:
                payload["exit_time"] = exit_time
            return payload

        try:
            action = str(plan.plan.action).upper()
        except (AttributeError, TypeError, ValueError):
            return result("INVALID_PLAN", message="交易计划结构异常")

        if action == "WAIT":
            return result("SKIPPED_WAIT", message="策略给出观望信号")

        if action not in {"LONG", "SHORT"}:
            return result("INVALID_PLAN", message="交易方向必须为 LONG、SHORT 或 WAIT")

        if future_df_15m is None or future_df_15m.empty:
            return result("NO_DATA", message="未来数据为空")

        required_columns = {"datetime", "high", "low", "close"}
        missing_columns = required_columns.difference(future_df_15m.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            return result("INVALID_DATA", message=f"未来数据缺少字段: {missing}")

        if not self._ratios_are_valid():
            return result(
                "INVALID_PLAN",
                message="止盈比例必须为有限非负数，且 tp1_ratio + tp2_ratio <= 1",
            )

        try:
            entry_zone = plan.plan.entry_zone
            if entry_zone is None or len(entry_zone) < 2:
                return result("INVALID_PLAN", message="缺少入场区间")

            # 沿用原策略定义：多单取区间上沿，空单取区间下沿。
            entry_price = float(entry_zone[1] if action == "LONG" else entry_zone[0])
            initial_sl = float(plan.plan.stop_loss)

            risk_metrics = getattr(plan.plan, "risk_metrics", None)
            risk_amount = float(
                risk_metrics.risk_amount_usd if risk_metrics is not None else 100.0
            )
        except (AttributeError, TypeError, ValueError, IndexError):
            return result("INVALID_PLAN", message="入场价、止损价或风险金额无效")

        if not all(
            math.isfinite(value) for value in (entry_price, initial_sl, risk_amount)
        ):
            return result("INVALID_PLAN", message="入场价、止损价或风险金额必须为有限数值")
        if entry_price <= 0 or initial_sl <= 0 or risk_amount < 0:
            return result("INVALID_PLAN", message="入场价、止损价必须为正，风险金额不得为负")

        if action == "LONG" and initial_sl >= entry_price:
            return result("INVALID_PLAN", message="多单止损异常")
        if action == "SHORT" and initial_sl <= entry_price:
            return result("INVALID_PLAN", message="空单止损异常")

        initial_risk_dist = abs(entry_price - initial_sl)
        if not math.isfinite(initial_risk_dist) or initial_risk_dist <= 0:
            return result("INVALID_PLAN", message="止损距离为零或无效")

        direction = 1.0 if action == "LONG" else -1.0

        def price_at_r(r_multiple: float) -> float:
            # 内部计算不做价格舍入，避免阶梯价舍入后与记账 R 口径错位。
            return entry_price + direction * initial_risk_dist * r_multiple

        def r_at_price(price: float) -> float:
            return direction * (price - entry_price) / initial_risk_dist

        def read_bar(bar: pd.Series) -> Tuple[float, float, float, str]:
            try:
                high = float(bar["high"])
                low = float(bar["low"])
                close = float(bar["close"])
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError("K 线价格字段无法转换为数值") from exc

            if not all(math.isfinite(value) for value in (high, low, close)):
                raise ValueError("K 线包含 NaN 或无穷价格")
            if low > high:
                raise ValueError("K 线 low 高于 high")
            return high, low, close, str(bar["datetime"])

        # 1. 挂单撮合。
        filled = False
        fill_bar_idx = -1
        fill_time: Optional[str] = None
        fill_bar_close = entry_price

        wait_limit = min(self.max_wait_bars, len(future_df_15m))
        for i in range(wait_limit):
            try:
                bar_high, bar_low, bar_close, bar_time = read_bar(
                    future_df_15m.iloc[i]
                )
            except ValueError as exc:
                return result("INVALID_DATA", message=str(exc))

            touched_entry = (
                bar_low <= entry_price if action == "LONG" else bar_high >= entry_price
            )
            if not touched_entry:
                continue

            filled = True
            fill_bar_idx = i
            fill_time = bar_time
            fill_bar_close = bar_close

            # 入场 Bar 内的 high/low 先后顺序不可知，不用它做阶梯追踪。
            # 但收盘已越过初始止损时，按原有保守规则认定初始止损成交。
            closed_beyond_stop = (
                bar_close <= initial_sl
                if action == "LONG"
                else bar_close >= initial_sl
            )
            if closed_beyond_stop:
                stopped_r = r_at_price(initial_sl)
                stopped_r = round(stopped_r, 10)
                pnl = round(stopped_r * risk_amount, 2)
                return result(
                    "STOPPED_OUT",
                    r_multiple=round(stopped_r, 2),
                    pnl_usd=pnl,
                    fill_price=round(entry_price, 2),
                    exit_price=round(initial_sl, 2),
                    fill_time=fill_time,
                    exit_time=fill_time,
                    message=f"STOPPED_OUT | 收益: {stopped_r:+.2f}R (${pnl:+,.2f})",
                )
            break

        if not filled:
            return result("EXPIRED_UNFILLED", message="挂单超时未成交，撤单失效")

        # 2. 持仓状态。分批比例均指初始仓位比例，而非剩余仓位比例。
        current_stop = initial_sl
        remaining_position = 1.0
        realized_r = 0.0
        max_favorable_r = max(0.0, r_at_price(fill_bar_close))

        tier_1_0_hit = False
        tier_1_8_hit = False
        tier_3_0_hit = False
        tier_5_0_hit = False
        tier_8_0_hit = False
        tier_12_0_hit = False

        last_exit_price = entry_price
        last_exit_time = fill_time
        final_status = "HOLDING_TIMEOUT"

        def realize(exit_price: float, portion_ratio: float) -> None:
            """严格按物理点位和初始仓位比例累计已实现 R。"""
            nonlocal realized_r, remaining_position, last_exit_price
            portion = min(max(portion_ratio, 0.0), remaining_position)
            if portion <= self._EPSILON:
                return

            # 核心不变量：realized_r += 点位 R * 初始仓位平仓比例。
            realized_r += r_at_price(exit_price) * portion
            remaining_position = max(0.0, remaining_position - portion)
            last_exit_price = exit_price

        def tighten_stop(candidate_r: float) -> None:
            nonlocal current_stop
            candidate = price_at_r(candidate_r)
            if action == "LONG":
                current_stop = max(current_stop, candidate)
            else:
                current_stop = min(current_stop, candidate)

        holding_bars = future_df_15m.iloc[
            fill_bar_idx + 1 : fill_bar_idx + 1 + self.max_hold_bars
        ]

        for held_bar_count, (_, bar) in enumerate(
            holding_bars.iterrows(), start=1
        ):
            try:
                bar_high, bar_low, bar_close, bar_time = read_bar(bar)
            except ValueError as exc:
                return result("INVALID_DATA", message=str(exc))

            # A. 只检查进入本 Bar 前已经生效的止损。
            stop_was_hit = (
                bar_low <= current_stop
                if action == "LONG"
                else bar_high >= current_stop
            )
            if stop_was_hit:
                realize(current_stop, remaining_position)
                last_exit_time = bar_time

                if tier_3_0_hit:
                    final_status = "TP2_PROFIT_RUN"
                elif tier_1_8_hit:
                    final_status = "TP1_PROFIT_LOCKED"
                elif tier_1_0_hit:
                    final_status = "BREAK_EVEN"
                else:
                    final_status = "STOPPED_OUT"
                break

            # B. 止损未触发后，才允许使用本 Bar 的顺行极值。
            favorable_price = bar_high if action == "LONG" else bar_low
            favorable_r = r_at_price(favorable_price)
            max_favorable_r = max(max_favorable_r, favorable_r, 0.0)

            # 按阈值从低到高推进，确保止损只能收紧、绝不回退。
            # 所有新止损均在本 Bar 结束后形成，下一根 Bar 才参与检查。
            if not tier_1_0_hit and favorable_r >= 1.0:
                tier_1_0_hit = True
                tighten_stop(0.05)

            if not tier_1_8_hit and favorable_r >= 1.8:
                tier_1_8_hit = True
                realize(price_at_r(1.8), self.tp1_ratio)
                last_exit_time = bar_time
                tighten_stop(1.0)

            if remaining_position <= self._EPSILON:
                final_status = "TP1_PROFIT_LOCKED"
                remaining_position = 0.0
                break

            if not tier_3_0_hit and favorable_r >= 3.0:
                tier_3_0_hit = True
                realize(price_at_r(3.0), self.tp2_ratio)
                last_exit_time = bar_time
                tighten_stop(2.0)

            if remaining_position <= self._EPSILON:
                final_status = "TP2_PROFIT_RUN"
                remaining_position = 0.0
                break

            if not tier_5_0_hit and favorable_r >= 5.0:
                tier_5_0_hit = True
                tighten_stop(3.5)

            if not tier_8_0_hit and favorable_r >= 8.0:
                tier_8_0_hit = True
                tighten_stop(6.0)

            if not tier_12_0_hit and favorable_r >= 12.0:
                tier_12_0_hit = True
                tighten_stop(9.5)

            # C. 满 16 根持仓 Bar 后，在收盘时清理从未达到 +0.5R 的仓位。
            if (
                held_bar_count >= self._STAGNANT_CHECK_BAR
                and max_favorable_r + self._EPSILON < self._STAGNANT_MFE_R
            ):
                realize(bar_close, remaining_position)
                last_exit_time = bar_time
                final_status = "STAGNANT_EXIT"
                break

        # 3. 数据耗尽或达到最长持仓周期时，剩余仓位按最后收盘价结算。
        if remaining_position > self._EPSILON:
            if holding_bars.empty:
                close_price = fill_bar_close
                close_time = fill_time
            else:
                try:
                    _, _, close_price, close_time = read_bar(holding_bars.iloc[-1])
                except ValueError as exc:
                    return result("INVALID_DATA", message=str(exc))

            realize(close_price, remaining_position)
            last_exit_time = close_time
            final_status = "TP_TIMEOUT_CLOSE" if tier_1_8_hit else "HOLDING_TIMEOUT"

            # 收盘价本身也是确定可达的顺行点位。
            max_favorable_r = max(max_favorable_r, r_at_price(close_price), 0.0)

        # 每个退出点位都不高于其发生前的 MFE，且平仓比例之和为 1，
        # 因而完整交易的 realized R 必须不大于 MFE。仅容忍浮点尾差。
        if realized_r > max_favorable_r + 1e-9:
            raise RuntimeError(
                "内部收益不变量被破坏: realized R 不得高于持仓期 MFE"
            )

        final_r = round(realized_r, 2)
        realized_pnl = round(realized_r * risk_amount, 2)

        return result(
            final_status,
            r_multiple=final_r,
            pnl_usd=realized_pnl,
            fill_price=round(entry_price, 2),
            exit_price=round(last_exit_price, 2),
            fill_time=fill_time,
            exit_time=last_exit_time,
            message=(
                f"{final_status} | 收益: {final_r:+.2f}R "
                f"(${realized_pnl:+,.2f})"
            ),
        )

    def _ratios_are_valid(self) -> bool:
        """校验两次止盈均为初始仓位占比，且不会超卖。"""
        ratios = (self.tp1_ratio, self.tp2_ratio)
        return (
            all(math.isfinite(value) and value >= 0.0 for value in ratios)
            and sum(ratios) <= 1.0 + self._EPSILON
        )
