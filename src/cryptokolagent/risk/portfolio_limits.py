"""Deterministic position sizing and account-risk constraints.

RiskManager consumes an already-defined trade geometry. It never discovers a
setup, changes direction, changes entry/stop/targets, or decides Recommendation
state. Its only job is to size the position and report whether exchange/account
constraints can support that geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Optional

from config.settings import settings


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(max(float(value), lower), upper)


def _floor_to_step(value: float, step: float) -> float:
    value = max(_finite(value), 0.0)
    step = max(_finite(step), 0.0)
    if step <= 0:
        return value
    return math.floor((value + 1e-15) / step) * step


@dataclass(frozen=True)
class CostModel:
    maker_fee_rate: float = 0.0002
    taker_fee_rate: float = 0.0004
    slippage_rate: float = 0.0002
    funding_rate: float = 0.0
    fixed_fee_usd: float = 0.0

    def estimate_per_unit(
        self,
        entry_price: float,
        stop_loss: float,
        *,
        order_type: str = "LIMIT",
        multiplier: float = 1.0,
    ) -> float:
        entry = max(_finite(entry_price), 0.0)
        stop = max(_finite(stop_loss), 0.0)
        multiplier = max(_finite(multiplier, 1.0), 1e-12)
        fee_rate = (
            max(_finite(self.maker_fee_rate), 0.0)
            if str(order_type).upper() == "LIMIT"
            else max(_finite(self.taker_fee_rate), 0.0)
        )
        exit_fee_rate = max(_finite(self.taker_fee_rate), 0.0)
        slippage = max(_finite(self.slippage_rate), 0.0)
        funding = max(_finite(self.funding_rate), 0.0)
        return multiplier * (
            entry * (fee_rate + slippage + funding)
            + stop * (exit_fee_rate + slippage)
        )


@dataclass(frozen=True)
class MarginTier:
    max_notional_usd: float = math.inf
    maintenance_margin_rate: float = 0.005


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str = "BTC/USDT"
    market_type: str = "PERPETUAL"
    margin_mode: str = "ISOLATED"
    contract_multiplier: float = 1.0
    quantity_step: float = 0.000001
    min_qty: float = 0.0
    min_notional_usd: float = 5.0
    price_tick: float = 0.01
    max_leverage: int = 3
    margin_tiers: tuple[MarginTier, ...] = field(
        default_factory=lambda: (MarginTier(),)
    )

    def tier_for_notional(self, notional_usd: float) -> MarginTier:
        value = max(_finite(notional_usd), 0.0)
        tiers = sorted(
            self.margin_tiers or (MarginTier(),),
            key=lambda tier: _finite(tier.max_notional_usd, math.inf),
        )
        for tier in tiers:
            cap = _finite(tier.max_notional_usd, math.inf)
            if not math.isfinite(cap) or value <= cap:
                return tier
        return tiers[-1]


@dataclass
class AccountState:
    equity: float = 10000.0
    available_balance: Optional[float] = None
    open_risk_usd: float = 0.0
    daily_realized_pnl_usd: float = 0.0

    def __post_init__(self) -> None:
        self.equity = max(_finite(self.equity), 0.0)
        if self.available_balance is None:
            self.available_balance = self.equity
        else:
            self.available_balance = max(_finite(self.available_balance), 0.0)
        self.open_risk_usd = max(_finite(self.open_risk_usd), 0.0)
        self.daily_realized_pnl_usd = _finite(self.daily_realized_pnl_usd)


@dataclass(frozen=True)
class RiskPolicy:
    risk_per_trade_fraction: float = 0.01
    max_open_risk_fraction: float = 0.05
    max_daily_loss_fraction: float = 0.05
    max_margin_fraction: float = 0.50
    max_position_notional_multiple: float = 3.0
    max_leverage: int = 3


class RiskManager:
    """Account-risk sizing for a pre-existing trade geometry."""

    def __init__(
        self,
        account_equity: float = 10000.0,
        *,
        account_state: Optional[AccountState] = None,
        instrument: Optional[InstrumentSpec] = None,
        cost_model: Optional[CostModel] = None,
        policy: Optional[RiskPolicy] = None,
    ) -> None:
        equity = max(_finite(account_equity), 0.0)
        if equity <= 0:
            raise ValueError("account_equity 必须大于0")

        self.account_state = account_state or AccountState(equity=equity)
        self.account_equity = self.account_state.equity
        self.instrument = instrument or InstrumentSpec(
            max_leverage=int(getattr(settings, "MAX_LEVERAGE", 3))
        )
        self.cost_model = cost_model or CostModel()
        self.policy = policy or RiskPolicy(
            risk_per_trade_fraction=_clamp(
                _finite(getattr(settings, "RISK_PER_TRADE_PERCENT", 1.0)) / 100.0,
                0.0,
                1.0,
            ),
            max_open_risk_fraction=_clamp(
                _finite(getattr(settings, "MAX_OPEN_RISK_PERCENT", 5.0)) / 100.0,
                0.0,
                1.0,
            ),
            max_daily_loss_fraction=_clamp(
                _finite(getattr(settings, "MAX_DAILY_LOSS_PERCENT", 5.0)) / 100.0,
                0.0,
                1.0,
            ),
            max_margin_fraction=_clamp(
                _finite(getattr(settings, "MAX_MARGIN_FRACTION", 0.50)),
                0.0,
                1.0,
            ),
            max_position_notional_multiple=max(
                _finite(getattr(settings, "MAX_POSITION_NOTIONAL_MULTIPLE", 3.0)),
                0.0,
            ),
            max_leverage=max(1, int(getattr(settings, "MAX_LEVERAGE", 3))),
        )

    # ------------------------------------------------------------------
    # Account state
    # ------------------------------------------------------------------

    def update_account_state(self, **values: Any) -> AccountState:
        payload = {
            "equity": self.account_state.equity,
            "available_balance": self.account_state.available_balance,
            "open_risk_usd": self.account_state.open_risk_usd,
            "daily_realized_pnl_usd": self.account_state.daily_realized_pnl_usd,
            **values,
        }
        self.account_state = AccountState(**payload)
        self.account_equity = self.account_state.equity
        return self.account_state

    def record_trade_result(self, pnl_usd: float) -> None:
        self.account_state.daily_realized_pnl_usd += _finite(pnl_usd)

    def reset_daily_limits(self) -> None:
        self.account_state.daily_realized_pnl_usd = 0.0

    # ------------------------------------------------------------------
    # Risk budget
    # ------------------------------------------------------------------

    def _risk_fraction(
        self,
        *,
        risk_pct: Optional[float],
        confidence_score: Optional[float],
    ) -> float:
        if risk_pct is not None:
            requested = _finite(risk_pct)
            # Accept either fraction (0.01) or percentage (1.0 -> 1%).
            if requested > 1.0:
                requested /= 100.0
            return _clamp(requested, 0.0, 1.0)

        base = _clamp(self.policy.risk_per_trade_fraction, 0.0, 1.0)
        if confidence_score is None:
            return base

        confidence = _clamp(_finite(confidence_score), 0.0, 1.0)
        # Confidence may only scale down risk; it never increases the configured
        # risk budget and never changes trade geometry.
        scale = 0.50 + 0.50 * confidence
        return base * scale

    def risk_budget(
        self,
        *,
        risk_pct: Optional[float] = None,
        confidence_score: Optional[float] = None,
    ) -> dict[str, float]:
        fraction = self._risk_fraction(
            risk_pct=risk_pct,
            confidence_score=confidence_score,
        )
        budget = self.account_state.equity * fraction
        return {
            "risk_budget_usd": round(budget, 8),
            "risk_pct": round(fraction, 10),
            "risk_pct_display": round(fraction * 100.0, 6),
        }

    def check_risk_limits(
        self,
        action: str,
        notional_usd: float,
        stop_risk_usd: float,
    ) -> dict[str, Any]:
        del action  # Direction is not used to invent a different risk policy.
        reasons: list[str] = []
        equity = max(self.account_state.equity, 1e-12)

        max_open_risk = equity * _clamp(
            self.policy.max_open_risk_fraction, 0.0, 1.0
        )
        if self.account_state.open_risk_usd + max(_finite(stop_risk_usd), 0.0) > max_open_risk + 1e-9:
            reasons.append("MAX_OPEN_RISK_EXCEEDED")

        max_daily_loss = equity * _clamp(
            self.policy.max_daily_loss_fraction, 0.0, 1.0
        )
        if self.account_state.daily_realized_pnl_usd < -max_daily_loss - 1e-9:
            reasons.append("MAX_DAILY_LOSS_EXCEEDED")

        max_notional = equity * max(self.policy.max_position_notional_multiple, 0.0)
        if max_notional > 0 and max(_finite(notional_usd), 0.0) > max_notional + 1e-9:
            reasons.append("MAX_POSITION_NOTIONAL_EXCEEDED")

        return {"allowed": not reasons, "reasons": reasons}

    # ------------------------------------------------------------------
    # Leverage helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _liquidation_price(
        entry: float,
        leverage: float,
        action: str,
        maintenance_margin_rate: float,
    ) -> float:
        leverage = max(_finite(leverage, 1.0), 1.0)
        mmr = max(_finite(maintenance_margin_rate), 0.0)
        if action == "LONG":
            return max(entry * (1.0 - 1.0 / leverage + mmr), 0.0)
        return entry * (1.0 + 1.0 / leverage - mmr)

    @staticmethod
    def _max_safe_leverage(
        entry: float,
        stop: float,
        action: str,
        maintenance_margin_rate: float,
        hard_cap: int,
    ) -> float:
        if entry <= 0:
            return 1.0
        stop_fraction = abs(entry - stop) / entry
        denominator = stop_fraction + max(_finite(maintenance_margin_rate), 0.0)
        if denominator <= 0:
            return float(max(hard_cap, 1))
        theoretical = 1.0 / denominator
        return max(1.0, min(theoretical, float(max(hard_cap, 1))))

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    def calculate_position(
        self,
        entry_price: float,
        stop_loss: float,
        action: str,
        style: str,
        *,
        confidence_score: Optional[float] = None,
        risk_pct: Optional[float] = None,
        order_type: str = "LIMIT",
        account_state: Optional[AccountState] = None,
        instrument: Optional[InstrumentSpec] = None,
        cost_model: Optional[CostModel] = None,
        margin_tier: Optional[MarginTier] = None,
        market_type: Optional[str] = None,
        margin_mode: Optional[str] = None,
        require_full_risk_budget: bool = False,
    ) -> dict[str, Any]:
        """Size a position without changing the supplied entry or stop.

        If require_full_risk_budget=True, never silently reduce the planned
        account risk because of margin/tier/leverage constraints. Reject the
        plan instead. Exchange quantity-step rounding is unavoidable and may
        result in a strictly smaller realized estimated loss than the budget.
        This is an estimated stop-risk budget, not a fill-loss guarantee.
        """

        if account_state is not None:
            self.account_state = account_state
            self.account_equity = account_state.equity

        spec = instrument or self.instrument
        requested_market = str(market_type or "").upper().strip()
        if requested_market == "FUTURES":
            requested_market = "PERPETUAL"
        requested_margin = str(margin_mode or "").upper().strip()
        if requested_market or requested_margin:
            spec = replace(
                spec,
                market_type=requested_market or spec.market_type,
                margin_mode=requested_margin or spec.margin_mode,
            )

        costs = cost_model or self.cost_model
        action_upper = str(action or "").upper().strip()
        style_upper = str(style or "").upper().strip()
        entry = _finite(entry_price)
        stop = _finite(stop_loss)
        market = str(spec.market_type or "PERPETUAL").upper().strip()
        if market == "FUTURES":
            market = "PERPETUAL"
        margin_mode_value = str(spec.margin_mode or "ISOLATED").upper().strip()

        budget = self.risk_budget(
            risk_pct=risk_pct,
            confidence_score=confidence_score,
        )

        empty = {
            **budget,
            "risk_amount_usd": 0.0,
            "position_size_btc": 0.0,
            "position_quantity": 0.0,
            "position_value_usd": 0.0,
            "notional_usd": 0.0,
            "required_margin_usd": 0.0,
            "effective_leverage": 0,
            "selected_leverage": 0,
            "max_safe_leverage": 0.0,
            "estimated_liquidation_price": 0.0,
            "is_liquidation_safe": False,
            "initial_stop_distance": 0.0,
            "actual_stop_risk_usd": 0.0,
            "estimated_cost_usd": 0.0,
            "margin_mode": margin_mode_value,
            "market_type": market,
            "rejection_reason": "",
            "note": "",
        }

        def reject(reason: str, note: str) -> dict[str, Any]:
            result = dict(empty)
            result["rejection_reason"] = reason
            result["note"] = note
            return result

        if action_upper not in {"LONG", "SHORT"}:
            return reject("INVALID_ACTION", "交易方向必须为 LONG 或 SHORT")
        if entry <= 0 or stop <= 0:
            return reject("INVALID_PRICE", "入场价和止损价必须为正")
        if action_upper == "LONG" and stop >= entry:
            return reject("INVALID_STOP_DIRECTION", "多单止损必须低于入场价")
        if action_upper == "SHORT" and stop <= entry:
            return reject("INVALID_STOP_DIRECTION", "空单止损必须高于入场价")
        if (style_upper == "SPOT" or market == "SPOT") and action_upper == "SHORT":
            return reject("SPOT_SHORT_NOT_SUPPORTED", "现货模式不允许裸空")

        distance = abs(entry - stop)
        multiplier = max(_finite(spec.contract_multiplier, 1.0), 1e-12)
        cost_per_unit = max(
            costs.estimate_per_unit(
                entry,
                stop,
                order_type=order_type,
                multiplier=multiplier,
            ),
            0.0,
        )
        fixed_fee = max(_finite(costs.fixed_fee_usd), 0.0)
        effective_risk_per_unit = distance * multiplier + cost_per_unit
        if effective_risk_per_unit <= 0:
            return reject("INVALID_RISK_DISTANCE", "止损风险距离无效")

        risk_budget_usd = max(_finite(budget["risk_budget_usd"]), 0.0)
        quantity = max(
            (risk_budget_usd - fixed_fee) / effective_risk_per_unit,
            0.0,
        )
        quantity = _floor_to_step(quantity, spec.quantity_step)

        min_qty = max(_finite(spec.min_qty), 0.0)
        if quantity < min_qty:
            return reject("BELOW_MIN_QTY", "按风险预算计算的数量低于最小下单量")

        notional = quantity * entry * multiplier
        min_notional = max(_finite(spec.min_notional_usd), 0.0)
        if notional < min_notional:
            return reject("BELOW_MIN_NOTIONAL", "按风险预算计算的名义价值低于交易所最小值")

        if market == "SPOT":
            available = max(_finite(self.account_state.available_balance), 0.0)
            if notional > available + 1e-9:
                quantity = _floor_to_step(
                    available / max(entry * multiplier, 1e-12),
                    spec.quantity_step,
                )
                notional = quantity * entry * multiplier
            if quantity < min_qty or notional < min_notional:
                return reject("INSUFFICIENT_SPOT_BALANCE", "现货余额不足")

            estimated_cost = quantity * cost_per_unit + (fixed_fee if quantity > 0 else 0.0)
            actual_stop_risk = quantity * distance * multiplier + estimated_cost
            limits = self.check_risk_limits(action_upper, notional, actual_stop_risk)
            rejection = "" if limits["allowed"] else "RISK_LIMIT:" + ",".join(limits["reasons"])
            return {
                **budget,
                "risk_amount_usd": round(quantity * distance * multiplier, 8),
                "position_size_btc": round(quantity, 10),
                "position_quantity": round(quantity, 10),
                "position_value_usd": round(notional, 8),
                "notional_usd": round(notional, 8),
                "required_margin_usd": round(notional, 8),
                "effective_leverage": 1,
                "selected_leverage": 1,
                "max_safe_leverage": 1.0,
                "estimated_liquidation_price": 0.0,
                "is_liquidation_safe": True,
                "initial_stop_distance": round(distance, 8),
                "actual_stop_risk_usd": round(actual_stop_risk, 8),
                "estimated_cost_usd": round(estimated_cost, 8),
                "margin_mode": "CASH",
                "market_type": "SPOT",
                "rejection_reason": rejection,
                "note": (
                    "结构止损固定，现货仓位按账户风险预算反推"
                    if not rejection
                    else f"未通过风险约束: {rejection}"
                ),
            }

        tier = margin_tier or spec.tier_for_notional(notional)
        tier_cap = _finite(tier.max_notional_usd, math.inf)
        if math.isfinite(tier_cap) and notional > tier_cap:
            if require_full_risk_budget:
                return reject(
                    "FIXED_RISK_TIER_LIMIT",
                    "名义仓位超过可用维持保证金档位；不能以缩小仓位代替固定账户风险",
                )
            quantity = _floor_to_step(
                tier_cap / max(entry * multiplier, 1e-12),
                spec.quantity_step,
            )
            notional = quantity * entry * multiplier
            tier = margin_tier or spec.tier_for_notional(notional)

        hard_cap = min(
            max(1, int(spec.max_leverage)),
            max(1, int(self.policy.max_leverage)),
        )
        max_safe = self._max_safe_leverage(
            entry,
            stop,
            action_upper,
            tier.maintenance_margin_rate,
            hard_cap,
        )

        available = max(_finite(self.account_state.available_balance), 0.0)
        margin_budget = available * _clamp(self.policy.max_margin_fraction, 0.0, 1.0)
        if margin_budget <= 0:
            return reject("INSUFFICIENT_MARGIN", "可用保证金为0")

        required_leverage = max(1.0, notional / max(margin_budget, 1e-12))
        if required_leverage > max_safe + 1e-12:
            if require_full_risk_budget:
                return reject(
                    "FIXED_RISK_LEVERAGE_LIMIT",
                    "维持预定3%止损风险所需杠杆超过保证金或强平安全限制；拒绝而不是降低仓位",
                )
            quantity = _floor_to_step(
                margin_budget * max_safe / max(entry * multiplier, 1e-12),
                spec.quantity_step,
            )
            notional = quantity * entry * multiplier
            required_leverage = max(1.0, notional / max(margin_budget, 1e-12))

        if quantity < min_qty or notional < min_notional:
            return reject(
                "INSUFFICIENT_MARGIN_WITH_SAFE_LEVERAGE",
                "安全杠杆范围内无法满足最小下单约束",
            )

        selected_leverage = min(
            max(1, int(math.ceil(required_leverage - 1e-12))),
            max(1, int(math.floor(max_safe))),
        )
        if selected_leverage + 1e-12 < required_leverage:
            return reject(
                "INSUFFICIENT_MARGIN_WITH_SAFE_LEVERAGE",
                "所需杠杆超过结构止损允许的安全上限",
            )

        required_margin = notional / selected_leverage
        estimated_cost = quantity * cost_per_unit + (fixed_fee if quantity > 0 else 0.0)
        actual_stop_risk = quantity * distance * multiplier + estimated_cost
        # Sizing uses floor-to-step, so exact equality with the requested
        # account risk is often impossible. Permit no more than one tradable
        # quantity step of under-allocation (plus float rounding noise).
        # Cost is included in actual_stop_risk already: DO NOT add it twice.
        if require_full_risk_budget:
            step_risk = max(_finite(spec.quantity_step, 0.0), 0.0) * effective_risk_per_unit
            tolerance = max(1e-7, risk_budget_usd * 1e-9)
            if actual_stop_risk > risk_budget_usd + tolerance:
                return reject(
                    "FIXED_RISK_BUDGET_EXCEEDED",
                    "估计止损损失超过账户风险预算",
                )
            if risk_budget_usd - actual_stop_risk > step_risk + tolerance:
                return reject(
                    "FIXED_RISK_UNDERALLOCATED",
                    "账户风险低于目标超过一个最小交易数量步长；拒绝静默缩仓",
                )
        liquidation_price = self._liquidation_price(
            entry,
            float(selected_leverage),
            action_upper,
            tier.maintenance_margin_rate,
        )
        liquidation_safe = (
            liquidation_price < stop
            if action_upper == "LONG"
            else liquidation_price > stop
        )

        rejection = ""
        if not liquidation_safe:
            rejection = "LIQUIDATION_BEFORE_STOP"

        limits = self.check_risk_limits(action_upper, notional, actual_stop_risk)
        if not limits["allowed"]:
            rejection = rejection or "RISK_LIMIT:" + ",".join(limits["reasons"])

        return {
            **budget,
            "risk_amount_usd": round(quantity * distance * multiplier, 8),
            "position_size_btc": round(quantity, 10),
            "position_quantity": round(quantity, 10),
            "position_value_usd": round(notional, 8),
            "notional_usd": round(notional, 8),
            "required_margin_usd": round(required_margin, 8),
            "effective_leverage": int(selected_leverage),
            "selected_leverage": int(selected_leverage),
            "max_safe_leverage": round(max_safe, 6),
            "estimated_liquidation_price": round(liquidation_price, 8),
            "is_liquidation_safe": bool(liquidation_safe),
            "initial_stop_distance": round(distance, 8),
            "actual_stop_risk_usd": round(actual_stop_risk, 8),
            "estimated_cost_usd": round(estimated_cost, 8),
            "margin_mode": margin_mode_value,
            "market_type": market,
            "rejection_reason": rejection,
            "note": (
                "结构止损固定，仓位按账户风险预算反推"
                if not rejection
                else f"未通过风险约束: {rejection}"
            ),
        }


__all__ = [
    "AccountState",
    "CostModel",
    "InstrumentSpec",
    "MarginTier",
    "RiskManager",
    "RiskPolicy",
]
