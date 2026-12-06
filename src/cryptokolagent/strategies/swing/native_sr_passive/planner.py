"""Native zone entry/stop geometry, fixed initial-account-R sizing, and
three R-anchored TP orders. Opposite native S/R is context, never an entry gate.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Mapping
import math
from engine.strategies.swing.exit_policy import NativePassiveExitPolicy
from cryptokolagent.analysis.market_structure.zone_stop import stop_outside_native_wick, NativeZoneStopError


@dataclass
class NativePassiveOrder:
    order_id: str
    zone_id: str
    algorithm: str
    side: str
    role: str
    created_at: str
    entry_price: float
    stop_loss: float
    wick_boundary: float
    stop_buffer: float
    quantity: float
    risk_budget_usd: float
    estimated_stop_risk_usd: float
    leverage: int
    source_tf: str = '1D'
    method: str = 'NATIVE_1D_SR_PASSIVE_LIMIT'
    status: str = 'PENDING'
    rejection_reason: str = ''
    fill_time: str | None = None
    stop_time: str | None = None
    optional_native_target: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    tp1_price: float = 0.0
    tp2_price: float = 0.0
    tp3_price: float = 0.0
    tp1_fraction: float = 0.20
    tp2_fraction: float = 0.40
    remaining_quantity: float = 0.0
    protected_stop: float = 0.0
    tp2_protected_stop: float = 0.0
    active_stop: float = 0.0
    tp1_time: str | None = None
    tp2_time: str | None = None
    tp3_time: str | None = None
    exit_time: str | None = None
    exit_reason: str = ''
    realized_pnl_usd: float = 0.0
    net_r: float | None = None
    tp1_realized_pnl_usd: float = 0.0
    tp2_realized_pnl_usd: float = 0.0
    tp3_realized_pnl_usd: float = 0.0
    booked_pnl_usd: float = 0.0


class NativeSwingPassivePlanner:
    def __init__(self, risk_manager: Any, *, tick_size: float = 0.01,
                 buffer_atr_multiple: float = 0.15, account_risk_fraction: float = 0.03,
                 initial_equity: float | None = None,
                 exit_policy: NativePassiveExitPolicy | None = None) -> None:
        if tick_size <= 0 or buffer_atr_multiple <= 0 or not 0 < account_risk_fraction <= 1:
            raise ValueError('INVALID_NATIVE_PASSIVE_CONFIG')
        self.risk_manager = risk_manager
        self.tick = float(tick_size)
        self.buffer_multiple = float(buffer_atr_multiple)
        self.risk_fraction = float(account_risk_fraction)
        self.initial_equity = float(initial_equity if initial_equity is not None else risk_manager.account_state.equity)
        if self.initial_equity <= 0:
            raise ValueError('INVALID_INITIAL_EQUITY')
        self.initial_r_usd = self.initial_equity * self.risk_fraction
        self.exit_policy = exit_policy or NativePassiveExitPolicy()

    def plan(self, zone: Mapping[str, Any], *, decision_time: str,
             market_close: float, daily_atr: float,
             active_zones: tuple[Mapping[str, Any], ...] = ()) -> NativePassiveOrder:
        role = str(zone.get('role', '')).upper()
        if role not in ('SUPPORT', 'RESISTANCE'):
            raise ValueError('NATIVE_ZONE_ROLE_UNKNOWN')
        side = 'LONG' if role == 'SUPPORT' else 'SHORT'
        low, high = float(zone['low']), float(zone['high'])
        # Buy LIMIT touches the upper edge; Sell LIMIT touches the lower edge.
        entry = (math.floor(high / self.tick + 1e-9) * self.tick if side == 'LONG'
                 else math.ceil(low / self.tick - 1e-9) * self.tick)
        if not (entry < market_close if side == 'LONG' else entry > market_close):
            raise ValueError('NATIVE_LIMIT_WOULD_BE_MARKETABLE')
        native = stop_outside_native_wick(
            side=side, entry=entry, zone=zone,
            expected_zone_id=str(zone['zone_id']), decision_time=decision_time,
            daily_atr=daily_atr, buffer_atr_multiple=self.buffer_multiple,
            tick_size=self.tick,
        )
        # Tick rounding must NEVER move the stop inside the original wick.
        sl = (math.floor(native.stop / self.tick + 1e-9) * self.tick if side == 'LONG'
              else math.ceil(native.stop / self.tick - 1e-9) * self.tick)
        current_equity = float(self.risk_manager.account_state.equity)
        # Account-R never compounds. The RiskManager expects a fraction of
        # *current* equity, so translate the fixed initial-dollar budget.
        if current_equity <= 0 or self.initial_r_usd > current_equity:
            raise ValueError('FIXED_INITIAL_R_EXCEEDS_AVAILABLE_EQUITY')
        effective_fraction = self.initial_r_usd / current_equity
        metrics = self.risk_manager.calculate_position(
            entry_price=entry, stop_loss=sl, action=side, style='SWING',
            risk_pct=effective_fraction, confidence_score=None, order_type='LIMIT',
            require_full_risk_budget=True,
            market_type='PERPETUAL', margin_mode='ISOLATED',
        )
        reason = str(metrics.get('rejection_reason') or '')
        qty = float(metrics.get('position_quantity') or 0)
        budget = float(metrics.get('risk_budget_usd') or 0)
        actual = float(metrics.get('actual_stop_risk_usd') or 0)
        expected = self.initial_r_usd
        if abs(budget - expected) > max(0.01, expected * 1e-6):
            reason = reason or 'NATIVE_ACCOUNT_RISK_BUDGET_MISMATCH'
        if actual > budget + max(0.01, budget * 1e-6):
            reason = reason or 'NATIVE_ACTUAL_RISK_EXCEEDS_BUDGET'
        # Restrict rounding underfill only when material (same design as v23.50).
        if qty > 0 and actual < budget - max(0.01, budget * 1e-3):
            reason = reason or 'NATIVE_3_PERCENT_NOT_FEASIBLE'
        if qty <= 0 or not bool(metrics.get('is_liquidation_safe')):
            reason = reason or 'NATIVE_POSITION_OR_LIQUIDATION_INVALID'
        options = []
        for candidate in active_zones:
            if str(candidate.get('role') or '') == role:
                continue
            mid = (float(candidate['low']) + float(candidate['high'])) / 2
            if (side == 'LONG' and mid > entry) or (side == 'SHORT' and mid < entry):
                options.append(mid)
        target = (min(options, key=lambda x: abs(x-entry)) if options else None)
        price_r = abs(entry-sl)
        sign = 1 if side == 'LONG' else -1
        policy = self.exit_policy
        # Profit-making rounding: never hit the requested R multiple early.
        def target_price(r_multiple: float) -> float:
            value = entry + sign * price_r * r_multiple
            return (math.ceil(value / self.tick - 1e-9) * self.tick if side == 'LONG'
                    else math.floor(value / self.tick + 1e-9) * self.tick)
        tp1, tp2, tp3 = (target_price(x) for x in (policy.tp1_r, policy.tp2_r, policy.tp3_r))
        if min(tp1, tp2, tp3) <= 0:
            reason = reason or 'NATIVE_TARGET_PRICE_NONPOSITIVE'
        quantity_step = float(getattr(getattr(self.risk_manager, 'instrument', None), 'quantity_step', 0.000001))
        if qty > 0 and quantity_step > 0:
            tp1_qty = math.floor((qty * policy.tp1_fraction + 1e-12) / quantity_step) * quantity_step
            tp2_qty = math.floor((qty * policy.tp2_fraction + 1e-12) / quantity_step) * quantity_step
            tp3_qty = qty - tp1_qty - tp2_qty
            if (tp1_qty < quantity_step - 1e-12 or
                tp2_qty < quantity_step - 1e-12 or
                tp3_qty < quantity_step - 1e-12):
                reason = reason or 'TP_TRANCHE_QUANTITY_BELOW_EXCHANGE_STEP'
        # LONG: initial protective stop just below entry after TP1; after TP2
        # protect just below TP1. SHORT uses the mirrored geometry.
        raw_protected = entry - sign * price_r * policy.protected_stop_offset_r
        protected = (math.floor(raw_protected / self.tick + 1e-9) * self.tick if side == 'LONG'
                     else math.ceil(raw_protected / self.tick - 1e-9) * self.tick)
        raw_tp2_protected = entry + sign * price_r * policy.tp2_protected_stop_r
        tp2_protected = (math.floor(raw_tp2_protected / self.tick + 1e-9) * self.tick if side == 'LONG'
                         else math.ceil(raw_tp2_protected / self.tick - 1e-9) * self.tick)
        generation = str(zone.get('confirmed_at') or zone.get('timestamp') or '')
        return NativePassiveOrder(
            order_id=f'{zone["zone_id"]}:{role}:{generation}', zone_id=str(zone['zone_id']),
            algorithm=str(zone['algorithm']), side=side, role=role, created_at=decision_time,
            entry_price=round(entry, 8), stop_loss=round(sl, 8),
            wick_boundary=float(native.structural_boundary), stop_buffer=float(native.buffer_price),
            quantity=qty, risk_budget_usd=budget, estimated_stop_risk_usd=actual,
            leverage=int(metrics.get('selected_leverage') or 0),
            status='REJECTED' if reason else 'PENDING', rejection_reason=reason,
            optional_native_target=target,
            tp1_price=round(tp1, 8), tp2_price=round(tp2, 8), tp3_price=round(tp3, 8),
            tp1_fraction=policy.tp1_fraction, tp2_fraction=policy.tp2_fraction,
            remaining_quantity=0.0, protected_stop=round(protected, 8),
            tp2_protected_stop=round(tp2_protected, 8),
            active_stop=round(sl, 8),
            diagnostics={'zone_generation': generation, 'native_event': str(zone.get('event')),
                         'native_core_low': zone.get('core_low'), 'native_core_high': zone.get('core_high'),
                         'native_wick_low': zone.get('wick_low'), 'native_wick_high': zone.get('wick_high'),
                         'risk_metrics': metrics, 'initial_equity': self.initial_equity,
                         'initial_r_usd': self.initial_r_usd,
                         'price_r_distance': price_r,
                         'contract_multiplier': float(getattr(getattr(self.risk_manager,'instrument',None), 'contract_multiplier',1.0))},
        )
