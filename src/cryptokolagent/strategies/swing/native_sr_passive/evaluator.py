"""Conservative causal 1H execution for native 1D-zone limit orders.

TP1/TP2 are partial and TP3 closes the remainder. The stop *already live* at
bar entry has priority if the hourly OHLC spans both it and a TP. After a TP,
new protective stop geometry applies only to subsequent bars. Favorable
same-hour touches of multiple TPs can execute in ascending R order; the candle
must have crossed intermediate prices to reach the furthest target.
"""
from __future__ import annotations
import math
from typing import Any
import pandas as pd
from cryptokolagent.strategies.swing.native_sr_passive.planner import NativePassiveOrder

TERMINAL = {'STOPPED_OUT', 'PROTECTION_STOP', 'TAKE_PROFIT_3'}


class NativePassiveExecutionEvaluator:
    def __init__(self, *, cost_model: Any = None, quantity_step: float = 0.000001) -> None:
        self.cost_model = cost_model
        self.quantity_step = float(quantity_step)

    def _net_proceeds(self, order: NativePassiveOrder, qty: float, price: float, *, adverse_stop: bool = False) -> float:
        costs = self.cost_model
        maker = float(getattr(costs, 'maker_fee_rate', 0.0002))
        taker = float(getattr(costs, 'taker_fee_rate', 0.0004))
        slip = float(getattr(costs, 'slippage_rate', 0.0002))
        funding = float(getattr(costs, 'funding_rate', 0.0))
        fixed = float(getattr(costs, 'fixed_fee_usd', 0.0))
        mult = float(order.diagnostics.get('contract_multiplier', 1.0))
        sign = 1 if order.side == 'LONG' else -1
        gross = sign * (price - order.entry_price) * qty * mult
        entry_fee = order.entry_price * qty * mult * (maker + slip + funding)
        exit_fee = price * qty * mult * (taker + slip if adverse_stop else maker + slip)
        return gross - entry_fee - exit_fee - fixed * (qty / max(order.quantity, 1e-12))

    def _finish(self, order: NativePassiveOrder, *, price: float, reason: str, timestamp: str) -> None:
        qty = order.remaining_quantity
        amount = self._net_proceeds(order, qty, price, adverse_stop=(reason != 'TAKE_PROFIT_3'))
        order.realized_pnl_usd += amount
        if reason == 'TAKE_PROFIT_3':
            order.tp3_realized_pnl_usd = amount
            order.tp3_time = timestamp
        order.remaining_quantity = 0.0
        order.status = reason
        order.exit_reason = reason
        order.exit_time = timestamp
        order.stop_time = timestamp if reason != 'TAKE_PROFIT_3' else None
        fixed_r = float(order.diagnostics.get('initial_r_usd') or order.risk_budget_usd)
        order.net_r = order.realized_pnl_usd / fixed_r if fixed_r > 0 else None
        order.diagnostics['exit_price'] = price
        if reason == 'STOPPED_OUT':
            order.diagnostics['same_hour_fill_stop'] = order.fill_time == timestamp
            order.diagnostics['gap_through_stop'] = (price != order.stop_loss)
            order.diagnostics['estimated_stop_loss_usd'] = max(0.0, -order.realized_pnl_usd)

    def _take_partial(self, order: NativePassiveOrder, *, stage: int, timestamp: str) -> None:
        """Apply step-safe quantities to the original filled size; tail gets rounding."""
        step = max(self.quantity_step, 1e-12)
        if stage == 1:
            raw = order.quantity * order.tp1_fraction
            price = order.tp1_price
        elif stage == 2:
            raw = order.quantity * order.tp2_fraction
            price = order.tp2_price
        else:
            raise ValueError('INVALID_TP_STAGE')
        qty = math.floor((raw + 1e-12) / step) * step
        if not (qty >= step - 1e-12 and qty < order.remaining_quantity - step / 2):
            raise ValueError('TP_TRANCHE_QUANTITY_BELOW_EXCHANGE_STEP')
        pnl = self._net_proceeds(order, qty, price)
        order.realized_pnl_usd += pnl
        order.remaining_quantity = max(0.0, order.remaining_quantity - qty)
        order.diagnostics[f'tp{stage}_quantity'] = qty
        if stage == 1:
            order.tp1_time = timestamp
            order.tp1_realized_pnl_usd = pnl
            order.active_stop = order.protected_stop
        else:
            order.tp2_time = timestamp
            order.tp2_realized_pnl_usd = pnl
            order.active_stop = order.tp2_protected_stop

    def execute_bar(self, orders: list[NativePassiveOrder], bar: Any, *, timestamp: str) -> None:
        op, hi, lo = float(bar['open']), float(bar['high']), float(bar['low'])
        if not (math.isfinite(op) and math.isfinite(hi) and math.isfinite(lo) and lo <= op <= hi):
            raise ValueError('INVALID_1H_EXECUTION_BAR')
        for order in orders:
            # 1H OHLC cannot establish whether the favorable extreme happened
            # before or after this hour's passive LIMIT fill.  Never claim a
            # take-profit on a newly filled order using pre-fill prices.
            # An adverse stop touch remains executable on the fill hour under
            # the explicitly conservative stop-first convention.
            filled_this_bar = False
            if order.status == 'PENDING':
                if pd.Timestamp(timestamp) <= pd.Timestamp(order.created_at):
                    continue
                touched = lo <= order.entry_price if order.side == 'LONG' else hi >= order.entry_price
                if touched:
                    order.status = 'FILLED'
                    order.fill_time = timestamp
                    order.remaining_quantity = order.quantity
                    order.active_stop = order.stop_loss
                    filled_this_bar = True
            if order.status != 'FILLED':
                continue
            # Check only the stop active *before* any newly hit TP on this bar.
            old_stop = order.active_stop
            stopped = lo <= old_stop if order.side == 'LONG' else hi >= old_stop
            if stopped:
                adverse_open = op < old_stop if order.side == 'LONG' else op > old_stop
                price = op if adverse_open else old_stop
                self._finish(order, price=price,
                             reason=('PROTECTION_STOP' if order.tp1_time else 'STOPPED_OUT'),
                             timestamp=timestamp)
                continue
            if filled_this_bar:
                # The hour's favorable high/low may precede the LIMIT fill.
                # Profit targets become eligible from the next complete hour.
                order.diagnostics['entry_bar_tp_deferred'] = True
                continue
            hit_tp1 = hi >= order.tp1_price if order.side == 'LONG' else lo <= order.tp1_price
            hit_tp2 = hi >= order.tp2_price if order.side == 'LONG' else lo <= order.tp2_price
            hit_tp3 = hi >= order.tp3_price if order.side == 'LONG' else lo <= order.tp3_price
            if order.tp1_time is None and hit_tp1:
                self._take_partial(order, stage=1, timestamp=timestamp)
            if order.tp1_time is not None and order.tp2_time is None and hit_tp2:
                self._take_partial(order, stage=2, timestamp=timestamp)
            if order.tp2_time is not None and hit_tp3:
                self._finish(order, price=order.tp3_price,
                             reason='TAKE_PROFIT_3', timestamp=timestamp)
