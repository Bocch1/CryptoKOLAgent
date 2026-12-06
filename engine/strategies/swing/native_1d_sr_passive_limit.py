"""Native 1D S/R passive-limit Swing method; fixed initial-equity 1R.

Each native zone can originate one immutable GTC entry order. No proximity rotation,
no single-position execution queue, and no zone-driven cancellation after posting.
No 4H wake, Evidence/Confidence gates, dynamic risk compounding or
independent 5% aggregate-risk gate. Exchange margin and liquidation safety
remain mandatory, rather than fabricating a smaller than 1R position.
"""
from __future__ import annotations
from typing import Any, Mapping
from dataclasses import is_dataclass, replace
from copy import copy
from cryptokolagent.strategies.swing.native_sr_passive.screener import NativeSwingZoneScreener, NativeZoneSnapshot
from cryptokolagent.strategies.swing.native_sr_passive.planner import NativeSwingPassivePlanner, NativePassiveOrder
from cryptokolagent.strategies.swing.native_sr_passive.evaluator import NativePassiveExecutionEvaluator, TERMINAL
from engine.strategies.swing.exit_policy import NativePassiveExitPolicy

METHOD = 'NATIVE_1D_SR_PASSIVE_LIMIT'


class Native1DSRPassiveLimit:
    """One native zone ID -> at most one lifetime GTC entry and bracket exit."""

    def __init__(self, *, risk_manager: Any, tick_size: float = 0.01,
                 exit_policy: NativePassiveExitPolicy | None = None) -> None:
        self.initial_equity = float(risk_manager.account_state.equity)
        self.initial_r_usd = self.initial_equity * 0.03
        self.exit_policy = exit_policy or NativePassiveExitPolicy()
        # Method-specific RiskManager instance: neutralize OTHER discretionary
        # account risk thresholds, not exchange margin/leverage/liquidation
        # constraints. Other Swing methods, Intraday and Spot are unaffected.
        if is_dataclass(getattr(risk_manager, 'policy', None)):
            # Do not mutate a RiskManager instance potentially shared with
            # another strategy/method. This method owns its isolated account
            # simulation and policy copy.
            risk_manager = copy(risk_manager)
            risk_manager.account_state = copy(risk_manager.account_state)
            p = risk_manager.policy
            leverage_cap = int(getattr(p, 'max_leverage', 3))
            risk_manager.policy = replace(
                p, max_open_risk_fraction=1.0, max_daily_loss_fraction=1.0,
                max_margin_fraction=1.0,
                max_position_notional_multiple=float(max(1, leverage_cap)),
            )
        self.screen = NativeSwingZoneScreener()
        self.planner = NativeSwingPassivePlanner(
            risk_manager, tick_size=tick_size, initial_equity=self.initial_equity,
            exit_policy=self.exit_policy,
        )
        instrument = getattr(risk_manager, 'instrument', None)
        self.executor = NativePassiveExecutionEvaluator(
            cost_model=getattr(risk_manager, 'cost_model', None),
            quantity_step=float(getattr(instrument, 'quantity_step', 0.000001)),
        )
        self.orders: dict[str, NativePassiveOrder] = {}
        self._retired: set[str] = set()
        self._last_zones: dict[str, dict[str, Any]] = {}
        self._latest_close = None
        self.decisions: list[dict[str, Any]] = []
        self._realized_pnl_usd = 0.0
        self._realized_stop_loss_usd = 0.0
        self._last_execution_day: str | None = None

    @staticmethod
    def generation(zone: Mapping[str, Any]) -> str:
        """Zone identity, not CREATE/FLIP role events, owns the lifetime order."""
        return str(zone['zone_id'])

    def mark_historical_daily_touch(self, bar: Mapping[str, Any]) -> None:
        """During warmup, never issue a fresh order for an already-used zone.

        Only test zones that existed BEFORE this daily candle closed. This
        preserves the no-lookahead condition for original CREATE/FLIP.
        """
        lo, hi = float(bar['low']), float(bar['high'])
        for oid, zone in self._last_zones.items():
            edge = float(zone['high'] if zone['role'] == 'SUPPORT' else zone['low'])
            if lo <= edge <= hi or (zone['role'] == 'SUPPORT' and hi < edge) or (zone['role'] == 'RESISTANCE' and lo > edge):
                self._retired.add(oid)

    @staticmethod
    def _margin_needed(order: NativePassiveOrder) -> float:
        metrics = order.diagnostics.get('risk_metrics') or {}
        reported = metrics.get('required_margin_usd')
        if reported is not None and float(reported) > 0:
            return float(reported)
        mult = float(order.diagnostics.get('contract_multiplier') or 1.0)
        return float(order.entry_price * order.quantity * mult) / max(1, int(order.leverage))

    def _reserved_margin(self) -> float:
        return sum(self._margin_needed(o) for o in self.orders.values()
                   if o.status in {'PENDING', 'FILLED'})

    def on_daily_snapshot(self, snapshot: NativeZoneSnapshot, *, allow_orders: bool = True) -> None:
        """Create each eligible zone's GTC limit ONCE; do not rotate/cancel it.

        Native FLIP/REMOVE changes the *zone registry*, not an already accepted
        order. Trades remain bound to their original entry/SL/TP geometry.
        Margin is a real exchange constraint, not an additional % risk filter:
        if a full 3%-of-initial-equity order cannot be funded, do not represent
        it as live, and do not later silently replace/re-arm it.
        """
        self._latest_close = snapshot.close
        active = {self.generation(z): z for z in snapshot.zones}
        self._last_zones = active
        if not allow_orders or snapshot.daily_atr <= 0:
            return
        risk = self.planner.risk_manager
        state = risk.account_state
        # The balance is kept as cash/equity accounting, while resting limit
        # orders and filled positions reserve their initial margin separately.
        # Use the native algorithm's enumeration order, not nearest-zone ranking.
        for zone in snapshot.zones:
            oid = self.generation(zone)
            if oid in self._retired or oid in self.orders:
                continue
            free = max(0.0, float(getattr(state, 'available_balance',
                                           getattr(state, 'equity', 0.0))) - self._reserved_margin())
            if free <= 0:
                self.decisions.append({'as_of': snapshot.as_of, 'zone_id': oid,
                                       'method': METHOD, 'status': 'NOT_POSTED',
                                       'reason': 'INSUFFICIENT_FREE_MARGIN'})
                self._retired.add(oid)
                continue
            # Give the existing RiskManager the actual unreserved margin when
            # finding the safest possible leverage for a *full* fixed 1R.
            had_balance = hasattr(state, 'available_balance')
            original = getattr(state, 'available_balance', None)
            try:
                state.available_balance = free
                try:
                    order = self.planner.plan(zone, decision_time=snapshot.as_of,
                                              market_close=snapshot.close,
                                              daily_atr=snapshot.daily_atr,
                                              active_zones=snapshot.zones)
                except ValueError as exc:
                    self.decisions.append({'as_of': snapshot.as_of, 'zone_id': oid,
                                           'method': METHOD, 'status': 'NOT_POSTED', 'reason': str(exc)})
                    # A marketable limit can become passive on a later close;
                    # no order was submitted, so there is nothing to manage.
                    if str(exc) != 'NATIVE_LIMIT_WOULD_BE_MARKETABLE':
                        self._retired.add(oid)
                    continue
            finally:
                if had_balance:
                    state.available_balance = original
                else:
                    delattr(state, 'available_balance')
            if order.status != 'PENDING':
                self.decisions.append({'as_of': snapshot.as_of, 'zone_id': oid,
                                       'method': METHOD, 'status': 'NOT_POSTED',
                                       'reason': order.rejection_reason})
                self.orders[oid] = order
                continue
            if self._margin_needed(order) > free + 1e-8:
                order.status = 'REJECTED_MARGIN'
                order.rejection_reason = 'INSUFFICIENT_FREE_MARGIN'
            self.orders[oid] = order

    def on_execution_bar(self, bar: Any, *, timestamp: str) -> None:
        import pandas as pd
        risk = self.planner.risk_manager
        current_day = str(pd.Timestamp(timestamp).date())
        if self._last_execution_day != current_day:
            if self._last_execution_day is not None and hasattr(risk, 'reset_daily_limits'):
                risk.reset_daily_limits()
            self._last_execution_day = current_day
        # Every submitted GTC order is independently eligible; there is no
        # retroactive nearest-zone priority or one-position gate. Initial margin
        # was reserved at posting, so simultaneous fills remain funded.
        eligible = [x for x in self.orders.values() if x.status in {'PENDING', 'FILLED'}]
        previous = {x.order_id: x.status for x in eligible}
        self.executor.execute_bar(eligible, bar, timestamp=timestamp)
        for order in eligible:
            unbooked = float(order.realized_pnl_usd) - float(order.booked_pnl_usd)
            if abs(unbooked) > 1e-12:
                order.booked_pnl_usd += unbooked
                self._realized_pnl_usd += unbooked
                if hasattr(risk, 'update_account_state'):
                    risk.update_account_state(
                        equity=max(0.01, float(risk.account_state.equity) + unbooked),
                        available_balance=max(0.0, float(risk.account_state.available_balance) + unbooked),
                    )
                if hasattr(risk, 'record_trade_result'):
                    risk.record_trade_result(unbooked)
            if order.status in TERMINAL and previous[order.order_id] not in TERMINAL:
                if order.realized_pnl_usd < 0:
                    self._realized_stop_loss_usd += -order.realized_pnl_usd

    def report(self) -> dict[str, Any]:
        from collections import Counter
        rows = []
        for order in self.orders.values():
            row = {key: getattr(order, key) for key in (
                'order_id', 'zone_id', 'algorithm', 'side', 'role', 'created_at',
                'entry_price', 'stop_loss', 'wick_boundary', 'stop_buffer',
                'quantity', 'risk_budget_usd', 'estimated_stop_risk_usd',
                'leverage', 'source_tf', 'method', 'status', 'rejection_reason',
                'fill_time', 'stop_time', 'optional_native_target',
                'tp1_price', 'tp2_price', 'tp3_price',
                'tp1_fraction', 'tp2_fraction', 'protected_stop', 'tp2_protected_stop',
                'active_stop', 'tp1_time', 'tp2_time', 'tp3_time', 'exit_time', 'exit_reason',
                'remaining_quantity', 'realized_pnl_usd', 'net_r',
                'tp1_realized_pnl_usd', 'tp2_realized_pnl_usd',
                'tp3_realized_pnl_usd', 'booked_pnl_usd',
            )}
            risk_metrics = order.diagnostics.get('risk_metrics') or {}
            for k in ('max_safe_leverage', 'required_margin_usd',
                      'estimated_liquidation_price', 'notional_usd'):
                row[k] = risk_metrics.get(k)
            rows.append(row)
        completed = [o for o in self.orders.values() if o.status in TERMINAL]
        wins = sum(o.realized_pnl_usd > 0 for o in completed)
        losses = sum(o.realized_pnl_usd < 0 for o in completed)
        tp1_hits = sum(bool(o.tp1_time) for o in self.orders.values())
        tp2_hits = sum(bool(o.tp2_time) for o in self.orders.values())
        tp3_hits = sum(bool(o.tp3_time) for o in self.orders.values())
        completed_pnl = sum(o.realized_pnl_usd for o in completed)
        remaining_partial_pnl = sum(o.realized_pnl_usd for o in self.orders.values()
                                    if o.status == 'FILLED')
        winning_pnl = sum(max(0.0, o.realized_pnl_usd) for o in completed)
        losing_pnl = sum(min(0.0, o.realized_pnl_usd) for o in completed)
        return {
            'strategy_method': METHOD,
            'semantics': 'INITIAL_EQUITY_FIXED_3PCT_R; 1D_ZONE_LIMIT; 1H_CONSERVATIVE_PARTIAL_TP',
            'initial_equity_usd': self.initial_equity,
            'fixed_1r_usd': self.initial_r_usd,
            'exit_policy': {
                'tp1_r': self.exit_policy.tp1_r,
                'tp1_fraction': self.exit_policy.tp1_fraction,
                'tp2_r': self.exit_policy.tp2_r,
                'tp2_fraction': self.exit_policy.tp2_fraction,
                'tp3_r': self.exit_policy.tp3_r,
                'tp3_fraction': self.exit_policy.tp3_fraction,
                'protected_stop_offset_r': self.exit_policy.protected_stop_offset_r,
                'tp2_protected_stop_r': self.exit_policy.tp2_protected_stop_r,
            },
            'order_status_counts': dict(Counter(row['status'] for row in rows)),
            'posting_policy': 'ONE_NATIVE_ZONE_ONE_GTC_ORDER; NO_ROTATION; MULTI_ORDER_MARGIN_RESERVED',
            'orders': rows, 'not_armed': self.decisions,
            'reserved_initial_margin_usd': round(self._reserved_margin(), 8),
            'active_gtc_count': sum(o.status == 'PENDING' for o in self.orders.values()),
            'active_position_count': sum(o.status == 'FILLED' for o in self.orders.values()),
            'execution_position_account_mode': 'VIRTUAL_ISOLATED_PER_ORDER; LONG_SHORT_CONCURRENCY_REQUIRES_EXCHANGE_HEDGE_MODE',
            'completed_trade_count': len(completed),
            'win_count': wins, 'loss_count': losses,
            'completed_trade_win_rate': (wins / len(completed) if completed else None),
            'completed_trade_win_rate_pct': (100.0 * wins / len(completed) if completed else None),
            'completed_trade_net_pnl_usd': round(completed_pnl, 8),
            'completed_trade_net_r': round(completed_pnl / self.initial_r_usd, 8),
            'completed_trade_profit_factor': (winning_pnl / abs(losing_pnl) if losing_pnl < 0 else
                                              (float('inf') if winning_pnl > 0 else None)),
            'open_position_realized_partial_pnl_usd': round(remaining_partial_pnl, 8),
            'tp1_hit_count': tp1_hits,
            'tp2_hit_count': tp2_hits,
            'tp3_hit_count': tp3_hits,
            'theoretical_full_tp_gross_r': round(
                self.exit_policy.tp1_r * self.exit_policy.tp1_fraction +
                self.exit_policy.tp2_r * self.exit_policy.tp2_fraction +
                self.exit_policy.tp3_r * self.exit_policy.tp3_fraction, 8),
            'realized_net_pnl_usd': round(self._realized_pnl_usd, 8),
            'realized_net_r': round(self._realized_pnl_usd / self.initial_r_usd, 8),
            'estimated_stop_losses_usd': round(self._realized_stop_loss_usd, 8),
            'ending_equity_usd': float(self.planner.risk_manager.account_state.equity),
            'note': ('Completed trade WR excludes open FILLED positions. Realized TP1/TP2 partial '
                     'PnL is booked to cash/equity even while the remainder is open. '
                     'Unrealized mark-to-market excluded; conservative stop-first for ambiguous 1H bars.'),
        }
