"""Deterministic paper fills, protective orders and the completed trade ledger."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from math import fsum, isfinite
from types import MappingProxyType

from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision, Setup
from cryptokolagent.risk.replay_sizing import RiskLimits


@dataclass(frozen=True)
class Costs:
    maker_fee: float = 0.0002
    taker_fee: float = 0.0005
    taker_slippage: float = 0.0005
    adverse_funding_per_8h: float = 0.0001

    def funding(self, entry: datetime, end: datetime) -> float:
        periods = int(end.timestamp()) // 28800 - int(entry.timestamp()) // 28800
        return periods * self.adverse_funding_per_8h


COST_SCENARIOS = MappingProxyType({
    "base": Costs(),
    "stress": Costs(0.0004, 0.001, 0.001, 0.0002),
})

SPOT_COST_SCENARIOS = MappingProxyType({
    "base": Costs(0.001, 0.001, 0.0005, 0.0),
    "stress": Costs(0.002, 0.002, 0.001, 0.0),
})


@dataclass(frozen=True)
class Position:
    setup: Setup
    entry: float
    entered_at: datetime
    quantity: float
    entry_fee: float
    risk_budget: float
    stop: float
    stop_origin: datetime
    stop_updates: int = 0

    @property
    def notional(self) -> float:
        return self.entry * self.quantity


class PaperAccount:
    def __init__(self, costs: Costs, limits: RiskLimits = RiskLimits(), initial_equity: float = 10_000.0) -> None:
        if not isfinite(initial_equity) or initial_equity <= 0:
            raise ValueError("Initial equity must be finite and positive")
        if limits.cash_only and costs.adverse_funding_per_8h != 0:
            raise ValueError("Spot cash accounts require zero funding")
        self.costs = costs
        self.limits = limits
        self.equity = initial_equity
        self.positions: dict[str, Position] = {}
        self.completed: list[dict] = []
        self.diagnostics: Counter[str] = Counter()
        self.filled_events: set[str] = set()
        self.peak_entry_leverage = 0.0

    def marked_equity(self, mark: float, at: datetime) -> float:
        return self.equity + fsum(
            p.quantity * p.setup.side * (mark - p.entry) - p.entry_fee
            - p.notional * self.costs.funding(p.entered_at, at)
            for p in self.positions.values()
        )

    @staticmethod
    def _reached_on_bar(setup: Setup, bar: Candle) -> bool:
        if setup.limit is None:
            return True
        extreme = bar.low if setup.side > 0 else bar.high
        return setup.side * (extreme - setup.limit) < 0

    def _entry_candidates(self, decision: Decision, bar: Candle) -> tuple[Setup, ...]:
        setups = decision.setups
        if self.limits.cash_only:
            setups = tuple(setup for setup in decision.setups if setup.side == 1)
            rejected = len(decision.setups) - len(setups)
            if rejected:
                self.diagnostics["SPOT_SHORT_REJECTED"] += rejected
        candidates = tuple(
            setup for setup in setups
            if setup.key not in self.positions
            and setup.known_at < bar.open_time_utc
            and setup.side * (bar.open - setup.stop) > 0
            and not (setup.single_use and setup.event_id in self.filled_events)
            and self._reached_on_bar(setup, bar)
        )
        if self.positions:
            side = next(iter(self.positions.values())).setup.side
            return tuple(setup for setup in candidates if setup.side == side)
        if len({setup.side for setup in candidates}) <= 1:
            return candidates
        # A bar that reaches both non-marketable ladders cannot reveal which side led.
        at_open = {
            setup.side for setup in candidates
            if setup.limit is None or setup.side * (bar.open - setup.limit) < 0
        }
        if len(at_open) == 1:
            return tuple(setup for setup in candidates if setup.side in at_open)
        self.diagnostics["AMBIGUOUS_TWO_SIDED_ENTRY"] += 1
        return ()

    def _enter(self, decision: Decision, bar: Candle) -> None:
        equity = self.marked_equity(bar.open, bar.open_time_utc)
        if equity <= 0:
            return
        risk = fsum(position.risk_budget for position in self.positions.values())
        notional = fsum(position.notional for position in self.positions.values())
        ordered = sorted(
            self._entry_candidates(decision, bar),
            key=lambda setup: (abs((setup.limit or bar.open) - bar.open), setup.key),
        )
        for setup in ordered:
            if len(self.positions) == self.limits.max_positions:
                self.diagnostics["CAPACITY_REJECTED"] += 1
                break
            if setup.key in self.positions or (setup.single_use and setup.event_id in self.filled_events):
                continue
            side = setup.side
            if setup.limit is None:
                entry = bar.open * (1 + side * self.costs.taker_slippage)
                fee = self.costs.taker_fee
            else:
                entry = setup.limit
                fee = self.costs.maker_fee
            if side * (entry - setup.stop) <= 0 or (
                setup.target is not None and side * (setup.target - entry) <= 0
            ):
                self.diagnostics["ENTRY_GEOMETRY_REJECTED"] += 1
                continue
            if setup.target is not None and side * (setup.target - entry) <= entry * fee + setup.target * self.costs.maker_fee:
                self.diagnostics["ROUND_TRIP_COST_EXCEEDS_TARGET"] += 1
                continue
            stressed_stop = setup.stop * (1 - side * self.costs.taker_slippage)
            all_in = side * (entry - stressed_stop) + entry * fee + stressed_stop * self.costs.taker_fee
            qty = self.limits.quantity(
                equity=equity, outstanding_risk=risk, outstanding_notional=notional,
                entry=entry, all_in_stop_per_unit=all_in,
            )
            if self.limits.cash_only:
                qty = min(qty, equity / (entry * (1 + fee)))
            if qty <= 0:
                self.diagnostics["RISK_OR_NOTIONAL_REJECTED"] += 1
                continue
            position = Position(
                setup, entry, bar.open_time_utc, qty, qty * entry * fee, qty * all_in,
                setup.stop, setup.anchor_at,
            )
            self.positions[setup.key] = position
            if setup.single_use and setup.event_id is not None:
                self.filled_events.add(setup.event_id)
            risk += position.risk_budget
            notional += position.notional
            self.peak_entry_leverage = max(self.peak_entry_leverage, notional / equity)

    def _close(self, key: str, price: float, at: datetime, reason: str) -> None:
        position = self.positions.pop(key)
        setup = position.setup
        at_target = reason == "STRUCTURAL_TARGET"
        if not at_target:
            price *= 1 - setup.side * self.costs.taker_slippage
        fee = position.quantity * price * (self.costs.maker_fee if at_target else self.costs.taker_fee)
        funding = position.notional * self.costs.funding(position.entered_at, at)
        pnl = position.quantity * (price - position.entry) * setup.side - position.entry_fee - fee - funding
        self.equity += pnl
        self.completed.append({
            "side": "LONG" if setup.side > 0 else "SHORT",
            "event_id": setup.event_id,
            "source_level": setup.source_level,
            "entry": position.entry,
            "stop_anchor": setup.stop,
            "last_stop": position.stop,
            "last_stop_origin_at": position.stop_origin.isoformat(),
            "stop_updates": position.stop_updates,
            "target": setup.target,
            "exit": price,
            "quantity": position.quantity,
            "risk_budget": position.risk_budget,
            "pnl": pnl,
            "net_r": pnl / position.risk_budget,
            "fees": position.entry_fee + fee,
            "modeled_funding": funding,
            "origin_at": setup.anchor_at.isoformat(),
            "known_at": setup.known_at.isoformat(),
            "entered_at": position.entered_at.isoformat(),
            "exited_at": at.isoformat(),
            "setup_reason": setup.reason,
            "exit_reason": reason,
            **({"sentiment": setup.sentiment.provenance()} if setup.sentiment is not None else {}),
        })

    def execute(self, decision: Decision, bar: Candle) -> None:
        exit_reason = decision.exit_reason or ("RANGE_DEACTIVATED" if decision.exit_positions else None)
        for key, position in tuple(self.positions.items()):
            side = position.setup.side
            target = position.setup.target
            if side * (bar.open - position.stop) <= 0:
                self._close(key, bar.open, bar.open_time_utc, "GAP_THROUGH_STOP")
            elif target is not None and side * (bar.open - target) > 0:
                self._close(key, target, bar.open_time_utc, "STRUCTURAL_TARGET")
            elif exit_reason and (decision.exit_event_id is None or decision.exit_event_id == position.setup.event_id):
                self._close(key, bar.open, bar.open_time_utc, exit_reason)

        for update in decision.stop_updates:
            position = self.positions.get(update.key)
            if position is None or update.known_at >= bar.open_time_utc or update.known_at <= position.setup.known_at:
                continue
            if update.event_id is not None and update.event_id != position.setup.event_id:
                continue
            side = position.setup.side
            target = position.setup.target
            if side * (update.price - position.stop) <= 0:
                continue
            if target is not None and side * (target - update.price) <= 0:
                continue
            self.positions[update.key] = replace(
                position, stop=update.price, stop_origin=update.anchor_at, stop_updates=position.stop_updates + 1,
            )
            if side * (bar.open - update.price) <= 0:
                self._close(update.key, bar.open, bar.open_time_utc, "GAP_THROUGH_TRAILING_STOP")

        earlier_positions = set(self.positions)
        self._enter(decision, bar)
        for key, position in tuple(self.positions.items()):
            side = position.setup.side
            adverse, favorable = (bar.low, bar.high) if side > 0 else (bar.high, bar.low)
            target = position.setup.target
            if side * (adverse - position.stop) <= 0:
                reason = "TRAILING_STOP" if position.stop_updates else "STRUCTURAL_STOP"
                self._close(key, position.stop, bar.close_time_utc, reason)
            elif key in earlier_positions and target is not None and side * (favorable - target) > 0:
                self._close(key, target, bar.close_time_utc, "STRUCTURAL_TARGET")
