"""Cash-funded spot purchases and mark-to-market inventory."""
from datetime import datetime
from math import isfinite

from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision


class SpotAccumulationAccount:
    def __init__(self, initial_cash: float) -> None:
        if not isfinite(initial_cash) or initial_cash <= 0:
            raise ValueError("Initial cash must be finite and positive")
        self.cash = initial_cash
        self.quantity = 0.0
        self.purchases: list[dict] = []
        self.benchmark_entry: float | None = None
        self._filled_events: set[str] = set()

    def marked_equity(self, mark: float, at: datetime) -> float:
        return self.cash + self.quantity * mark

    def execute(self, decision: Decision, bar: Candle) -> None:
        if self.benchmark_entry is None:
            self.benchmark_entry = bar.open
        for setup in decision.setups:
            fraction, event = setup.cash_fraction, setup.event_id
            if (
                fraction is None or event is None or event in self._filled_events
                or setup.known_at >= bar.open_time_utc or bar.open <= setup.stop
            ):
                continue
            spend = self.cash * fraction
            if spend <= 0:
                continue
            quantity = spend / bar.open
            self.cash -= spend
            self.quantity += quantity
            self._filled_events.add(event)
            self.purchases.append({
                "event_id": event,
                "known_at": setup.known_at.isoformat(),
                "entered_at": bar.open_time_utc.isoformat(),
                "entry": bar.open,
                "quantity": quantity,
                "cash_spent": spend,
                "cash_remaining": self.cash,
                "setup_reason": setup.reason,
            })
