"""Shared entry authorization for independent offline replay accounts."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class RiskLimits:
    risk_fraction: float = 0.03
    max_entry_leverage: float = 1.0
    max_positions: int = 1
    cash_only: bool = False

    def __post_init__(self) -> None:
        if (
            not 0 < self.risk_fraction <= 0.03
            or not isfinite(self.max_entry_leverage)
            or self.max_entry_leverage <= 0
            or self.max_positions < 1
            or (self.cash_only and (self.max_entry_leverage > 1 or self.max_positions != 1))
        ):
            raise ValueError("Invalid replay risk limits")

    def quantity(
        self, *, equity: float, outstanding_risk: float, outstanding_notional: float,
        entry: float, all_in_stop_per_unit: float,
    ) -> float:
        if equity <= 0 or all_in_stop_per_unit <= 0:
            return 0.0
        total_budget = equity * self.risk_fraction
        remaining_risk = max(total_budget - outstanding_risk, 0.0)
        remaining_notional = max(equity * self.max_entry_leverage - outstanding_notional, 0.0)
        return min(
            total_budget / self.max_positions / all_in_stop_per_unit,
            remaining_risk / all_in_stop_per_unit,
            remaining_notional / entry,
        )
