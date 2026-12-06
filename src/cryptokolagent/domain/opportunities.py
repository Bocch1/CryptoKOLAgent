"""Strategy observations and independent, immutable trade proposals."""
from dataclasses import dataclass
from datetime import datetime
from .enums import OpportunityStatus

@dataclass(frozen=True)
class Observation:
    strategy_instance_id: str
    instrument_id: str
    observed_at_utc: datetime
    status: OpportunityStatus
    reason_code: str

@dataclass(frozen=True)
class TradePlan:
    strategy_instance_id: str
    instrument_id: str
    side: str
    entry: float
    stop: float
    targets: tuple[float, ...]
    created_at_utc: datetime
    expires_at_utc: datetime
    rationale_code: str

    def __post_init__(self) -> None:
        if self.side not in ("LONG", "SHORT"):
            raise ValueError("Trade side must be LONG or SHORT")
        if self.entry <= 0 or self.stop <= 0 or not self.targets:
            raise ValueError("Positive entry, stop and at least one target are required")
        if (self.side == "LONG" and self.stop >= self.entry) or (self.side == "SHORT" and self.stop <= self.entry):
            raise ValueError("Stop is not placed on the risk side of the entry")
        if self.created_at_utc >= self.expires_at_utc:
            raise ValueError("Plan expiry must occur after creation")
