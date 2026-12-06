"""Additive typed extension-boundary DTOs (SPI 1.1).

These are versioned data envelopes, not authorization capabilities or live services.
A strategy never receives a broker handle or a mutable account portfolio.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from typing import Any

from .contracts import StrategyProposal

SPI_VERSION = "1.1"
_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./:+-]{0,127}$")
_SHA256 = re.compile(r"^[a-fA-F0-9]{64}$")

def _id(value: str, label: str) -> None:
    if not isinstance(value, str) or not _TOKEN.fullmatch(value):
        raise ValueError(f"Invalid {label}")

def _time(value: datetime, label: str) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must have timezone information")

def require_supported_spi(version: str) -> tuple[int, int]:
    """Accept v1.0 and v1.1; fail closed on unimplemented future minor APIs."""
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+", version):
        raise ValueError("Invalid SPI version")
    major, minor = map(int, version.split("."))
    if major != 1 or minor > 1:
        raise ValueError("Unsupported SPI version")
    return major, minor

@dataclass(frozen=True, slots=True)
class InstrumentIdentity:
    """Prevent cross-venue and spot/perpetual namespace collision."""
    venue: str
    symbol: str
    asset_class: str
    instrument_type: str
    quote_currency: str
    settlement_currency: str = ""

    def __post_init__(self) -> None:
        for name in ("venue", "symbol", "asset_class", "instrument_type", "quote_currency"):
            _id(getattr(self, name), name)
        if self.settlement_currency:
            _id(self.settlement_currency, "settlement_currency")

@dataclass(frozen=True, slots=True)
class SnapshotIdentity:
    instrument: InstrumentIdentity
    asof_utc: datetime
    snapshot_sha256: str
    data_version: str
    feature_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.instrument, InstrumentIdentity):
            raise ValueError("Invalid instrument identity")
        _time(self.asof_utc, "snapshot as-of")
        if not isinstance(self.snapshot_sha256, str) or not _SHA256.fullmatch(self.snapshot_sha256):
            raise ValueError("Invalid snapshot SHA256")
        _id(self.data_version, "data_version")
        _id(self.feature_version, "feature_version")

@dataclass(frozen=True, slots=True)
class StrategyInvocation:
    """Research/live labels are observational metadata, not execution authority."""
    run_id: str
    extension_id: str
    extension_version: str
    strategy_instance_id: str
    snapshot: SnapshotIdentity
    mode: str = "RESEARCH"

    def __post_init__(self) -> None:
        for name in ("run_id", "extension_id", "extension_version", "strategy_instance_id"):
            _id(getattr(self, name), name)
        if not isinstance(self.snapshot, SnapshotIdentity):
            raise ValueError("Invalid snapshot")
        if self.mode not in {"RESEARCH", "SHADOW", "PAPER", "LIVE"}:
            raise ValueError("Invalid invocation mode")

@dataclass(frozen=True, slots=True)
class PositionExposure:
    instrument: InstrumentIdentity
    quantity: float
    notional_in_account_currency: float

    def __post_init__(self) -> None:
        if not isinstance(self.instrument, InstrumentIdentity):
            raise ValueError("Invalid position instrument")
        if not (math.isfinite(self.quantity) and math.isfinite(self.notional_in_account_currency)):
            raise ValueError("Invalid portfolio exposure")

@dataclass(frozen=True, slots=True)
class PortfolioSnapshot:
    """Read-only, point-in-time portfolio context; no broker credentials."""
    account_ref: str
    asof_utc: datetime
    account_currency: str
    equity: float
    reserved_risk: float
    exposures: tuple[PositionExposure, ...] = ()

    def __post_init__(self) -> None:
        _id(self.account_ref, "account_ref")
        _time(self.asof_utc, "portfolio as-of")
        _id(self.account_currency, "account_currency")
        if not (math.isfinite(self.equity) and self.equity >= 0):
            raise ValueError("Invalid portfolio equity")
        if not (math.isfinite(self.reserved_risk) and self.reserved_risk >= 0):
            raise ValueError("Invalid reserved risk")
        if not isinstance(self.exposures, tuple) or any(not isinstance(x, PositionExposure) for x in self.exposures):
            raise ValueError("Invalid portfolio exposures")

@dataclass(frozen=True, slots=True)
class RiskReviewRequest:
    """A request for independent risk review; not permission to execute."""
    invocation: StrategyInvocation
    proposal: StrategyProposal
    portfolio: PortfolioSnapshot

    def __post_init__(self) -> None:
        if not isinstance(self.invocation, StrategyInvocation):
            raise ValueError("Invalid invocation")
        if not isinstance(self.proposal, StrategyProposal):
            raise ValueError("Invalid strategy proposal")
        if not isinstance(self.portfolio, PortfolioSnapshot):
            raise ValueError("Invalid portfolio")
        if self.portfolio.asof_utc > self.invocation.snapshot.asof_utc:
            raise ValueError("Portfolio snapshot is from the future")
        if self.proposal.state != "READY" or self.proposal.geometry is None:
            raise ValueError("Only complete READY proposals may be submitted for risk review")

@dataclass(frozen=True, slots=True)
class AuditRecord:
    """Immutable bounded audit payload with linked run/snapshot provenance."""
    event_id: str
    run_id: str
    extension_id: str
    asof_utc: datetime
    event_type: str
    payload_json: str

    def __post_init__(self) -> None:
        for name in ("event_id", "run_id", "extension_id", "event_type"):
            _id(getattr(self, name), name)
        _time(self.asof_utc, "audit time")
        if not isinstance(self.payload_json, str) or len(self.payload_json) > 16_000:
            raise ValueError("Invalid audit JSON")
        data = json.loads(self.payload_json)
        if not isinstance(data, dict):
            raise ValueError("Audit payload must be an object")

    @classmethod
    def create(cls, event_id: str, invocation: StrategyInvocation, event_type: str,
               details: dict[str, Any]) -> "AuditRecord":
        payload = {"snapshot_sha256": invocation.snapshot.snapshot_sha256,
                   "strategy_instance_id": invocation.strategy_instance_id,
                   "mode": invocation.mode, "details": details}
        return cls(event_id, invocation.run_id, invocation.extension_id,
                   invocation.snapshot.asof_utc, event_type,
                   json.dumps(payload, sort_keys=True, allow_nan=False, ensure_ascii=True))
