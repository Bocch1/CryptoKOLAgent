"""Stable v1 extension data contracts; all results are non-executable proposals.

These contracts intentionally contain neither broker clients nor order permissions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import re
from typing import Any

API_MAJOR = 1
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./:+-]*$")
_KIND_ID = re.compile(r"^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*$")
_STATUS = frozenset({"RESEARCH", "SHADOW", "FROZEN_PAPER", "APPROVED", "RETIRED"})


def _utc(value: datetime, label: str) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must have timezone information")


def _identifier(value: str, label: str) -> None:
    if not isinstance(value, str) or len(value) > 128 or not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"Invalid {label}")


@dataclass(frozen=True, slots=True)
class ExtensionManifest:
    """Metadata-only registration; discovery never executes an entrypoint."""

    extension_id: str
    api_version: str
    kind: str
    version: str
    entrypoint: str | None
    status: str = "RESEARCH"
    enabled: bool = False
    asset_classes: tuple[str, ...] = ()
    instrument_types: tuple[str, ...] = ()
    trading_styles: tuple[str, ...] = ()
    required_timeframes: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    description: str = ""
    minimum_closed_bars: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not _KIND_ID.fullmatch(self.extension_id) or len(self.extension_id) > 128:
            raise ValueError("Invalid extension_id")
        if not _KIND_ID.fullmatch(self.kind) or len(self.kind) > 64:
            raise ValueError("Invalid kind")
        if not isinstance(self.api_version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+", self.api_version):
            raise ValueError("api_version must follow MAJOR.MINOR")
        if int(self.api_version.split('.')[0]) != API_MAJOR:
            raise ValueError("Unsupported extension API major version")
        if not isinstance(self.version, str) or not self.version or len(self.version) > 80:
            raise ValueError("Invalid extension version")
        if self.status not in _STATUS:
            raise ValueError("Unknown extension lifecycle status")
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        if self.entrypoint is not None:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*", self.entrypoint):
                raise ValueError("Invalid Python factory entrypoint")
        if self.enabled and (self.entrypoint is None or self.status in {"RETIRED", "FROZEN_PAPER"}):
            raise ValueError("Retired, frozen or missing-entrypoint extensions cannot be enabled")
        for key in ("asset_classes", "instrument_types", "trading_styles", "required_timeframes", "capabilities"):
            values = getattr(self, key)
            if not isinstance(values, tuple) or len(values) > 50:
                raise ValueError(f"Invalid {key}")
            for value in values:
                _identifier(value, key)
        if not isinstance(self.minimum_closed_bars, tuple) or len(self.minimum_closed_bars) > 50:
            raise ValueError("Invalid minimum_closed_bars")
        seen_timeframes: set[str] = set()
        for entry in self.minimum_closed_bars:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValueError("Invalid history requirement")
            timeframe, count = entry
            _identifier(timeframe, "minimum history timeframe")
            if type(count) is not int or not 1 <= count <= 100_000:
                raise ValueError("History count must be a positive bounded integer")
            if timeframe in seen_timeframes:
                raise ValueError("Duplicate history timeframe")
            seen_timeframes.add(timeframe)
        if len(self.description) > 500:
            raise ValueError("Description too long")

    @classmethod
    def parse(cls, data: dict[str, Any]) -> "ExtensionManifest":
        if not isinstance(data, dict):
            raise ValueError("Manifest must be an object")
        allowed = set(cls.__dataclass_fields__)
        if set(data) - allowed:
            raise ValueError("Unknown manifest fields")
        values = dict(data)
        for name in ("asset_classes", "instrument_types", "trading_styles", "required_timeframes", "capabilities"):
            items = values.get(name, [])
            if not isinstance(items, list):
                raise ValueError(f"Manifest {name} must be a list")
            values[name] = tuple(items)
        minimum = values.get("minimum_closed_bars", {})
        if not isinstance(minimum, dict) or len(minimum) > 50:
            raise ValueError("minimum_closed_bars must be a timeframe-to-count object")
        values["minimum_closed_bars"] = tuple(sorted(minimum.items()))
        return cls(**values)

    def compatible(self, asset_class: str, instrument_type: str, trading_style: str) -> bool:
        return ((not self.asset_classes or asset_class in self.asset_classes)
                and (not self.instrument_types or instrument_type in self.instrument_types)
                and (not self.trading_styles or trading_style in self.trading_styles))

    def public_dict(self) -> dict[str, Any]:
        output = {key: list(getattr(self, key)) if isinstance(getattr(self, key), tuple)
                  else getattr(self, key) for key in self.__dataclass_fields__ if key != "entrypoint"}
        output["minimum_closed_bars"] = dict(self.minimum_closed_bars)
        return output


@dataclass(frozen=True, slots=True)
class EvidenceFact:
    fact_id: str
    source_id: str
    asof_utc: datetime
    payload_json: str
    independence_group: str = ""

    def __post_init__(self) -> None:
        _identifier(self.fact_id, "fact_id")
        _identifier(self.source_id, "source_id")
        _utc(self.asof_utc, "fact timestamp")
        if self.independence_group:
            _identifier(self.independence_group, "independence_group")
        data = json.loads(self.payload_json)
        if not isinstance(data, dict) or len(self.payload_json) > 16000:
            raise ValueError("Evidence payload must be a bounded JSON object")

    @classmethod
    def from_values(cls, fact_id: str, source_id: str, asof_utc: datetime,
                    values: dict[str, Any], independence_group: str = "") -> "EvidenceFact":
        return cls(fact_id, source_id, asof_utc,
                   json.dumps(values, ensure_ascii=True, sort_keys=True, allow_nan=False), independence_group)


@dataclass(frozen=True, slots=True)
class ClosedBar:
    opened_at_utc: datetime
    closed_at_utc: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    def __post_init__(self) -> None:
        _utc(self.opened_at_utc, "bar open")
        _utc(self.closed_at_utc, "bar close")
        if self.opened_at_utc >= self.closed_at_utc:
            raise ValueError("Bar has invalid timestamps")
        if any(not math.isfinite(v) for v in (self.open, self.high, self.low, self.close, self.volume)):
            raise ValueError("Bar contains invalid numeric values")
        if self.low <= 0 or self.low > min(self.open, self.close) or self.high < max(self.open, self.close) or self.volume < 0:
            raise ValueError("Bar OHLCV inconsistency")


@dataclass(frozen=True, slots=True)
class MarketFrame:
    timeframe: str
    source_id: str
    bars: tuple[ClosedBar, ...]

    def __post_init__(self) -> None:
        _identifier(self.timeframe, "timeframe")
        _identifier(self.source_id, "source_id")
        if not isinstance(self.bars, tuple):
            raise ValueError("bars must be an immutable tuple")
        if any(self.bars[i].closed_at_utc >= self.bars[i+1].closed_at_utc for i in range(len(self.bars)-1)):
            raise ValueError("Bars must be chronological and unique")


@dataclass(frozen=True, slots=True)
class StrategyContext:
    instrument_id: str
    asset_class: str
    instrument_type: str
    trading_style: str
    asof_utc: datetime
    frames: tuple[MarketFrame, ...] = ()
    facts: tuple[EvidenceFact, ...] = ()
    context_version: str = "1.0"

    def __post_init__(self) -> None:
        _identifier(self.instrument_id, "instrument_id")
        for label in ("asset_class", "instrument_type", "trading_style"):
            _identifier(getattr(self, label), label)
        _utc(self.asof_utc, "context as-of time")
        if not isinstance(self.frames, tuple) or not isinstance(self.facts, tuple):
            raise ValueError("Frames and facts must be tuples")
        if len({frame.timeframe for frame in self.frames}) != len(self.frames):
            raise ValueError("Duplicate timeframe")
        if len({fact.fact_id for fact in self.facts}) != len(self.facts):
            raise ValueError("Duplicate fact ID")
        if any(bar.closed_at_utc > self.asof_utc for frame in self.frames for bar in frame.bars):
            raise ValueError("Future candle in strategy context")
        if any(fact.asof_utc > self.asof_utc for fact in self.facts):
            raise ValueError("Future evidence in strategy context")

    @property
    def available_facts(self) -> frozenset[str]:
        return frozenset(fact.fact_id for fact in self.facts)


@dataclass(frozen=True, slots=True)
class TradeGeometry:
    side: str
    entry: float
    stop: float
    targets: tuple[float, ...]
    expires_at_utc: datetime

    def __post_init__(self) -> None:
        if self.side not in {"LONG", "SHORT"}:
            raise ValueError("Invalid trade side")
        if not isinstance(self.targets, tuple) or not self.targets:
            raise ValueError("Targets must be a nonempty immutable tuple")
        if not all(math.isfinite(x) and x > 0 for x in (self.entry, self.stop, *self.targets)):
            raise ValueError("Invalid trade geometry values")
        if self.side == "LONG" and (self.stop >= self.entry or any(t <= self.entry for t in self.targets)):
            raise ValueError("Invalid long trade geometry")
        if self.side == "SHORT" and (self.stop <= self.entry or any(t >= self.entry for t in self.targets)):
            raise ValueError("Invalid short trade geometry")
        _utc(self.expires_at_utc, "plan expiry")


@dataclass(frozen=True, slots=True)
class StrategyProposal:
    proposal_id: str
    hypothesis_id: str
    state: str
    reason_codes: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    geometry: TradeGeometry | None = None

    def __post_init__(self) -> None:
        _identifier(self.proposal_id, "proposal_id")
        _identifier(self.hypothesis_id, "hypothesis_id")
        if self.state not in {"WATCH", "READY", "INVALIDATED"}:
            raise ValueError("Invalid research proposal state")
        if self.state != "READY" and self.geometry is not None:
            raise ValueError("Only READY proposals may contain trade geometry")
        if not isinstance(self.reason_codes, tuple) or not isinstance(self.evidence_refs, tuple):
            raise ValueError("Reason codes and evidence references must be tuples")
        for reason in self.reason_codes:
            _identifier(reason, "reason code")
        for ref in self.evidence_refs:
            _identifier(ref, "evidence reference")


@dataclass(frozen=True, slots=True)
class PluginEvaluation:
    proposals: tuple[StrategyProposal, ...]
    explanation_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.proposals, tuple) or not isinstance(self.explanation_codes, tuple):
            raise ValueError("Plugin outputs must be immutable tuples")
        if len({p.proposal_id for p in self.proposals}) != len(self.proposals):
            raise ValueError("Duplicate proposal ID")
