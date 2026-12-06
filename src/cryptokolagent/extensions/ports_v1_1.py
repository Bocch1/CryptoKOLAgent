"""Typed future ports; no providers, brokers or model clients are instantiated.

Implementations can be introduced through adapters without changing strategies.
"""
from __future__ import annotations

from datetime import datetime
from typing import Protocol, Any
from .contracts import EvidenceFact, MarketFrame, PluginEvaluation, StrategyContext
from .contracts_v1_1 import (AuditRecord, InstrumentIdentity, PortfolioSnapshot,
                             RiskReviewRequest, SnapshotIdentity, StrategyInvocation)
from .ports import RiskVerdict


class ClockPort(Protocol):
    def now_utc(self) -> datetime: ...


class InstrumentCatalogPort(Protocol):
    def resolve(self, venue: str, symbol: str, instrument_type: str) -> InstrumentIdentity: ...


class HistoricalMarketPort(Protocol):
    def closed_frame(self, snapshot: SnapshotIdentity, timeframe: str, minimum_bars: int) -> MarketFrame: ...


class EvidenceFeaturePort(Protocol):
    def collect(self, context: StrategyContext) -> tuple[EvidenceFact, ...]: ...


class VersionedStrategyPort(Protocol):
    def evaluate(self, context: StrategyContext, invocation: StrategyInvocation) -> PluginEvaluation: ...


class IsolatedResearchExecutorPort(Protocol):
    """For future process isolation; the existing local ResearchHost is trusted-code only."""
    def evaluate_bounded(self, invocation: StrategyInvocation, context: StrategyContext) -> PluginEvaluation: ...


class PortfolioReadPort(Protocol):
    def snapshot(self, account_ref: str, asof_utc: datetime) -> PortfolioSnapshot: ...


class IndependentRiskReviewPort(Protocol):
    def review(self, request: RiskReviewRequest) -> RiskVerdict: ...


class ExecutionGatewayPort(Protocol):
    """Only a privileged application adapter may call this port after risk authorization."""
    def submit_authorized(self, authorized_order: Any) -> Any: ...


class AuditLogPort(Protocol):
    def append(self, record: AuditRecord) -> None: ...


class StrategyStatePort(Protocol):
    """A strategy_instance_id scope prevents cross-strategy state pollution."""
    def load(self, strategy_instance_id: str, key: str, *, asof_utc: datetime) -> bytes | None: ...
    def save(self, strategy_instance_id: str, key: str, value: bytes, *, asof_utc: datetime) -> None: ...
