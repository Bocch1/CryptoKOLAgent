"""Stable dependency-inversion ports shared by market, strategy, AI and execution.

These are contracts only. Implementations belong to independently versioned adapters.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .contracts import MarketFrame, StrategyContext, PluginEvaluation, StrategyProposal


class MarketDataPort(Protocol):
    def closed_frame(self, instrument_id: str, timeframe: str, *, asof_utc: Any) -> MarketFrame: ...


class FeaturePort(Protocol):
    def collect(self, context: StrategyContext) -> tuple[Any, ...]: ...


class StrategyPort(Protocol):
    def evaluate(self, context: StrategyContext) -> PluginEvaluation: ...


class AIReviewPort(Protocol):
    def review(self, analysis_packet: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class RiskVerdict:
    authorized: bool
    reason_code: str


class PortfolioRiskPort(Protocol):
    def authorize(self, proposal: StrategyProposal, portfolio: Any) -> RiskVerdict: ...


class ExecutionPort(Protocol):
    def submit_authorized(self, authorization: Any) -> Any: ...


class DenyAllRisk:
    """Safe default: extensions have zero authority to place an order."""

    def authorize(self, proposal: StrategyProposal, portfolio: Any) -> RiskVerdict:
        return RiskVerdict(False, "NO_PORTFOLIO_RISK_AUTHORITY")
