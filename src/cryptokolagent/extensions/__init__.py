"""CryptoKOLAgent extensibility interfaces, API version 1."""
from .contracts import (API_MAJOR, ClosedBar, EvidenceFact, ExtensionManifest,
                        MarketFrame, PluginEvaluation, StrategyContext,
                        StrategyProposal, TradeGeometry)
from .registry import ExtensionRegistry
from .runner import ExtensionRun, ResearchHost
from .ports import DenyAllRisk, RiskVerdict

__all__ = ["API_MAJOR", "ClosedBar", "EvidenceFact", "ExtensionManifest", "MarketFrame",
           "PluginEvaluation", "StrategyContext", "StrategyProposal", "TradeGeometry",
           "ExtensionRegistry", "ExtensionRun", "ResearchHost", "DenyAllRisk", "RiskVerdict"]

from .bridges import context_from_analysis_packet
__all__.append("context_from_analysis_packet")

# Optional SPI 1.1 DTOs are additive; existing v1.0 imports remain stable.
from .contracts_v1_1 import (SPI_VERSION, InstrumentIdentity, SnapshotIdentity,
    StrategyInvocation, PositionExposure, PortfolioSnapshot, RiskReviewRequest,
    AuditRecord, require_supported_spi)
__all__.extend(["SPI_VERSION", "InstrumentIdentity", "SnapshotIdentity",
    "StrategyInvocation", "PositionExposure", "PortfolioSnapshot",
    "RiskReviewRequest", "AuditRecord", "require_supported_spi"])

# Version-bound research host (SPI 1.0/1.1), opt-in and non-executable.
from .research_runtime import (MAX_PROPOSALS_PER_EVALUATION, ResearchReadiness,
    ResearchObservation, VersionedResearchHost, research_readiness)
__all__.extend(["MAX_PROPOSALS_PER_EVALUATION", "ResearchReadiness",
    "ResearchObservation", "VersionedResearchHost", "research_readiness"])
