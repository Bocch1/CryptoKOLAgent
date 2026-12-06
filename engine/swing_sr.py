"""Deprecated compatibility shim.

Support/resistance is market structure, not Swing-specific engine logic.
New code must import from ``market_structure.support_resistance``.
This shim exists only so older integrations do not break during migration.
"""
from cryptokolagent.analysis.market_structure.support_resistance_engine import (
    SR_ENGINE_VERSION,
    SupportResistanceConfig,
    SupportResistanceEngine,
    build_candidate_sr_ai_payload,
)

# Backward-compatible aliases only.  Do not use in new code.
SREngineConfig = SupportResistanceConfig
SwingSupportResistanceEngine = SupportResistanceEngine

__all__ = [
    "SR_ENGINE_VERSION",
    "SupportResistanceConfig",
    "SupportResistanceEngine",
    "SREngineConfig",
    "SwingSupportResistanceEngine",
    "build_candidate_sr_ai_payload",
]
