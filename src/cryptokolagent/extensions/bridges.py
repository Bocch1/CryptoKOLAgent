"""Read-only interoperability with the already installed AnalysisPacket v1.

The adapter does not synthesize OHLCV bars or promote proposal states.
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
from typing import Any

from .contracts import EvidenceFact, StrategyContext


def context_from_analysis_packet(packet: Any, *, asset_class: str = "crypto") -> StrategyContext:
    if getattr(packet, "schema_version", None) != "analysis-packet-v1":
        raise ValueError("Unsupported AnalysisPacket schema")
    try:
        asof = datetime.fromisoformat(packet.as_of.replace("Z", "+00:00"))
    except (ValueError, AttributeError) as exc:
        raise ValueError("Invalid AnalysisPacket as-of time") from exc
    if asof.tzinfo is None:
        raise ValueError("AnalysisPacket as-of time is timezone-naive")
    product = str(packet.market_type).lower()
    market_type = {"perpetual": "perpetual_future", "spot": "spot",
                   "futures": "dated_future"}.get(product, product)
    style = str(packet.strategy_style).lower()
    facts = []
    for item in packet.facts:
        # Provenance is often a dotted path with brackets. Normalize to a
        # stable opaque source ID rather than altering the original fact.
        source_id = "packet." + hashlib.sha256(item.provenance.encode()).hexdigest()[:16]
        origin = str(item.value.get("zone_id", "")) if isinstance(item.value, dict) else ""
        independence = "zone." + hashlib.sha256(origin.encode()).hexdigest()[:16] if origin else ""
        facts.append(EvidenceFact.from_values(item.fact_id, source_id, asof,
                                              item.value, independence_group=independence))
    return StrategyContext(instrument_id=str(packet.symbol), asset_class=asset_class,
                           instrument_type=market_type, trading_style=style,
                           asof_utc=asof, facts=tuple(facts))
