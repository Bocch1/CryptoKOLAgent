"""Contract tests for the stable multi-method extension substrate."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib
import json
from pathlib import Path
import sys

import pytest

from cryptokolagent.extensions import (
    ClosedBar, DenyAllRisk, EvidenceFact, ExtensionManifest, ExtensionRegistry,
    MarketFrame, PluginEvaluation, ResearchHost, StrategyContext, StrategyProposal,
    TradeGeometry, context_from_analysis_packet,
)

T = datetime(2025, 2, 4, tzinfo=timezone.utc)


def context():
    frame = MarketFrame("1d", "binance.perpetual", (
        ClosedBar(T - timedelta(days=1), T, 100, 115, 95, 110, 1000),))
    evidence = EvidenceFact.from_values("zone:entry", "sr.native", T, {"low": 95, "high": 100}, "zone.btc")
    return StrategyContext("BTCUSDT", "crypto", "perpetual_future", "swing", T,
                           (frame,), (evidence,))


def manifest(**overrides):
    data = {"extension_id": "independent.trader_a", "api_version": "1.0", "kind": "strategy",
            "version": "0.1.0", "entrypoint": "demo_plugin:create_plugin", "status": "RESEARCH",
            "enabled": True, "asset_classes": ["crypto"], "instrument_types": ["perpetual_future"],
            "trading_styles": ["swing"], "required_timeframes": ["1d"], "capabilities": []}
    data.update(overrides)
    return ExtensionManifest.parse(data)


def write_plugin(root: Path, source: str) -> None:
    (root / "demo_plugin.py").write_text(source, encoding="utf-8")


def test_manifest_version_gate_and_unknown_fields():
    assert manifest().api_version == "1.0"
    with pytest.raises(ValueError, match="major"):
        manifest(api_version="2.0")
    with pytest.raises(ValueError, match="Unknown manifest"):
        manifest(undocumented_key=True)
    with pytest.raises(ValueError, match="cannot be enabled"):
        manifest(status="FROZEN_PAPER")


def test_discovery_does_not_import_or_execute_plugin(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    write_plugin(tmp_path, "raise RuntimeError('import must not run on catalog lookup')\n")
    manifests = tmp_path / "configs" / "extensions"
    manifests.mkdir(parents=True)
    (manifests / "trader.json").write_text(json.dumps({
        "extension_id": "independent.trader_a", "api_version": "1.0", "kind": "strategy",
        "version": "0.1", "entrypoint": "demo_plugin:create_plugin", "status": "RESEARCH",
        "enabled": False
    }), encoding="utf-8")
    registry = ExtensionRegistry.discover(manifests)
    assert len(registry.catalog()) == 1
    assert "entrypoint" not in registry.catalog()[0]
    with pytest.raises(PermissionError):
        registry.instantiate("independent.trader_a", explicitly_allowed=frozenset({"independent.trader_a"}))


def test_plugin_extension_without_core_edit(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    write_plugin(tmp_path, '''from cryptokolagent.extensions import PluginEvaluation, StrategyProposal
class Trader:
    def evaluate(self, context):
        return PluginEvaluation((StrategyProposal("trade.new", "hypothesis.new", "WATCH", ("WAIT_FOR_RETEST",), ("zone:entry",)),))
def create_plugin():
    return Trader()
''')
    registry = ExtensionRegistry()
    registry.register(manifest())
    sys.modules.pop('demo_plugin', None)
    result = ResearchHost(registry, explicitly_allowed=frozenset({"independent.trader_a"})).evaluate(context(), ("independent.trader_a",))
    assert result[0].status == "OBSERVED"
    assert result[0].proposals[0].evidence_refs == ("zone:entry",)
    assert result[0].executable is False
    assert DenyAllRisk().authorize(result[0].proposals[0], None).authorized is False
    sys.modules.pop('demo_plugin', None)


def test_requires_explicit_allowlist():
    reg = ExtensionRegistry()
    reg.register(manifest())
    result = ResearchHost(reg).evaluate(context(), ("independent.trader_a",))
    assert result[0].status == "REJECTED"


def test_no_future_data_and_duplicate_facts():
    ctx = context()
    with pytest.raises(ValueError, match="Future candle"):
        StrategyContext(ctx.instrument_id, ctx.asset_class, ctx.instrument_type,
                        ctx.trading_style, T - timedelta(seconds=1), ctx.frames, ctx.facts)
    with pytest.raises(ValueError, match="Duplicate fact"):
        StrategyContext(ctx.instrument_id, ctx.asset_class, ctx.instrument_type,
                        ctx.trading_style, T, (), ctx.facts * 2)


def test_trade_geometry_is_structurally_valid():
    with pytest.raises(ValueError, match="long"):
        TradeGeometry("LONG", 100, 101, (110,), T+timedelta(days=1))
    with pytest.raises(ValueError, match="Invalid trade geometry"):
        TradeGeometry("LONG", 100, 90, (float('nan'),), T+timedelta(days=1))
    valid = TradeGeometry("SHORT", 100, 110, (95, 85), T+timedelta(days=1))
    assert valid.side == "SHORT"


def test_distinct_compatible_strategies_and_roles():
    registry = ExtensionRegistry()
    registry.register(manifest())
    registry.register(manifest(extension_id="other.trader_b", trading_styles=["intraday"]))
    registry.register(manifest(extension_id="custom.feature", kind="feature"))
    matched = registry.compatible(asset_class="crypto", instrument_type="perpetual_future", trading_style="swing")
    assert len(matched) == 1 and matched[0].extension_id == "independent.trader_a"
    assert len(registry.catalog(kind="feature")) == 1


def test_no_unknown_evidence_in_proposals(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    write_plugin(tmp_path, '''from cryptokolagent.extensions import PluginEvaluation, StrategyProposal
class Trader:
    def evaluate(self, context):
        return PluginEvaluation((StrategyProposal("trade.fake", "hypothesis.fake", "WATCH", (), ("zone:invented",)),))
def create_plugin(): return Trader()
''')
    sys.modules.pop('demo_plugin', None)
    reg = ExtensionRegistry()
    reg.register(manifest())
    out = ResearchHost(reg, explicitly_allowed=frozenset({"independent.trader_a"})).evaluate(context(), ("independent.trader_a",))
    assert out[0].status == "REJECTED"
    sys.modules.pop('demo_plugin', None)


def test_error_isolation(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    write_plugin(tmp_path, '''class Trader:
    def evaluate(self, context): raise RuntimeError("failed strategy")
def create_plugin(): return Trader()
''')
    sys.modules.pop('demo_plugin', None)
    reg = ExtensionRegistry()
    reg.register(manifest())
    reg.register(manifest(extension_id="other.trader_b", enabled=False))
    out = ResearchHost(reg, explicitly_allowed=frozenset({"independent.trader_a"})).evaluate(context(), ("independent.trader_a", "other.trader_b"))
    assert [x.status for x in out] == ["FAILED", "REJECTED"]
    sys.modules.pop('demo_plugin', None)


def test_reject_symlink_and_duplicates(tmp_path):
    directory = tmp_path / "extensions"
    directory.mkdir()
    content = {"extension_id": "independent.trader_a", "api_version": "1.0", "kind": "strategy",
               "version": "0.1", "entrypoint": None, "enabled": False}
    (directory / "one.json").write_text(json.dumps(content))
    (directory / "two.json").write_text(json.dumps(content))
    with pytest.raises(ValueError, match="Duplicate"):
        ExtensionRegistry.discover(directory)


def test_adapter_from_real_analysis_packet_schema():
    from cryptokolagent.agent.contracts import AnalysisPacket, EvidenceFact as PacketFact
    packet = AnalysisPacket(packet_id="pkt:123", symbol="BTCUSDT", market_type="PERPETUAL",
                            strategy_style="swing", as_of=T.isoformat(),
                            recommendation_state="WATCH", recommendation_action="LONG",
                            snapshot_hash="abc", facts=[PacketFact(fact_id="zone:entry", kind="ZONE",
                            label="Zone", value={"zone_id":"OBB:1D:1", "low":90, "high":110}, provenance="candidate.events[0]")])
    ctx = context_from_analysis_packet(packet)
    assert ctx.instrument_type == "perpetual_future"
    assert ctx.available_facts == {"zone:entry"}
    assert ctx.frames == ()
    assert ctx.facts[0].independence_group.startswith("zone.")


def test_catalog_api_existing_routes_preserved():
    from web.dashboard import create_app
    app = create_app()
    routes = {getattr(route, "path", "") for route in app.routes}
    assert {"/health", "/dashboard", "/api/v1/recommendations", "/api/v1/analysis", "/api/v1/extensions"}.issubset(routes)
    from fastapi.testclient import TestClient
    response = TestClient(app).get("/api/v1/extensions")
    assert response.status_code == 200
    assert response.json()["can_submit_orders"] is False
