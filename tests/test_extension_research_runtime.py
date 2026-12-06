"""Versioned SPI host tests: real interfaces, synthetic plugins, no external calls."""
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import pytest

from cryptokolagent.extensions import (
    ClosedBar, EvidenceFact, ExtensionManifest, ExtensionRegistry, MarketFrame,
    PluginEvaluation, StrategyContext, StrategyProposal, TradeGeometry,
    InstrumentIdentity, SnapshotIdentity, StrategyInvocation,
    VersionedResearchHost, research_readiness,
)

AT = datetime(2025, 2, 4, tzinfo=timezone.utc)


def manifest(version="1.1", *, enabled=True, **overrides):
    data = {"extension_id": "trader.new_method", "api_version": version,
            "kind": "strategy", "version": "2.0", "entrypoint": "plugin_example:make",
            "enabled": enabled, "status": "RESEARCH", "required_timeframes": ["1d"],
            "minimum_closed_bars": {"1d": 1}}
    data.update(overrides)
    return ExtensionManifest.parse(data)


def context():
    bar = ClosedBar(AT - timedelta(days=1), AT, 100, 110, 90, 105, 1000)
    fact = EvidenceFact.from_values("zone:123", "sr.native", AT, {"low": 90, "high": 100})
    return StrategyContext("BTCUSDT", "crypto", "perpetual_future", "swing", AT,
                           (MarketFrame("1d", "binance.perpetual", (bar,)),), (fact,))


def invocation(*, mode="RESEARCH", version="2.0", symbol="BTCUSDT", asof=AT,
               extension_id="trader.new_method"):
    symbol_identity = InstrumentIdentity("binance", symbol, "crypto", "perpetual_future", "USDT")
    snapshot = SnapshotIdentity(symbol_identity, asof, "a" * 64, "local-v1", "sr-v1")
    return StrategyInvocation("run.123", extension_id, version, "instance.1", snapshot, mode)


class FakeRegistry(ExtensionRegistry):
    def __init__(self, manifest_value, plugin):
        super().__init__()
        self.register(manifest_value)
        self.plugin = plugin
        self.load_count = 0

    def instantiate(self, extension_id, *, explicitly_allowed):
        self.load_count += 1
        if extension_id not in explicitly_allowed:
            raise PermissionError("Disabled")
        return self.plugin


def proposal(*, evidence=("zone:123",), expired=False):
    geometry = TradeGeometry("LONG", 100, 95, (110,),
                             AT - timedelta(seconds=1) if expired else AT + timedelta(days=1))
    return StrategyProposal("trade.1", "hypothesis.1", "READY", (), evidence, geometry)


def test_spi_11_evaluates_with_invocation_and_provenance():
    received = []
    class Trader:
        def evaluate(self, ctx, run):
            received.append((ctx, run))
            return PluginEvaluation((proposal(),))
    reg = FakeRegistry(manifest(), Trader())
    ctx, inv = context(), invocation()
    out = VersionedResearchHost(reg, explicitly_allowed=frozenset({inv.extension_id})).evaluate(ctx, inv)
    assert out.status == "OBSERVED" and not out.executable
    assert out.proposals[0].evidence_refs == ("zone:123",)
    assert received == [(ctx, inv)] and reg.load_count == 1
    audit = json.loads(out.audit_record.payload_json)
    assert audit["snapshot_sha256"] == "a" * 64
    assert audit["strategy_instance_id"] == "instance.1"
    assert audit["details"]["proposal_count"] == 1


def test_legacy_spi_10_one_argument_signature_still_supported():
    class Legacy:
        def evaluate(self, ctx):
            return PluginEvaluation((StrategyProposal("trade.1", "hypothesis.1", "WATCH", (), ()),))
    reg = FakeRegistry(manifest("1.0"), Legacy())
    out = VersionedResearchHost(reg, explicitly_allowed=frozenset({"trader.new_method"})).evaluate(context(), invocation())
    assert out.status == "OBSERVED" and out.proposals[0].state == "WATCH"


@pytest.mark.parametrize("params,expected", [
    ({"mode": "PAPER"}, "RESEARCH_MODE_ONLY"),
    ({"mode": "LIVE"}, "RESEARCH_MODE_ONLY"),
    ({"version": "5.0"}, "INVOCATION_MANIFEST_MISMATCH"),
    ({"symbol": "ETHUSDT"}, "SNAPSHOT_CONTEXT_MISMATCH"),
    ({"asof": AT + timedelta(seconds=1)}, "SNAPSHOT_CONTEXT_MISMATCH"),
    ({"extension_id": "trader.unknown"}, "UNKNOWN_EXTENSION"),
])
def test_rejected_or_skipped_requests_never_import_plugin(params, expected):
    reg = FakeRegistry(manifest(), object())
    out = VersionedResearchHost(reg, explicitly_allowed=frozenset({"trader.new_method"})).evaluate(context(), invocation(**params))
    assert out.status in {"SKIPPED", "REJECTED"}
    assert out.reason_code == expected and reg.load_count == 0
    assert out.audit_record and not out.executable


def test_allowlist_and_manifest_disabled_are_strict():
    class Malicious:
        def evaluate(self, *_):
            raise AssertionError("Must not run")
    reg = FakeRegistry(manifest(), Malicious())
    host = VersionedResearchHost(reg)
    assert host.evaluate(context(), invocation()).reason_code == "PLUGIN_NOT_ALLOWED"
    reg2 = FakeRegistry(manifest(enabled=False), Malicious())
    host2 = VersionedResearchHost(reg2, explicitly_allowed=frozenset({"trader.new_method"}))
    assert host2.evaluate(context(), invocation()).reason_code == "PLUGIN_NOT_ALLOWED"
    assert reg.load_count == 0 and reg2.load_count == 0


def test_preflight_history_without_plugin_execution():
    reg = FakeRegistry(manifest(minimum_closed_bars={"1d": 3}), object())
    inv = invocation()
    readiness = research_readiness(reg.get(inv.extension_id), context(), inv,
                                  explicitly_allowed=frozenset({inv.extension_id}))
    assert readiness.ready is False
    assert readiness.reason_code == "INSUFFICIENT_CLOSED_HISTORY"


def test_unsupported_future_minor_fails_before_plugin_loading():
    reg = FakeRegistry(manifest("1.2"), object())
    out = VersionedResearchHost(reg, explicitly_allowed=frozenset({"trader.new_method"})).evaluate(context(), invocation())
    assert out.reason_code == "UNSUPPORTED_SPI_VERSION" and reg.load_count == 0


def test_invalid_fact_reference_is_rejected_and_not_exported():
    class Trader:
        def evaluate(self, ctx, inv):
            return PluginEvaluation((proposal(evidence=("zone:invented",)),))
    reg = FakeRegistry(manifest(), Trader())
    out = VersionedResearchHost(reg, explicitly_allowed=frozenset({"trader.new_method"})).evaluate(context(), invocation())
    assert out.status == "REJECTED" and out.proposals == ()
    assert out.reason_code == "INVALID_PLUGIN_RESULT"


def test_stale_geometry_is_rejected():
    class Trader:
        def evaluate(self, ctx, inv):
            return PluginEvaluation((proposal(expired=True),))
    reg = FakeRegistry(manifest(), Trader())
    out = VersionedResearchHost(reg, explicitly_allowed=frozenset({"trader.new_method"})).evaluate(context(), invocation())
    assert out.status == "REJECTED" and out.proposals == ()


def test_plugin_errors_do_not_affect_baseline_and_do_not_expose_error_string():
    class Trader:
        def evaluate(self, ctx, inv):
            raise RuntimeError("SECRET_API_KEY_VALUE")
    reg = FakeRegistry(manifest(), Trader())
    out = VersionedResearchHost(reg, explicitly_allowed=frozenset({"trader.new_method"})).evaluate(context(), invocation())
    assert out.status == "FAILED" and out.reason_code == "PLUGIN_RUNTIME_ERROR"
    assert "SECRET" not in repr(out) and out.audit_record is not None


def test_overlarge_proposal_list_rejected():
    class Trader:
        def evaluate(self, ctx, inv):
            # Construct a malformed object to test host boundary, not the DTO initializer.
            oversized = object.__new__(PluginEvaluation)
            object.__setattr__(oversized, "proposals", (proposal(),) * 129)
            object.__setattr__(oversized, "explanation_codes", ())
            return oversized
    reg = FakeRegistry(manifest(), Trader())
    out = VersionedResearchHost(reg, explicitly_allowed=frozenset({"trader.new_method"})).evaluate(context(), invocation())
    assert out.status == "REJECTED" and not out.proposals


def test_research_runtime_is_not_exposed_as_order_authority():
    from cryptokolagent.extensions import DenyAllRisk, ResearchHost
    assert DenyAllRisk().authorize(proposal(), None).authorized is False
    assert ResearchHost is not VersionedResearchHost
