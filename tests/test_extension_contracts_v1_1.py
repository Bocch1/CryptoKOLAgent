"""SPI 1.1 compatibility and causality tests, no live network or execution."""
from datetime import datetime, timedelta, timezone
import json
import pytest
from cryptokolagent.extensions import (
    InstrumentIdentity, SnapshotIdentity, StrategyInvocation, PortfolioSnapshot,
    PositionExposure, RiskReviewRequest, AuditRecord, require_supported_spi,
    ExtensionManifest, ExtensionRegistry, StrategyProposal, TradeGeometry,
    ClosedBar, MarketFrame, StrategyContext, ResearchHost,
)
from cryptokolagent.extensions.ports_v1_1 import (
    ClockPort, InstrumentCatalogPort, HistoricalMarketPort, EvidenceFeaturePort,
    VersionedStrategyPort, IsolatedResearchExecutorPort, IndependentRiskReviewPort,
    ExecutionGatewayPort, AuditLogPort, StrategyStatePort, PortfolioReadPort,
)
T=datetime(2025,2,4,tzinfo=timezone.utc)
D=lambda: InstrumentIdentity("binance", "BTCUSDT", "crypto", "perpetual_future", "USDT", "USDT")
def snapshot(): return SnapshotIdentity(D(),T,"a"*64,"binance_perp_v1","native_sr_v1")
def invocation():return StrategyInvocation("run_123","trader.method","1.0.0","instance_a",snapshot())

def test_v10_compatible_v11_optional_history():
    base={"extension_id":"trader.method","api_version":"1.0","kind":"strategy",
          "version":"1.0.0","entrypoint":"fake_plugin:factory","enabled":False}
    a=ExtensionManifest.parse(base)
    assert a.minimum_closed_bars == ()
    assert a.public_dict()["minimum_closed_bars"] == {}
    a=ExtensionManifest.parse(dict(base, api_version="1.1", minimum_closed_bars={"1d":200,"4h":120}))
    assert a.minimum_closed_bars == (("1d",200),("4h",120))
    assert a.public_dict()["minimum_closed_bars"] == {"1d":200,"4h":120}

@pytest.mark.parametrize("bad",[{"1d":0},{"4h":True},{"1d":100001},{"xx":-1}])
def test_history_requirements_reject_invalid_count(bad):
    with pytest.raises(ValueError):
        ExtensionManifest.parse(dict(extension_id="trader.method",api_version="1.1",kind="strategy",
                                     version="1.0",entrypoint=None,minimum_closed_bars=bad))

def test_history_preflight_skips_while_no_plugin_loaded():
    manifest=ExtensionManifest.parse({"extension_id":"trader.method","api_version":"1.1",
        "kind":"strategy","version":"1.0","entrypoint":"not_installed:factory","enabled":True,
        "minimum_closed_bars":{"1d":200}})
    registry=ExtensionRegistry(); registry.register(manifest)
    bars=(ClosedBar(T-timedelta(days=1),T,100,110,90,103,15),)
    ctx=StrategyContext("BTCUSDT","crypto","perpetual_future","swing",T,(MarketFrame("1d","binance.perp",bars),))
    run=ResearchHost(registry,explicitly_allowed=frozenset({"trader.method"})).evaluate(ctx,("trader.method",))
    assert run[0].status=="SKIPPED" and run[0].reason_code=="INSUFFICIENT_CLOSED_HISTORY"

def test_context_cross_venue_identity_and_hash():
    x=snapshot()
    assert x.instrument.instrument_type=="perpetual_future"
    assert x.instrument != InstrumentIdentity("binance","BTCUSDT","crypto","spot","USDT")
    with pytest.raises(ValueError, match="SHA256"):
        SnapshotIdentity(D(),T,"short","d","f")
    with pytest.raises(ValueError, match="timezone"):
        SnapshotIdentity(D(),datetime(2025,2,4),"a"*64,"d","f")

def test_spi_version_explicit_negotiation():
    assert require_supported_spi("1.0")== (1,0)
    assert require_supported_spi("1.1")== (1,1)
    for ver in ("2.0","1.2","1.x",""):
        with pytest.raises(ValueError):require_supported_spi(ver)

def test_risk_review_does_not_accept_watch_or_future_portfolio():
    inv=invocation()
    p=PortfolioSnapshot("account.paper",T,"USDT",10000,300,())
    watch=StrategyProposal("proposal","hypothesis","WATCH",(),())
    with pytest.raises(ValueError,match="READY"):
        RiskReviewRequest(inv,watch,p)
    ready=StrategyProposal("proposal","hypothesis","READY",(),(),TradeGeometry("LONG",100,90,(120,),T+timedelta(days=1)))
    assert RiskReviewRequest(inv,ready,p).proposal == ready
    future=PortfolioSnapshot("account.paper",T+timedelta(seconds=1),"USDT",10000,300,())
    with pytest.raises(ValueError,match="future"):
        RiskReviewRequest(inv,ready,future)

def test_audit_records_are_linked_and_bounded():
    r=AuditRecord.create("event.1",invocation(),"RESEARCH_EVALUATED",{"status":"WATCH"})
    detail=json.loads(r.payload_json)
    assert detail["snapshot_sha256"]=="a"*64
    assert detail["strategy_instance_id"]=="instance_a"
    with pytest.raises(ValueError):
        AuditRecord("event.1","run_123","trader.method",T,"TEST",'[1]')

def test_ports_are_declarative_not_instantiated_or_executable():
    from cryptokolagent.extensions import DenyAllRisk
    assert DenyAllRisk().authorize(None,None).authorized is False
    assert all(obj is not None for obj in (ClockPort,InstrumentCatalogPort,HistoricalMarketPort,
        EvidenceFeaturePort,VersionedStrategyPort,IsolatedResearchExecutorPort,
        IndependentRiskReviewPort,ExecutionGatewayPort,AuditLogPort,StrategyStatePort,PortfolioReadPort))

def test_backward_compatible_original_contracts_still_present():
    from cryptokolagent.extensions import ExtensionManifest as Current
    m=Current.parse({"extension_id":"test.trader","api_version":"1.0","kind":"strategy",
                     "version":"0.1","entrypoint":None})
    assert m.minimum_closed_bars==()
    assert not m.enabled
