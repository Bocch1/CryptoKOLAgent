from copy import deepcopy
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from cryptokolagent.application.workspace_ai import (
    WorkspaceAI, WorkspaceAISettings, build_packet, indicators, validate_workspace_review,
)
from cryptokolagent.agent.review_validator import InvalidAIReview

NOW = datetime(2026, 12, 4, tzinfo=timezone.utc)


def candle_series(count=221):
    return [SimpleNamespace(open_time_utc=NOW + timedelta(hours=4*i),
                            close_time_utc=NOW + timedelta(hours=4*(i+1))-timedelta(milliseconds=1),
                            close=100+i) for i in range(count)]


def sample():
    bars = candle_series()
    cutoff = bars[-2].close_time_utc
    plans = [
        {"market_type":"PERPETUAL", "action":"LONG", "evaluated_at":cutoff, "data_status":"CURRENT",
         "steps":[{"action":"LONG", "entry":100, "stop":95, "targets":[110], "evidence":{"range_high":99}}]},
        {"market_type":"SPOT", "action":"BUY", "evaluated_at":cutoff, "data_status":"CACHED",
         "steps":[{"action":"BUY", "cash_fraction":.1}]},
    ]
    obs = SimpleNamespace(status="POLICY_EVENT", decision_at=cutoff, expected_closes={"4h":cutoff}, blockers=(),
                          chart={"4h":bars}, strategy_id="PRIVATE_STRATEGY_NAME")
    missing = SimpleNamespace(status="BLOCKED", decision_at=None, expected_closes={"4h":cutoff}, blockers=("MISSING",), chart=None)
    return plans, [(obs,"LIVE_CACHE","PERPETUAL",plans[0]), (obs,"SAVED_CACHE","SPOT",plans[1]),
                   (missing,None,"PERPETUAL",None)]


def review(packet, fact_id):
    return {"schema_version":"ai-review-v1", "packet_id":packet.packet_id, "assessment":"MIXED",
            "supporting_fact_ids":[fact_id], "contradicting_fact_ids":[], "missing_fact_ids":[], "narrative":"Evidence review."}


class FakeProvider:
    model_name = "test-model"
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail
    def complete_json(self, packet, **kwargs):
        self.calls += 1
        if self.fail:
            raise TimeoutError("network")
        assert "max_tokens" in kwargs
        return {"summary":review(packet,"P1.status"),"plans":[
            dict(review(packet,"P1.status"), plan_id="P1"),dict(review(packet,"P2.status"), plan_id="P2")]}


def enabled():
    return WorkspaceAISettings(CKA_AI_ANALYST_ENABLED=True, LLM_API_KEY="test-only", _env_file=None)


def test_indicators_exclude_future_and_require_history():
    bars = candle_series()
    result = indicators(bars, bars[-2].close_time_utc, "4h")
    assert result["bars"] == 220 and result["close"] == 319
    assert result["rsi14"] == 100 and "ema200" in result
    assert "ema200" not in indicators(bars[:30], bars[29].close_time_utc, "4h")
    assert "ema60" not in indicators(bars[:200]+bars[201:], bars[-1].close_time_utc, "4h")


def test_packet_has_stable_digest_and_exact_plan_cutoff():
    plans, rows = sample()
    packet, ids = build_packet("BTCUSDT",plans,rows)
    assert ids == ["P1","P2"]
    assert "PRIVATE_STRATEGY_NAME" not in packet.model_dump_json()
    assert packet.packet_id == build_packet("BTCUSDT",plans,rows)[0].packet_id
    facts = {f.fact_id:f.value for f in packet.facts}
    assert facts["P1.market.4h"]["close"] == 319
    assert facts["P1.step1.evidence"]["range_high"] == 99
    assert facts["S3.status"]["status"] == "BLOCKED"


def test_one_call_for_all_plans_and_cache_no_mutation():
    plans, rows = sample(); original = deepcopy(plans)
    provider = FakeProvider(); service = WorkspaceAI(provider=provider,settings=enabled())
    a = service.review("BTCUSDT",plans,rows); b=service.review("BTCUSDT",plans,rows)
    assert a["status"] == b["status"] == "VALID" and provider.calls == 1
    assert plans == original and len(a["review"]["plans"]) == 2
    assert service.review("ETHUSDT",plans,rows)["status"] == "VALID" and provider.calls == 2


@pytest.mark.parametrize("change", ["unknown", "conflict", "wrong_plan", "extra", "missing_plan", "packet"])
def test_invalid_review_is_rejected(change):
    plans, rows = sample(); packet, ids = build_packet("BTCUSDT",plans,rows)
    payload = FakeProvider().complete_json(packet,max_tokens=100)
    item=payload["plans"][0]
    if change == "unknown": item["supporting_fact_ids"] = ["P1.invented"]
    elif change == "conflict": item["contradicting_fact_ids"] = item["supporting_fact_ids"]
    elif change == "wrong_plan": item["supporting_fact_ids"] = ["P2.status"]
    elif change == "extra": item["entry"] = 1000
    elif change == "missing_plan": payload["plans"].pop()
    elif change == "packet": item["packet_id"] = "other"
    with pytest.raises(InvalidAIReview): validate_workspace_review(packet,ids,payload)


def test_disabled_empty_and_failed_provider_preserve_original():
    plans, rows = sample(); original = deepcopy(plans); provider = FakeProvider(fail=True)
    disabled = WorkspaceAI(provider=provider,settings=WorkspaceAISettings(CKA_AI_ANALYST_ENABLED=False,_env_file=None))
    assert disabled.review("BTCUSDT",plans,rows)["status"] == "DISABLED"
    service = WorkspaceAI(provider=provider,settings=enabled())
    assert service.review("BTCUSDT",[],[]) == {"status":"NO_PLANS"}
    assert provider.calls == 0
    assert service.review("BTCUSDT",plans,rows)["status"] == "ERROR"
    assert service.review("BTCUSDT",plans,rows)["status"] == "ERROR"
    assert provider.calls == 1 and plans == original


def test_duplicate_concurrent_request_does_not_call_provider_twice():
    from threading import Event, Thread
    started, release = Event(), Event()
    class SlowProvider(FakeProvider):
        def complete_json(self, packet, **kwargs):
            started.set()
            assert release.wait(3)
            return super().complete_json(packet, **kwargs)
    plans, rows = sample(); provider=SlowProvider()
    service=WorkspaceAI(provider=provider,settings=enabled())
    results=[]
    t=Thread(target=lambda: results.append(service.review("BTCUSDT",plans,rows)))
    t.start()
    try:
        assert started.wait(3)
        assert service.review("BTCUSDT",plans,rows)["status"] == "BUSY"
    finally:
        release.set(); t.join(3)
    assert results[0]["status"] == "VALID" and provider.calls == 1
