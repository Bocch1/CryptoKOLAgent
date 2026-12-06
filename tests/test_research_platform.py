from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cryptokolagent.analysis.market_structure.replay_swings import ConfirmedSwings, DailyStructure, Pivot
from cryptokolagent.application.research_replay import run_replay
from cryptokolagent.backtesting.policy_replay import PERPETUAL_HOURLY_AUDIT_VERSION, run_policy_replay
from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision, Setup, StopUpdate
from cryptokolagent.domain.sentiment import FearGreedReading
from cryptokolagent.execution.paper_replay import Costs, PaperAccount
from cryptokolagent.infrastructure.research_jobs import LEASE_SECONDS, ResearchJobs
from cryptokolagent.interfaces.cli.research import work_one
from cryptokolagent.market_data.demo_source import write_demo_data
from cryptokolagent.market_data.fear_greed import FILENAME, load_fear_greed
from cryptokolagent.market_data.replay_source import CandleSeries, load_replay_series
from cryptokolagent.risk.replay_sizing import RiskLimits
from cryptokolagent.strategies.replay_registry import ReplayStrategy
from cryptokolagent.strategies.swing.adaptive_regime_grid import AdaptiveRegimeGrid, GridRange
from cryptokolagent.strategies.swing.multi_scale_smart_money import MultiScaleSmartMoney
from cryptokolagent.strategies.swing.quant_event_driven import QuantEventDriven
from cryptokolagent.strategies.swing.smart_money_daily_liquidity import SmartMoneyDailyLiquidity
from web.research_routes import install_research_routes


def test_source_rejects_noncontiguous_candles(tmp_path):
    fixture = tmp_path / "BTC_USDT_PERPETUAL_4h.csv"
    header = "open_time,close_time,open,high,low,close,volume\n"
    first = "2021-01-01 00:00:00,2021-01-01 03:59:59.999,100,104,99,103,123\n"
    next_row = "2021-01-01 08:00:00,2021-01-01 11:59:59.999,103,104,99,100,123\n"
    fixture.write_text(header + first, encoding="utf-8")
    source = load_replay_series(tmp_path, "4h")
    assert len(source.candles) == 1
    assert len(source.sha256) == 64
    fixture.write_text(header + first + next_row, encoding="utf-8")
    with pytest.raises(ValueError, match="missing, duplicated or out-of-order"):
        load_replay_series(tmp_path, "4h")


def test_demo_data_is_reproducible_and_labeled(tmp_path):
    directory = tmp_path / "demo"
    write_demo_data(directory)
    first = run_replay("quant_event_aligned", directory)
    assert first["dataset"]["kind"] == "SYNTHETIC_DEMO"
    assert first["trade_from"] == "2020-01-01T00:00:00+00:00"
    assert first["metrics"]["completed_trades"] > 0
    assert first == run_replay("quant_event_aligned", directory)
    with pytest.raises(FileExistsError):
        write_demo_data(directory)

    with (directory / "BTC_USDT_PERPETUAL_4h.csv").open("a", encoding="utf-8") as modified:
        modified.write("\n")
    with pytest.raises(ValueError, match="Demo data digest mismatch"):
        run_replay("quant_event_aligned", directory)


def _bar(hour, high, low, opened=100, closed=100):
    start = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(hours=hour)
    return Candle(start, start + timedelta(hours=4, milliseconds=-1), opened, high, low, closed, 1)


def test_pivot_is_visible_only_after_right_bars_close():
    swing = ConfirmedSwings()
    candles = [_bar(hour, high, 95) for hour, high in zip(range(0, 20, 4), [101, 102, 110, 103, 104])]
    for candle in candles[:4]:
        swing.close(candle)
    assert not swing.highs
    swing.close(candles[4])
    assert swing.highs[-1].origin_at == candles[2].open_time_utc
    assert swing.highs[-1].known_at == candles[4].close_time_utc


def test_causal_fills_and_conservative_stop_order():
    signal = _bar(0, 104, 95)
    setup = Setup("position", 1, 95, 108, signal.close_time_utc, signal.open_time_utc, "test")
    account = PaperAccount(Costs())
    account.execute(Decision((setup,)), signal)
    assert not account.positions and not account.completed
    account.execute(Decision((setup,)), _bar(4, 112, 94))
    trade, = account.completed
    assert trade["exit_reason"] == "STRUCTURAL_STOP"
    assert trade["risk_budget"] <= 300
    assert trade["pnl"] == pytest.approx(-trade["risk_budget"])


def test_opening_gap_target_precedes_later_intrabar_stop():
    signal = _bar(0, 104, 95)
    setup = Setup("position", 1, 95, 108, signal.close_time_utc, signal.open_time_utc, "test")
    account = PaperAccount(Costs())
    account.execute(Decision((setup,)), _bar(4, 103, 98))
    account.execute(Decision(), _bar(8, 112, 94, opened=110))
    trade, = account.completed
    assert trade["exit_reason"] == "STRUCTURAL_TARGET"
    assert trade["exit"] == 108


def test_quant_breakout_requires_acceptance_and_can_reverse_after_failure():
    policy = QuantEventDriven()
    prior_days = tuple(_bar(-24 * index, 110, 90) for index in range(20, 0, -1))
    daily = DailyStructure(candles=prior_days)
    assert not policy.close(_bar(0, 105, 94), daily).setups
    first = policy.close(_bar(4, 114, 103, 105, 112), daily)
    assert first.events == ("BREAKOUT_CANDIDATE",) and not first.setups
    second = policy.close(_bar(8, 118, 109, 112, 115), daily)
    assert second.events == ("BREAKOUT_ACCEPTED",)
    long, = second.setups
    assert long.stop == 103 and long.target is None and long.side == 1
    failed = policy.close(_bar(12, 117, 105, 115, 108), daily)
    short, = failed.setups
    assert failed.exit_event_id == long.event_id
    assert (short.side, short.stop, short.target) == (-1, 118, 90)
    assert short.known_at > long.known_at


def test_quant_retest_posts_only_after_breakout_confirmation():
    policy = QuantEventDriven(passive_retest=True)
    daily = DailyStructure(candles=tuple(_bar(-24 * i, 110, 90) for i in range(20, 0, -1)))
    policy.close(_bar(0, 105, 94), daily)
    assert not policy.close(_bar(4, 114, 103, 105, 112), daily).setups
    confirmed = _bar(8, 118, 109, 112, 115)
    decision = policy.close(confirmed, daily)
    limit, = decision.setups
    assert (limit.limit, limit.stop, limit.known_at) == (110, 103, confirmed.close_time_utc)
    account = PaperAccount(Costs())
    account.execute(decision, _bar(12, 119, 111, 115, 116))
    assert not account.positions
    retest = _bar(16, 117, 109, 116, 114)
    account.execute(policy.close(_bar(12, 119, 111, 115, 116), daily), retest)
    assert account.positions["breakout"].entry == 110


def test_quant_wick_confirmation_freezes_trigger_but_preserves_extremes():
    policy = QuantEventDriven(confirm_trigger_wick=True)
    daily = DailyStructure(candles=tuple(_bar(-24 * i, 110, 90) for i in range(20, 0, -1)))
    policy.close(_bar(0, 105, 94), daily)
    policy.close(_bar(4, 114, 103, 105, 112), daily)
    waiting = policy.close(_bar(8, 120, 102, 112, 113), daily)
    assert not waiting.setups
    confirmation = _bar(12, 119, 105, 113, 116)
    entry, = policy.close(confirmation, daily).setups
    assert (entry.stop, entry.known_at) == (102, confirmation.close_time_utc)
    reversal, = policy.close(_bar(16, 117, 108, 116, 109), daily).setups
    assert reversal.stop == 120


def _pivot(price, hour):
    source = _bar(hour, 105, 95)
    return Pivot(price, source.open_time_utc, source.close_time_utc)


@pytest.mark.parametrize("daily_direction", [0, -1])
def test_quant_aligned_failure_exits_before_considering_an_opposite_entry(daily_direction):
    policy = QuantEventDriven(align_failed_reversal=True)
    daily = DailyStructure(
        candles=tuple(_bar(-24 * index, 110, 90) for index in range(20, 0, -1)),
        highs=(_pivot(110, -90), _pivot(104, -42)) if daily_direction else (),
        lows=(_pivot(95, -66), _pivot(90, -18)) if daily_direction else (),
    )
    policy.close(_bar(0, 105, 94), daily)
    policy.close(_bar(4, 114, 103, 105, 112), daily)
    long, = policy.close(_bar(8, 118, 109, 112, 115), daily).setups
    failed = policy.close(_bar(12, 117, 105, 115, 108), daily)
    assert failed.exit_event_id == long.event_id
    assert failed.exit_reason == "BREAKOUT_INVALIDATED"
    if daily_direction:
        short, = failed.setups
        assert (short.side, short.stop, short.target) == (-1, 118, 90)
    else:
        assert not failed.setups
        assert "FAILURE_REVERSAL_DAILY_MISMATCH" in failed.events


def test_smart_money_waits_for_shift_then_arms_one_retest():
    policy = MultiScaleSmartMoney()
    daily = DailyStructure(
        highs=(_pivot(110, -90), _pivot(125, -42)),
        lows=(_pivot(85, -66), _pivot(93, -18)),
    )
    policy.swings.highs.append(_pivot(123, -12))
    policy.swings.lows.append(_pivot(95, -8))
    sweep = policy.close(_bar(0, 106, 94, 98, 103), daily)
    assert sweep.events == ("LIQUIDITY_SWEPT_AND_RECLAIMED",) and not sweep.setups
    shift = _bar(4, 109, 99, 103, 108)
    decision = policy.close(shift, daily)
    limit, = decision.setups
    assert (limit.limit, limit.stop, limit.target) == (106, 94, 123)
    account = PaperAccount(Costs())
    account.execute(decision, shift)
    assert not account.positions
    account.execute(decision, _bar(8, 110, 93, 108, 100))
    trade, = account.completed
    assert trade["event_id"] == limit.event_id and trade["exit_reason"] == "STRUCTURAL_STOP"
    account.execute(decision, _bar(12, 111, 104, 108, 110))
    assert not account.positions


@pytest.mark.parametrize("already_touched", [False, True])
def test_smart_money_extends_only_to_an_unreached_confirmed_target(already_touched):
    policy = MultiScaleSmartMoney(extend_unreached_target=True)
    daily = DailyStructure(
        highs=(_pivot(110, -90), _pivot(125, -42)),
        lows=(_pivot(85, -66), _pivot(93, -18)),
    )
    older, recent = _pivot(130, -20), _pivot(123, -12)
    policy.swings.highs.extend((older, recent))
    policy.swings.lows.append(_pivot(95, -8))
    policy.unreached_targets.add(older)
    if already_touched:
        policy.close(_bar(-4, 130, 98), DailyStructure())
    policy.close(_bar(0, 106, 94, 98, 103), daily)
    entry, = policy.close(_bar(4, 109, 99, 103, 108), daily).setups
    assert (entry.limit, entry.stop, entry.target) == (106, 94, 123 if already_touched else 130)


@pytest.mark.parametrize("touched_at_confirmation", [False, True])
def test_smart_daily_liquidity_requires_unreached_daily_target(touched_at_confirmation):
    policy = SmartMoneyDailyLiquidity()
    known_bar = _bar(-4, 130 if touched_at_confirmation else 120, 98)
    daily_target = Pivot(130, _bar(-36, 130, 96).open_time_utc, known_bar.close_time_utc)
    first = _bar(0, 106, 94, 98, 103)
    fear = FearGreedReading(20, "Extreme Fear", first.open_time_utc - timedelta(days=1), first.open_time_utc)
    daily = DailyStructure(
        highs=(_pivot(110, -90), daily_target), lows=(_pivot(85, -66), _pivot(93, -18)), sentiment=fear,
    )
    policy.close(known_bar, replace(daily, sentiment=None))
    policy.swings.highs.append(_pivot(123, -12))
    policy.swings.lows.append(_pivot(95, -8))
    policy.close(first, daily)
    entry, = policy.close(_bar(4, 109, 99, 103, 108), daily).setups
    assert (entry.limit, entry.stop, entry.target) == (106, 94, 123 if touched_at_confirmation else 130)


def test_perpetual_hourly_audit_keeps_limit_resting_until_later_hour():
    class SingleLimit:
        def close(self, candle, daily):
            if candle.open_time_utc != start:
                return Decision()
            return Decision((Setup(
                "position", 1, 95, None, candle.close_time_utc, start, "test", 99, "episode", single_use=True,
            ),))

    signal = _bar(0, 102, 100)
    start = signal.open_time_utc
    hours = []
    for hour, low in enumerate((100, 100, 100, 100, 100, 98, 94, 98)):
        opened = start + timedelta(hours=hour)
        closed = opened + timedelta(hours=1, milliseconds=-1)
        hours.append(Candle(opened, closed, 100, 102, low, 100, 1))
    strategy = ReplayStrategy("test", "Test", "v1", SingleLimit)
    report = run_policy_replay(
        strategy, CandleSeries("4h", "x", (signal, _bar(4, 102, 94))),
        CandleSeries("1d", "x", (_bar(-24, 102, 99),)), {"kind": "TEST"}, "base",
        execution=CandleSeries("1h", "x", tuple(hours)), trade_from=start,
    )
    trade, = report["trades"]
    assert trade["entered_at"] == hours[5].open_time_utc.isoformat()
    assert trade["exited_at"] == hours[6].close_time_utc.isoformat()
    assert report["replay_version"] == PERPETUAL_HOURLY_AUDIT_VERSION
    assert report["metrics"]["open_positions"] == 0


def test_fear_greed_next_utc_day_and_missing_day(tmp_path):
    def date(day, hour=0):
        return datetime(2024, 1, day, hour, tzinfo=timezone.utc)

    payload = {"name": "Fear and Greed Index", "metadata": {"error": None}, "data": [
        {"value": "68", "value_classification": "Greed", "timestamp": str(int(date(3, 18).timestamp()))},
        {"value": "20", "value_classification": "Extreme Fear", "timestamp": str(int(date(1).timestamp()))},
    ]}
    file = tmp_path / FILENAME
    file.write_text(json.dumps(payload), encoding="utf-8")
    source = load_fear_greed(tmp_path)
    assert source.at(date(1, 23)) is None
    assert source.at(date(2)).score == 20
    assert source.at(date(3, 23)) is None
    assert source.at(date(4)).score == 68
    payload["data"].append(payload["data"][0])
    file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate UTC date"):
        load_fear_greed(tmp_path)


def test_smart_money_sentiment_is_checked_at_sweep_and_retained_at_shift():
    daily = DailyStructure(
        highs=(_pivot(110, -90), _pivot(125, -42)),
        lows=(_pivot(85, -66), _pivot(93, -18)),
    )
    fear = FearGreedReading(21, "Extreme Fear", _bar(-24, 105, 95).open_time_utc, _bar(0, 105, 95).open_time_utc)
    greed = replace(fear, score=75, classification="Greed")
    for reading, expected in (
        (None, "SMC_SENTIMENT_UNAVAILABLE"), (greed, "SMC_SENTIMENT_CONTEXT_REJECTED"),
        (fear, "LIQUIDITY_SWEPT_AND_RECLAIMED"),
    ):
        policy = MultiScaleSmartMoney(require_sentiment=True)
        policy.swings.highs.append(_pivot(123, -12))
        policy.swings.lows.append(_pivot(95, -8))
        first = policy.close(_bar(0, 106, 94, 98, 103), replace(daily, sentiment=reading))
        assert first.events == (expected,)
        later = policy.close(_bar(4, 109, 99, 103, 108), replace(daily, sentiment=greed))
        if reading is fear:
            setup, = later.setups
            assert setup.sentiment == fear
        else:
            assert not later.setups


def test_grid_disarms_a_wick_breached_side_then_retires_on_close_break():
    policy = AdaptiveRegimeGrid()
    policy.active = GridRange(_pivot(80, -16), _pivot(120, -12), 6, 2)
    balanced = DailyStructure(
        highs=(_pivot(120, -90), _pivot(121, -42)),
        lows=(_pivot(81, -66), _pivot(80, -18)),
    )
    initial = policy.close(_bar(0, 110, 90), balanced)
    assert initial.regime_active and {setup.side for setup in initial.setups} == {-1, 1}
    breached = policy.close(_bar(4, 112, 79), balanced)
    assert breached.events == ("GRID_EDGE_STOPPED",)
    assert breached.regime_active and {setup.side for setup in breached.setups} == {-1}
    retired = policy.close(_bar(8, 126, 93, 103, 122), balanced)
    assert retired.exit_reason == "GRID_RANGE_INVALIDATED" and not retired.setups
    assert policy.active is None


def test_grid_reclaim_variant_requires_wick_and_targets_the_midpoint():
    policy = AdaptiveRegimeGrid(require_reclaim=True)
    policy.active = GridRange(_pivot(80, -16), _pivot(120, -12), 6, 2)
    assert not policy.close(_bar(0, 105, 94), DailyStructure()).setups
    reclaimed = policy.close(_bar(4, 105, 90), DailyStructure())
    setup, = reclaimed.setups
    assert (setup.side, setup.limit, setup.stop, setup.target) == (1, 92, 80, 100)


def test_paper_rejects_ambiguous_ladders_and_only_tightens_matching_stop():
    known = _bar(0, 105, 95).close_time_utc
    bid = Setup("bid", 1, 88, 100, known, known, "test", 95)
    ask = Setup("ask", -1, 112, 100, known, known, "test", 105)
    account = PaperAccount(Costs())
    account.execute(Decision((bid, ask)), _bar(4, 109, 91))
    assert not account.positions
    assert account.diagnostics["AMBIGUOUS_TWO_SIDED_ENTRY"] == 1
    entry = Setup("breakout", 1, 93, None, known, known, "test", event_id="right")
    account.execute(Decision((entry,)), _bar(8, 112, 98))
    newer = _bar(8, 112, 98).close_time_utc
    account.execute(Decision(stop_updates=(
        StopUpdate("breakout", 110, newer, newer, "wrong"),
        StopUpdate("breakout", 104, newer, newer, "right"),
    )), _bar(12, 114, 103, 108, 112))
    trade, = account.completed
    assert trade["exit_reason"] == "TRAILING_STOP" and trade["last_stop"] == 104


def test_grid_ladder_reserves_shared_risk_and_notional():
    known = _bar(0, 105, 95).close_time_utc
    setups = tuple(
        Setup(f"rung:{index}", 1, 85, 110, known, known, "test", limit)
        for index, limit in enumerate((94, 92, 91))
    )
    account = PaperAccount(Costs(), RiskLimits(max_positions=2))
    account.execute(Decision(setups), _bar(4, 106, 90))
    positions = list(account.positions.values())
    assert len(positions) == 2
    assert all(p.risk_budget <= 150.0 + 1e-8 for p in positions)
    assert sum(p.risk_budget for p in positions) <= 300.0 + 1e-8
    assert sum(p.notional for p in positions) <= 10_000.0 + 1e-8
    assert account.diagnostics["CAPACITY_REJECTED"] == 1


def test_old_queued_jobs_cannot_run_under_a_new_strategy_version(tmp_path):
    jobs = ResearchJobs(tmp_path / "queue.sqlite3")
    jobs.initialize()
    job_id = jobs.enqueue("smart_money", "base", None)
    with jobs.connection() as connection:
        connection.execute("ALTER TABLE replay_job DROP COLUMN runtime_key")
    jobs.initialize()
    assert jobs.get(job_id)["runtime_key"] == "local-v1@btc-4h-shadow-v1"
    assert work_one(jobs, tmp_path)
    assert jobs.get(job_id)["error"] == "STRATEGY_VERSION_UNAVAILABLE"


def test_api_and_worker_can_initialize_the_same_database_concurrently(tmp_path):
    with ThreadPoolExecutor(max_workers=2) as workers:
        for attempt in range(12):
            jobs = ResearchJobs(tmp_path / f"startup-{attempt}.sqlite3")
            gate = Barrier(2)

            def initialize():
                gate.wait(timeout=5)
                jobs.initialize()

            starters = [workers.submit(initialize) for _ in range(2)]
            for starter in starters:
                starter.result(timeout=10)
            with jobs.connection() as conn:
                assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert jobs.recent(1) == []


def test_only_one_worker_claims_then_stale_worker_cannot_save(tmp_path, monkeypatch):
    jobs = ResearchJobs(tmp_path / "queue.sqlite3")
    jobs.initialize()
    job_id = jobs.enqueue("smart_money", "base", "one")
    with ThreadPoolExecutor(max_workers=2) as workers:
        outcomes = list(workers.map(lambda _index: jobs.claim(), range(2)))
    original, = [outcome for outcome in outcomes if outcome is not None]
    assert original.job_id == job_id

    later = time.time() + LEASE_SECONDS + 1
    monkeypatch.setattr("cryptokolagent.infrastructure.research_jobs.time.time", lambda: later)
    retry = jobs.claim()
    assert retry.job_id == job_id
    assert not jobs.renew(original)
    assert not jobs.finish(original, result={"invalid": True})
    assert jobs.finish(retry, result={"valid": True})
    assert jobs.get(job_id)["result"] == {"valid": True}
    assert jobs.get(job_id)["attempts"] == 2


def test_research_http_contract_and_worker(tmp_path, monkeypatch):
    database = tmp_path / "queue.sqlite3"
    jobs = ResearchJobs(database)
    jobs.initialize()
    app = FastAPI()
    install_research_routes(app, jobs)
    with TestClient(app) as client:
        assert client.get("/research").status_code == 200
        assert client.get("/research/app.js").status_code == 200
        assert client.get("/api/v1/research/ready").status_code == 503
        payload = {"strategy": "smart_money_sentiment", "scenario": "base"}
        prefix = "/api/v1/research/replays"
        assert client.get(prefix).json() == {"replays": []}
        assert client.get(prefix + "?limit=51").status_code == 422
        assert client.post(prefix, json=payload, headers={"Origin": "https://external.example"}).status_code == 403
        assert client.post(prefix, json={"strategy": "quant_kol_v1_frozen"}).status_code == 422
        assert client.post(prefix, json={"strategy": "quant_event_wick_confirmed"}).status_code == 422
        catalog = client.get("/api/v1/research/strategies").json()
        assert client.get("/api/v1/research/strategies?include_archived=true").json() == catalog
        assert len(catalog["strategies"]) == 4
        response = client.post(prefix, json=payload, headers={"Idempotency-Key": "one"})
        assert response.status_code == 202
        location = response.headers["location"]
        assert client.post(prefix, json=payload, headers={"Idempotency-Key": "one"}).json() == response.json()
        assert client.post(prefix, json={**payload, "scenario": "stress"},
                           headers={"Idempotency-Key": "one"}).status_code == 409
        assert client.get(location).json()["status"] == "queued"
        jobs_list = client.get(prefix + "?limit=1").json()["replays"]
        assert [item["id"] for item in jobs_list] == [response.json()["id"]]
        assert jobs_list[0]["runtime_key"] == "local-v1@btc-4h-replay-v3"
        assert "result_json" not in jobs_list[0] and "result" not in jobs_list[0]
        assert client.get(location + "/evidence").status_code == 409

        replay_report = {
            "schema": "cka.research.replay.v1", "strategy_id": "smart_money_sentiment", "strategy_version": "local-v1",
            "status": "RESEARCH", "data": [], "costs": {}, "metrics": {"total_net_r": -3},
            "split_at": "2024", "holdout_entry_cohort": {"completed_trades": 2},
        }
        monkeypatch.setattr("cryptokolagent.interfaces.cli.research.execute_replay",
                            lambda *_args: replay_report)
        assert work_one(ResearchJobs(database), tmp_path)
        assert client.get("/api/v1/research/ready").status_code == 200
        result = client.get(location).json()
        assert result["status"] == "succeeded"
        assert result["result"] == replay_report
        facts = client.get(location + "/evidence").json()
        assert facts["job_id"] == response.json()["id"]
        assert len(facts["report_sha256"]) == 64
        assert {"id": "full-window", "value": {"total_net_r": -3}} in facts["facts"]
        retired = jobs.enqueue("quant_event_wick_confirmed", "base", None)
        assert work_one(ResearchJobs(database), tmp_path)
        assert jobs.get(retired)["error"] == "STRATEGY_VERSION_UNAVAILABLE"
        assert [job["id"] for job in client.get(prefix).json()["replays"]] == [response.json()["id"]]
