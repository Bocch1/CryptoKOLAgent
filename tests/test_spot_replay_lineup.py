from datetime import datetime, timedelta, timezone

import pytest

from cryptokolagent.analysis.market_structure.replay_swings import DailyStructure, Pivot
from cryptokolagent.agent.replay_evidence import build_replay_evidence
from cryptokolagent.application.research_service import replay_runtime_key, strategy_catalog, supports_replay
from cryptokolagent.backtesting.policy_replay import run_policy_replay
from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision, Setup
from cryptokolagent.domain.sentiment import FearGreedReading
from cryptokolagent.execution.paper_replay import SPOT_COST_SCENARIOS, PaperAccount
from cryptokolagent.market_data.replay_source import CandleSeries
from cryptokolagent.market_data.spot_replay_source import (
    SPOT_FILENAME, SPOT_INTRAHOUR_FILENAME, SPOT_INTRAHOUR_TIMEFRAME, load_spot_intrahour_audit, load_spot_replay,
)
from cryptokolagent.risk.replay_sizing import RiskLimits
from cryptokolagent.strategies.replay_registry import ReplayStrategy
from cryptokolagent.strategies.swing.dow_wave_spot import DowWaveSpot
from cryptokolagent.strategies.swing.spot_structure_breakout import SpotStructureBreakout

START = datetime(2024, 1, 1, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
TICK = timedelta(milliseconds=1)


def _bar(hour, high, low, close, hours=1):
    start = START + hour * HOUR
    return Candle(start, start + hours * HOUR - TICK, close, high, low, close, 1)


def _old_pivot(price, days):
    origin = START - timedelta(days=days)
    return Pivot(price, origin, origin + timedelta(days=2))


def test_catalog_has_three_perpetual_strategies_and_one_spot_strategy():
    primary = strategy_catalog()
    assert [(row["id"], row["market_type"]) for row in primary] == [
        ("structural_reversal", "PERPETUAL"), ("quant_event_aligned", "PERPETUAL"),
        ("smart_money_sentiment", "PERPETUAL"), ("spot_dow_wave_fear", "SPOT"),
    ]
    assert all(row["status"] == "FROZEN_PAPER" for row in primary)
    assert not supports_replay("adaptive_grid", "base")
    assert not supports_replay("quant_kol_v1_frozen", "base")
    assert replay_runtime_key("spot_dow_wave_fear") == "local-v2@btc-spot-accumulation-v1"
    assert supports_replay("spot_dow_wave_fear", "base")
    assert not supports_replay("spot_dow_wave_fear", "stress")


def test_spot_aggregates_only_complete_signal_bars(tmp_path):
    rows = ["Open time,Close time,Open,High,Low,Close,Volume"]
    for hour in range(48):
        if hour == 1:
            continue
        start = START + hour * HOUR
        close = start + (HOUR - TICK if hour != 5 else timedelta(minutes=30))
        rows.append(f"{start.isoformat()},{close.isoformat()},100,110,90,101,1")
    (tmp_path / SPOT_FILENAME).write_text("\n".join(rows), encoding="utf-8")
    result = load_spot_replay(tmp_path)
    assert (result.missing_hours, result.shortened_hours) == (1, 1)
    assert len(result.hourly.candles) == 47
    assert result.h4.candles[0].open_time_utc == START + 8 * HOUR
    assert [bar.open_time_utc for bar in result.daily.candles] == [START + timedelta(days=1)]


def test_spot_intrahour_audit_refines_only_reconciled_hours(tmp_path):
    quarter = timedelta(minutes=15)
    rows = ["Open time,Close time,Open,High,Low,Close,Volume"]
    for index in range(11):
        opened = START + index * quarter
        closed = opened + quarter - TICK
        high = 103 if index == 4 else 102
        rows.append(f"{opened.isoformat()},{closed.isoformat()},100,{high},99,100,1")
    (tmp_path / SPOT_INTRAHOUR_FILENAME).write_text("\n".join(rows), encoding="utf-8")
    hourly = CandleSeries("1h", "input", tuple(_bar(hour, 102, 99, 100) for hour in range(3)))
    refined, audit = load_spot_intrahour_audit(tmp_path, hourly)
    assert refined.timeframe == SPOT_INTRAHOUR_TIMEFRAME
    assert [bar.open_time_utc for bar in refined.candles[:4]] == [START + index * quarter for index in range(4)]
    assert refined.candles[4:] == hourly.candles[1:]
    assert (audit["verified_refined_hours"], audit["hourly_fallback_hours"]) == (1, 2)


@pytest.mark.parametrize("bearish", [False, True])
def test_spot_structure_breakout_respects_daily_bearish_bias(bearish):
    policy = SpotStructureBreakout()
    daily = DailyStructure(
        candles=tuple(_bar(-24 * i, 110, 90, 100, hours=24) for i in range(20, 0, -1)),
        highs=(_old_pivot(112, 8), _old_pivot(108, 4)) if bearish else (),
        lows=(_old_pivot(96, 7), _old_pivot(94, 3)) if bearish else (),
    )
    policy.close(_bar(0, 108, 98, 100, hours=4), daily)
    policy.close(_bar(4, 114, 103, 112, hours=4), daily)
    confirmed = policy.close(_bar(8, 118, 108, 115, hours=4), daily)
    assert len(confirmed.setups) == (0 if bearish else 1)
    if not bearish:
        assert confirmed.setups[0].side == 1


def test_spot_abc_uses_known_fear_and_close_confirmation():
    policy = DowWaveSpot()
    highs = (101, 106, 110, 105, 100, 94, 96, 98, 102, 99, 95, 90, 93, 98, 105)
    lows = (95, 97, 100, 96, 93, 88, 91, 94, 97, 92, 86, 82, 85, 91, 95)
    daily_highs = (_old_pivot(100, 28), _old_pivot(120, 13))
    daily_lows = (_old_pivot(65, 23), _old_pivot(80, 8))
    available = START + 20 * HOUR
    fear = FearGreedReading(25, "Extreme Fear", available - timedelta(days=1), available)
    signals = []
    for index, (high, low) in enumerate(zip(highs, lows)):
        candle = _bar(index * 4, high, low, 103 if index == 14 else (high + low) / 2, hours=4)
        daily = DailyStructure(highs=daily_highs, lows=daily_lows, sentiment=fear if index >= 5 else None)
        signals.append(policy.close(candle, daily))
    assert not any(signal.setups for signal in signals[:-1])
    setup, = signals[-1].setups
    assert (setup.side, setup.stop, setup.target, setup.source_level, setup.cash_fraction) == (1, 82, None, 102, 0.1)
    assert setup.sentiment == fear and setup.known_at == START + 60 * HOUR - TICK


def test_spot_cash_account_rejects_shorts_and_reserves_purchase_fees():
    profile = RiskLimits(cash_only=True)
    account = PaperAccount(SPOT_COST_SCENARIOS["base"], profile)
    close = START - TICK
    short = Setup("short", -1, 105, None, close, close, "TEST_SHORT")
    long = Setup("long", 1, 99, None, close, close, "TEST_LONG")
    account.execute(Decision((short, long)), _bar(0, 100.2, 99.9, 100))
    assert set(account.positions) == {"long"}
    position = account.positions["long"]
    assert position.notional + position.entry_fee == pytest.approx(10_000)
    assert position.risk_budget <= 300
    assert account.diagnostics["SPOT_SHORT_REJECTED"] == 1


def test_spot_uses_next_available_hour_and_hourly_protection():
    class Signal:
        def close(self, candle, daily):
            return Decision((Setup(
                "long", 1, 95, 120, candle.close_time_utc, candle.open_time_utc, "TEST",
            ),))

    signal = _bar(0, 102, 99, 100, hours=4)
    hourly = tuple(_bar(hour, 102, 99 if hour < 5 else 94, 100) for hour in range(6))
    strategy = ReplayStrategy("test", "Test", "v1", Signal, RiskLimits(cash_only=True), market_type="SPOT")
    report = run_policy_replay(
        strategy, CandleSeries("4h", "x", (signal,)), CandleSeries("1d", "x", (_bar(-24, 102, 99, 100, hours=24),)),
        {"kind": "TEST"}, "base", execution=CandleSeries("1h", "x", hourly), trade_from=START,
    )
    trade, = report["trades"]
    assert trade["entered_at"] == (START + 4 * HOUR).isoformat()
    assert trade["exited_at"] == (START + 6 * HOUR - TICK).isoformat()
    assert trade["exit_reason"] == "STRUCTURAL_STOP"
    assert trade["modeled_funding"] == 0
    assert report["metrics"]["execution_bars"] == 6


def test_accumulation_fills_each_wave_once_and_keeps_btc_through_invalidation():
    class Signal:
        def close(self, candle, daily):
            hour = (candle.open_time_utc - START) // HOUR
            if hour == 8:
                return Decision(exit_positions=True)
            return Decision((Setup(
                "spot", 1, 95, None, candle.close_time_utc, candle.open_time_utc, "TEST",
                event_id="first" if hour < 8 else "second", single_use=True, cash_fraction=0.1,
            ),))

    signals = tuple(_bar(hour, 101, 99, 100, hours=4) for hour in (0, 4, 8, 12))
    hourly = tuple(_bar(hour, 102, 90, 100) for hour in range(17))
    strategy = ReplayStrategy(
        "test", "Test", "v1", Signal, RiskLimits(cash_only=True), market_type="SPOT", accumulate_spot=True,
    )
    report = run_policy_replay(
        strategy, CandleSeries("4h", "x", signals), CandleSeries("1d", "x", (_bar(-24, 102, 99, 100, hours=24),)),
        {"kind": "TEST"}, "base", execution=CandleSeries("1h", "x", hourly), trade_from=START,
    )
    assert [(buy["entered_at"], buy["cash_spent"]) for buy in report["purchases"]] == [
        ((START + 4 * HOUR).isoformat(), 1000), ((START + 16 * HOUR).isoformat(), 900),
    ]
    assert report["metrics"]["btc_held"] == pytest.approx(19)
    assert report["metrics"]["cash_remaining"] == 8100
    assert report["metrics"]["ending_marked_equity"] == 10000
    assert "profit_factor" not in report["metrics"] and "costs" not in report
    evidence = build_replay_evidence("test", report)
    assert any(fact["id"] == "valuation-window" for fact in evidence["facts"])
