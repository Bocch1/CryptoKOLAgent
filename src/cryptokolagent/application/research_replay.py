"""Prepare local replay inputs and invoke the registered policy."""
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from cryptokolagent.backtesting.policy_replay import run_policy_replay
from cryptokolagent.execution.paper_replay import COST_SCENARIOS
from cryptokolagent.market_data.fear_greed import FILENAME as FEAR_GREED_FILE, FearGreedSeries, load_fear_greed
from cryptokolagent.market_data.replay_source import CandleSeries, dataset_identity, load_replay_series
from cryptokolagent.market_data.spot_replay_source import load_spot_replay
from cryptokolagent.strategies.replay_registry import STRATEGIES, ReplayStrategy


FULL_HISTORY_FROM = datetime(2020, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class PolicyInputs:
    signals: CandleSeries
    daily: CandleSeries
    dataset: dict
    execution: CandleSeries | None
    sentiment: FearGreedSeries | None


def load_policy_inputs(strategy: ReplayStrategy, data_dir: Path) -> PolicyInputs:
    if strategy.market_type == "SPOT":
        spot = load_spot_replay(data_dir)
        h4, d1, execution = spot.h4, spot.daily, spot.hourly
        dataset = spot.provenance()
    else:
        h4 = load_replay_series(data_dir, "4h")
        d1 = load_replay_series(data_dir, "1d")
        execution = None
        dataset = dataset_identity(data_dir, h4, d1)
        if d1.candles[0].open_time_utc != h4.candles[0].open_time_utc:
            raise ValueError("Daily candles and 4H candles must have the same warmup start")
    fear_greed = None
    if strategy.needs_fear_greed:
        if not (data_dir / FEAR_GREED_FILE).is_file():
            raise ValueError(f"Strategy requires Alternative.me history in {FEAR_GREED_FILE}")
        fear_greed = load_fear_greed(data_dir)
    return PolicyInputs(h4, d1, dataset, execution, fear_greed)


def run_replay(strategy_id: str, data_dir: Path, scenario: str = "base") -> dict:
    strategy = STRATEGIES.get(strategy_id)
    if strategy is None or scenario not in COST_SCENARIOS or (strategy.accumulate_spot and scenario != "base"):
        raise ValueError("Unsupported strategy and cost scenario")
    return replay_policy_inputs(strategy, load_policy_inputs(strategy, data_dir), scenario)


def replay_policy_inputs(strategy: ReplayStrategy, inputs: PolicyInputs, scenario: str) -> dict:
    h4, d1, execution = inputs.signals, inputs.daily, inputs.execution
    if execution is None and h4.candles[-1].close_time_utc.date() > d1.candles[-1].close_time_utc.date():
        raise ValueError("Daily candles do not cover the replay window")
    trade_from = max(FULL_HISTORY_FROM, (execution or h4).candles[0].open_time_utc)
    if inputs.sentiment is not None:
        trade_from = max(trade_from, inputs.sentiment.available_times[0])
    report = run_policy_replay(
        strategy, h4, d1, inputs.dataset, scenario, fear_greed=inputs.sentiment, trade_from=trade_from,
        execution=execution,
    )
    report["status"] = "FROZEN_PAPER"
    return report
