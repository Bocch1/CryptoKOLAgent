"""Compare the perpetual revision candidates and audit their execution sensitivity."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

from cryptokolagent.backtesting.policy_replay import TEST_FROM, TRADE_FROM, run_policy_replay, trade_metrics
from cryptokolagent.execution.paper_replay import COST_SCENARIOS
from cryptokolagent.market_data.fear_greed import FearGreedSeries, load_fear_greed
from cryptokolagent.market_data.replay_source import CandleSeries, dataset_identity, load_replay_series
from historical_replay_registry import HISTORICAL_STRATEGIES


PAIRS = (
    ("quant_event_aligned", "quant_event_wick_confirmed"),
    ("smart_money_sentiment", "smart_money_unreached_target"),
)


def _through(series: CandleSeries, end: datetime) -> CandleSeries:
    return replace(series, candles=tuple(bar for bar in series.candles if bar.close_time_utc <= end))


def _check_hourly_overlap(h4: CandleSeries, hourly: CandleSeries) -> CandleSeries:
    common_end = min(h4.candles[-1].close_time_utc, hourly.candles[-1].close_time_utc)
    shared_h4 = _through(h4, common_end)
    shared_hourly = _through(hourly, shared_h4.candles[-1].close_time_utc)
    if len(shared_hourly.candles) != 4 * len(shared_h4.candles):
        raise ValueError("Hourly input must tile every shared 4H candle")
    for index, signal in enumerate(shared_h4.candles):
        hours = shared_hourly.candles[4 * index:4 * (index + 1)]
        ohlc = hours[0].open, max(bar.high for bar in hours), min(bar.low for bar in hours), hours[-1].close
        if (
            hours[0].open_time_utc != signal.open_time_utc or hours[-1].close_time_utc != signal.close_time_utc
            or ohlc != (signal.open, signal.high, signal.low, signal.close)
        ):
            raise ValueError(f"Hourly prices disagree with 4H data at {signal.open_time_utc.isoformat()}")
    return shared_hourly


def _concentration(trades: list[dict]) -> dict:
    episodes = defaultdict(list)
    for trade in trades:
        event = trade["event_id"]
        episodes[event.removesuffix(":failure")].append(trade)
    ranked = sorted(
        (key for key, group in episodes.items() if sum(trade["pnl"] for trade in group) > 0),
        key=lambda key: sum(trade["pnl"] for trade in episodes[key]),
        reverse=True,
    )
    results = {"completed_structure_episodes": len(episodes)}
    for count in (1, 3):
        excluded = set(ranked[:count])
        remaining = [trade for key, group in episodes.items() if key not in excluded for trade in group]
        results[f"excluding_top_{count}_profitable_episodes"] = trade_metrics(remaining)
    return results


def replay_window(
    h4: CandleSeries, daily: CandleSeries, dataset: dict, sentiment: FearGreedSeries,
    start: datetime, end: datetime, hours: CandleSeries | None = None,
    *, strategies: tuple[str, ...] = tuple(key for pair in PAIRS for key in pair),
) -> dict:
    window_h4, window_daily = _through(h4, end), _through(daily, end)
    execution = _through(hours, end) if hours is not None else None
    rows = []
    for key in strategies:
        strategy = HISTORICAL_STRATEGIES[key]
        for scenario in COST_SCENARIOS:
            report = run_policy_replay(
                strategy, window_h4, window_daily, dataset, scenario, trade_from=start, execution=execution,
                fear_greed=sentiment if strategy.needs_fear_greed else None,
            )
            trades = report.pop("trades")
            rows.append({**report, "profit_concentration": _concentration(trades)})
    return {"from": start.isoformat(), "through": end.isoformat(), "results": rows}


def evaluate(data_dir: Path) -> dict:
    h4, daily, hourly = (load_replay_series(data_dir, tf) for tf in ("4h", "1d", "1h"))
    hourly = _check_hourly_overlap(h4, hourly)
    dataset = dataset_identity(data_dir, h4, daily)
    sentiment = load_fear_greed(data_dir)
    end = h4.candles[-1].close_time_utc
    overlap_end = hourly.candles[-1].close_time_utc
    windows = {
        "full_4h": (TRADE_FROM, end, None),
        "2021_2023_4h": (TRADE_FROM, TEST_FROM - timedelta(milliseconds=1), None),
        "2024_onward_4h": (TEST_FROM, end, None),
        "overlap_4h": (TRADE_FROM, overlap_end, None),
        "overlap_1h": (TRADE_FROM, overlap_end, hourly),
        "overlap_2024_onward_4h": (TEST_FROM, overlap_end, None),
        "overlap_2024_onward_1h": (TEST_FROM, overlap_end, hourly),
    }
    return {
        "schema": "cka.research.perpetual-revision-audit.v1",
        "decision_timeframe": "4h",
        "comparisons": tuple({"control": control, "candidate": candidate} for control, candidate in PAIRS),
        "windows": {
            name: replay_window(h4, daily, dataset, sentiment, start, end, hours)
            for name, (start, end, hours) in windows.items() if start < end
        },
        "notes": [
            "All windows use previously available historical data and independently initialized accounts.",
            "The hourly audit verifies shared price bars before varying execution resolution.",
            "Profit concentration removes completed episodes from the ledger with no resimulation.",
            "Funding, slippage and venue fills are modeled.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/rawdata"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
