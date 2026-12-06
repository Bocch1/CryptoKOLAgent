"""Replay the active strategy lineup and its fixed historical controls."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

from cryptokolagent.application.research_service import FROZEN_STRATEGY, execute_replay
from cryptokolagent.backtesting.policy_replay import TEST_FROM, TRADE_FROM, run_policy_replay
from cryptokolagent.execution.paper_replay import COST_SCENARIOS
from cryptokolagent.market_data.fear_greed import FearGreedSeries, load_fear_greed
from cryptokolagent.market_data.replay_source import CandleSeries, dataset_identity, load_replay_series
from cryptokolagent.market_data.spot_replay_source import load_spot_replay
from historical_replay_registry import HISTORICAL_STRATEGIES


CONTROLS = {
    "quant_event_aligned": "quant_event_driven",
    "smart_money_sentiment": "smart_money",
    "spot_dow_wave_fear": "spot_dow_wave",
}
LEDGER_FIELDS = {"trades"}
FROZEN_LEDGER_FIELDS = {"actions", "orders", "pending_orders", "open_positions"}


def _through(series: CandleSeries, end: datetime) -> CandleSeries:
    return replace(series, candles=tuple(bar for bar in series.candles if bar.close_time_utc <= end))


def compare(
    primary: str, control: str, h4: CandleSeries, daily: CandleSeries,
    dataset: dict, sentiment: FearGreedSeries, execution: CandleSeries | None = None,
) -> dict:
    start = TRADE_FROM
    if execution is not None:
        start = max(h4.candles[0].open_time_utc, sentiment.available_times[0])
    end = (execution or h4).candles[-1].close_time_utc
    bounds = (
        ("full", start, end),
        ("before_2024", start, min(end, TEST_FROM - timedelta(milliseconds=1))),
        ("2024_onward", max(start, TEST_FROM), end),
    )
    windows = {}
    for label, left, right in bounds:
        if left >= right:
            continue
        window_h4, window_daily = _through(h4, right), _through(daily, right)
        if not window_h4.candles or not window_daily.candles:
            continue
        window_execution = _through(execution, right) if execution is not None else None
        if left > (window_execution or window_h4).candles[-1].close_time_utc:
            continue
        rows = []
        for scenario in COST_SCENARIOS:
            for key in (primary, control):
                strategy = HISTORICAL_STRATEGIES[key]
                report = run_policy_replay(
                    strategy, window_h4, window_daily, dataset, scenario, trade_from=left,
                    fear_greed=sentiment if strategy.needs_fear_greed else None, execution=window_execution,
                )
                rows.append({key: value for key, value in report.items() if key not in LEDGER_FIELDS})
        windows[label] = {"through": right.isoformat(), "results": rows}
    return {"control_id": control, "windows": windows}


def evaluate(data_dir: Path, scratch_dir: Path) -> dict:
    frozen = execute_replay(FROZEN_STRATEGY, "base", data_dir, scratch_dir)["report"]
    h4, daily = load_replay_series(data_dir, "4h"), load_replay_series(data_dir, "1d")
    dataset = dataset_identity(data_dir, h4, daily)
    spot = load_spot_replay(data_dir)
    sentiment = load_fear_greed(data_dir)
    comparisons = {}
    for primary, control in CONTROLS.items():
        if HISTORICAL_STRATEGIES[primary].market_type == "SPOT":
            comparisons[primary] = compare(
                primary, control, spot.h4, spot.daily, spot.provenance(), sentiment, spot.hourly,
            )
        else:
            comparisons[primary] = compare(primary, control, h4, daily, dataset, sentiment)
    return {
        "schema": "cka.research.four-strategy-comparison.v1",
        "frozen_strategy_a": {key: value for key, value in frozen.items() if key not in FROZEN_LEDGER_FIELDS},
        "sentiment_source": sentiment.provenance(),
        "comparisons": comparisons,
        "notes": [
            "Each historical window starts a new paper account with prior bars available for policy warmup.",
            "The windows are historical research segments, not independent forward validation.",
            "Both spot variants start on the first effective sentiment date for a matched comparison.",
            "All costs are modeled. Strategy A uses its original engine and dataset.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/rawdata"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = evaluate(args.data_dir, args.out.parent)
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
