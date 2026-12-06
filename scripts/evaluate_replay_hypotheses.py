"""Run the fixed paired research comparisons on local BTCUSDT data."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

from cryptokolagent.backtesting.policy_replay import TEST_FROM, TRADE_FROM, run_policy_replay, trade_metrics
from cryptokolagent.execution.paper_replay import COST_SCENARIOS
from cryptokolagent.market_data.fear_greed import FILENAME, FearGreedSeries, load_fear_greed
from cryptokolagent.market_data.replay_source import DURATIONS, CandleSeries, dataset_identity, load_replay_series
from historical_replay_registry import HISTORICAL_STRATEGIES

LAST_MILLISECOND = timedelta(milliseconds=1)


def _summarize(report: dict) -> dict:
    metrics = report["metrics"]
    by_setup = defaultdict(list)
    for trade in report["trades"]:
        by_setup[trade["setup_reason"]].append(trade)
    return {
        "strategy": report["strategy_id"],
        "version": report["strategy_version"],
        "scenario": report["scenario"],
        "trades": metrics["completed_trades"],
        "distinct_events": len({trade["event_id"] for trade in report["trades"] if trade["event_id"]}),
        "profit_factor": metrics["profit_factor"],
        "net_r": metrics["total_net_r"],
        "marked_total_return_pct": 100 * (metrics["ending_marked_equity"] / report["initial_equity"] - 1),
        "drawdown_pct": metrics["max_4h_close_drawdown_pct"],
        "diagnostics": report["diagnostics"],
        "by_setup": {reason: trade_metrics(trades) for reason, trades in sorted(by_setup.items())},
    }


def _sentiment_groups(report: dict, source: FearGreedSeries) -> dict:
    groups = defaultdict(list)
    for trade in report["trades"]:
        sweep_at = datetime.fromisoformat(trade["origin_at"]) + DURATIONS["4h"] - LAST_MILLISECOND
        reading = source.at(sweep_at)
        if reading is None:
            group = "unavailable"
        else:
            side = 1 if trade["side"] == "LONG" else -1
            group = "aligned" if reading.supports_pullback(side) else "other_published_band"
        groups[group].append(trade)
    return {group: trade_metrics(trades) for group, trades in sorted(groups.items())}


def _continuation_overlap(control: dict, retest: dict) -> dict:
    market_fills = {trade["event_id"]: trade for trade in control["trades"]
                    if trade["setup_reason"] == "CONFIRMED_DAILY_BREAKOUT"}
    limit_fills = {trade["event_id"]: trade for trade in retest["trades"]
                   if trade["setup_reason"] == "ACCEPTED_DAILY_BREAKOUT_RETEST"}
    common = market_fills.keys() & limit_fills.keys()
    market_only = [trade for event, trade in market_fills.items() if event not in common]
    return {
        "market_fill_count": len(market_fills),
        "retest_fill_count": len(limit_fills),
        "matched_events": len(common),
        "market_only_outcomes": trade_metrics(market_only),
    }


def _compare(
    pair: tuple[str, str], h4: CandleSeries, daily: CandleSeries, dataset: dict,
    start: datetime, through: datetime, fear_greed: FearGreedSeries | None = None,
) -> dict:
    truncated_h4 = replace(h4, candles=tuple(bar for bar in h4.candles if bar.close_time_utc <= through))
    truncated_daily = replace(daily, candles=tuple(bar for bar in daily.candles if bar.close_time_utc <= through))
    output = []
    coverage = None
    for scenario in COST_SCENARIOS:
        control = None
        for strategy_id in pair:
            strategy = HISTORICAL_STRATEGIES[strategy_id]
            report = run_policy_replay(
                strategy, truncated_h4, truncated_daily, dataset, scenario,
                fear_greed=fear_greed if strategy.needs_fear_greed else None, trade_from=start,
            )
            row = _summarize(report)
            if strategy_id == pair[0]:
                control = report
            if strategy_id == "quant_event_retest" and control is not None:
                row["continuation_event_overlap"] = _continuation_overlap(control, report)
            if fear_greed is not None and strategy_id == pair[0]:
                row["baseline_groups_at_sweep"] = _sentiment_groups(report, fear_greed)
            if strategy.needs_fear_greed:
                coverage = {
                    "trading_bars": report["metrics"]["trading_bars"],
                    "covered_trading_bars": report["sentiment_data"]["covered_trading_bars"],
                }
            output.append(row)
    return {
        "from": start.isoformat(), "through": truncated_h4.candles[-1].close_time_utc.isoformat(),
        "results": output,
        **({"sentiment_coverage": coverage} if coverage is not None else {}),
    }


def evaluate(data_dir: Path) -> dict:
    h4 = load_replay_series(data_dir, "4h")
    daily = load_replay_series(data_dir, "1d")
    dataset = dataset_identity(data_dir, h4, daily)
    end = h4.candles[-1].close_time_utc
    pairs = (
        ("quant_event_driven", "quant_event_retest"),
        ("adaptive_grid", "adaptive_grid_reclaim"),
    )
    comparisons = {}
    for pair in pairs:
        windows = (
            ("2021_2023", TRADE_FROM, min(end, TEST_FROM - LAST_MILLISECOND)),
            ("2024_onward", TEST_FROM, end),
        )
        comparisons[pair[1]] = {
            label: _compare(pair, h4, daily, dataset, start, through)
            for label, start, through in windows if start <= through
        }
    if (data_dir / FILENAME).is_file():
        source = load_fear_greed(data_dir)
        pair = ("smart_money_context", "smart_money_sentiment")
        available_from = source.available_times[0]
        available_through = source.available_times[-1] + timedelta(days=1) - LAST_MILLISECOND
        matches = {}
        for label, left, right in (
            ("covered_2021_2023", TRADE_FROM, TEST_FROM - LAST_MILLISECOND),
            ("covered_2024_onward", TEST_FROM, end),
        ):
            start = max(left, available_from)
            through = min(right, end, available_through)
            if start <= through:
                matches[label] = _compare(pair, h4, daily, dataset, start, through, source)
        comparisons[pair[1]] = {"source": source.provenance(), "windows": matches}
    else:
        comparisons["smart_money_sentiment"] = {"status": "SENTIMENT_DATA_REQUIRED"}
    return {
        "schema": "cka.research.hypotheses.v1",
        "dataset": dataset,
        "data": [h4.provenance(), daily.provenance()],
        "comparisons": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/rawdata"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.data_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
