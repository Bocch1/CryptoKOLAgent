"""Measure closed-trade and spot accumulation results across the available history."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

from cryptokolagent.application.research_replay import (
    FULL_HISTORY_FROM, load_policy_inputs, replay_policy_inputs,
)
from cryptokolagent.application.research_service import FROZEN_STRATEGY, execute_replay, supports_replay
from cryptokolagent.execution.paper_replay import COST_SCENARIOS
from cryptokolagent.market_data.replay_source import dataset_identity, load_replay_series
from cryptokolagent.market_data.spot_replay_source import (
    SPOT_INTRAHOUR_FILENAME, load_spot_intrahour_audit,
)
from cryptokolagent.strategies.replay_registry import STRATEGIES
from cryptokolagent.market_data.frozen_strategy_inputs import FROZEN_SUBDIR


def _frozen_metrics(report: dict) -> dict:
    trades = [order for order in report["orders"] if order["status"] == "CLOSED"]
    pnl = [order["booked_pnl_usd"] for order in trades]
    gross_loss = -fsum(value for value in pnl if value < 0)
    return {
        "profit_factor": fsum(value for value in pnl if value > 0) / gross_loss if gross_loss else None,
        "completed_trades": len(trades),
        "total_net_r": fsum(order["net_r"] for order in trades),
        "max_execution_close_drawdown_pct": report["max_hourly_mark_drawdown_pct"],
    }


def evaluate(data_dir: Path, scratch_dir: Path, updated_cache_dir: Path | None = None) -> dict:
    timeframes = ("4h", "1d")
    original = tuple(load_replay_series(data_dir, timeframe) for timeframe in timeframes)
    source = updated_cache_dir if updated_cache_dir is not None else data_dir
    updated = original
    if updated_cache_dir is not None:
        updated = tuple(load_replay_series(source, timeframe) for timeframe in timeframes)
        for seed, fresh in zip(original, updated, strict=True):
            if fresh.candles[:len(seed.candles)] != seed.candles:
                raise ValueError(f"Updated {seed.timeframe} candles do not extend the historical input")
    latest_close = updated[0].candles[-1].close_time_utc
    dataset = dataset_identity(source, *updated)

    with TemporaryDirectory(dir=scratch_dir) as temporary:
        frozen = execute_replay(FROZEN_STRATEGY, "base", data_dir, Path(temporary))["report"]
    frozen_inputs = tuple(
        load_replay_series(data_dir / FROZEN_SUBDIR, timeframe) for timeframe in ("1d", "1h")
    )
    results = {
        FROZEN_STRATEGY: {
            "version": frozen["version"], "market_type": "PERPETUAL", "execution_timeframe": "1h",
            "trade_from_utc": frozen["config"]["start"],
            "through_utc": frozen["data_end"],
            "data": [tape.provenance() for tape in frozen_inputs],
            "scenarios": {"base": _frozen_metrics(frozen)},
        },
    }

    reconciliation = None
    for strategy in STRATEGIES.values():
        inputs = load_policy_inputs(strategy, data_dir)
        if strategy.market_type == "PERPETUAL":
            inputs = replace(inputs, signals=updated[0], daily=updated[1], dataset=dataset)
        elif (data_dir / SPOT_INTRAHOUR_FILENAME).is_file():
            refined, reconciliation = load_spot_intrahour_audit(data_dir, inputs.execution)
            inputs = replace(inputs, execution=refined)

        reports = {case: replay_policy_inputs(strategy, inputs, case) for case in COST_SCENARIOS
                   if supports_replay(strategy.id, case)}
        base = reports["base"]
        clock = inputs.execution or inputs.signals
        metric_keys = (
            ("purchases", "btc_held", "gross_return_pct", "buy_and_hold_return_pct",
             "max_execution_close_drawdown_pct") if strategy.accumulate_spot else
            ("profit_factor", "completed_trades", "total_net_r", "max_execution_close_drawdown_pct")
        )
        results[strategy.id] = {
            "version": strategy.version, "market_type": strategy.market_type,
            "execution_timeframe": clock.timeframe, "trade_from_utc": base["trade_from"],
            "through_utc": clock.candles[-1].close_time_utc.isoformat(),
            "data": base["data"],
            **({"sentiment_data": base["sentiment_data"]} if "sentiment_data" in base else {}),
            "scenarios": {
                case: {key: report["metrics"][key] for key in metric_keys}
                for case, report in reports.items()
            },
        }

    for result in results.values():
        result["reaches_updated_perpetual_close"] = datetime.fromisoformat(result["through_utc"]) >= latest_close
    spot_observation = {}
    if updated_cache_dir is not None:
        for timeframe in timeframes:
            if (updated_cache_dir / f"BTC_USDT_SPOT_{timeframe}.csv").is_file():
                spot_observation[timeframe] = load_replay_series(
                    updated_cache_dir, timeframe, market_type="SPOT",
                ).provenance()
    return {
        "schema": "cka.research.frozen-strategy-profit-factor.v1",
        "requested_from_utc": FULL_HISTORY_FROM.isoformat(),
        "latest_perpetual_close_utc": latest_close.isoformat(),
        "perpetual_input_dir": str(source),
        "strategies": results,
        "spot_intrahour_reconciliation": reconciliation,
        "spot_observation_only": spot_observation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/rawdata"))
    parser.add_argument("--updated-cache-dir", type=Path, help="Saved cache with continuous perpetual 4H and daily candles")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = evaluate(args.data_dir, args.out.parent, args.updated_cache_dir)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
