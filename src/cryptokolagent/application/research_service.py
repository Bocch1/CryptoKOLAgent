"""Research runtime entry point shared by the CLI and the queue worker."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from cryptokolagent.application.research_replay import run_replay
from cryptokolagent.backtesting.policy_replay import REPLAY_VERSION, SPOT_ACCUMULATION_VERSION, SPOT_REPLAY_VERSION
from cryptokolagent.execution.paper_replay import COST_SCENARIOS
from cryptokolagent.market_data.fear_greed import FILENAME as FEAR_GREED_FILE
from cryptokolagent.market_data.replay_source import DATASET_MANIFEST
from cryptokolagent.market_data.spot_replay_source import SPOT_FILENAME
from cryptokolagent.strategies.replay_registry import STRATEGIES
from cryptokolagent.strategies.swing.daily_structure_flip.strategy import replay

FROZEN_STRATEGY = "structural_reversal"
REPLAY_STRATEGY_IDS = (FROZEN_STRATEGY, *STRATEGIES)


def research_paths() -> tuple[Path, Path]:
    data = Path(os.environ.get("CKA_DATA_DIR", "data/rawdata"))
    database = Path(os.environ.get("CKA_RESEARCH_DB", "var/research/replays.sqlite3"))
    return data, database


def replay_input_filenames(strategy_id: str) -> tuple[str, ...]:
    if strategy_id == FROZEN_STRATEGY:
        return ()
    strategy = STRATEGIES.get(strategy_id)
    if strategy is None:
        raise ValueError("Unsupported strategy")
    if strategy.market_type == "SPOT":
        filenames = (SPOT_FILENAME,)
    else:
        filenames = ("BTC_USDT_PERPETUAL_4h.csv", "BTC_USDT_PERPETUAL_1d.csv", DATASET_MANIFEST)
    return (*filenames, FEAR_GREED_FILE) if strategy.needs_fear_greed else filenames


def strategy_catalog() -> list[dict]:
    return [
        {"id": FROZEN_STRATEGY, "name": "Structural Reversal", "version": "v35",
         "status": "FROZEN_PAPER", "scenarios": ["base"], "timeframes": ["1d", "1h"],
         "market_type": "PERPETUAL", "catalog_role": "PRIMARY", "shadow_observation": True},
        *(
            {"id": strategy.id, "name": strategy.name, "version": strategy.version,
             "status": "FROZEN_PAPER", "scenarios": [case for case in COST_SCENARIOS if supports_replay(strategy.id, case)],
             "market_type": strategy.market_type,
             "shadow_observation": True,
             "catalog_role": "PRIMARY",
             "timeframes": ["1d", "4h", "1h"] if strategy.market_type == "SPOT" else ["1d", "4h"],
             **({"sentiment_source": "Alternative.me"} if strategy.needs_fear_greed else {})}
            for strategy in STRATEGIES.values()
        ),
    ]


def supports_replay(strategy: str, scenario: str) -> bool:
    if strategy == FROZEN_STRATEGY:
        return scenario == "base"
    spec = STRATEGIES.get(strategy)
    return spec is not None and scenario in COST_SCENARIOS and (scenario == "base" or not spec.accumulate_spot)


def replay_runtime_key(strategy: str) -> str | None:
    if strategy == FROZEN_STRATEGY:
        return "v35@frozen"
    spec = STRATEGIES.get(strategy)
    if spec is None:
        return None
    runtime = REPLAY_VERSION
    if spec.market_type == "SPOT":
        runtime = SPOT_ACCUMULATION_VERSION if spec.accumulate_spot else SPOT_REPLAY_VERSION
    return f"{spec.version}@{runtime}"


def execute_replay(strategy: str, scenario: str, data_dir: Path, scratch_dir: Path) -> dict:
    if not supports_replay(strategy, scenario):
        raise ValueError("Unsupported strategy and cost scenario")
    if strategy != FROZEN_STRATEGY:
        return run_replay(strategy, data_dir, scenario)
    with TemporaryDirectory(dir=scratch_dir) as temporary:
        path = Path(temporary) / "frozen-replay.json"
        process = replay(path, data_dir=data_dir)
        if process.returncode:
            raise RuntimeError(f"Frozen replay returned exit code {process.returncode}")
        report = json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema": "cka.research.frozen-replay.v1",
        "strategy_id": strategy,
        "strategy": "Structural Reversal",
        "strategy_version": "v35",
        "status": "FROZEN_PAPER",
        "instrument": "BTCUSDT_PERPETUAL",
        "market_type": "PERPETUAL",
        "execution_timeframe": "1h",
        "scenario": scenario,
        "report": report,
    }
