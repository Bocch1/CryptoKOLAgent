"""Run historical research, inspect closed market data, or start the replay worker."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import signal
from threading import Event

from cryptokolagent.application.policy_shadow import inspect_market_cache
from cryptokolagent.application.research_service import (
    REPLAY_STRATEGY_IDS, execute_replay, replay_input_filenames, replay_runtime_key, research_paths,
    supports_replay,
)
from cryptokolagent.infrastructure.replay_inputs import capture_inputs, verify_inputs
from cryptokolagent.infrastructure.research_jobs import ResearchJobs
from cryptokolagent.market_data.demo_source import write_demo_data
from cryptokolagent.market_data.frozen_strategy_inputs import prepare_frozen_inputs
from cryptokolagent.strategies.replay_registry import STRATEGIES

logger = logging.getLogger("cryptokolagent.replay")


def work_one(jobs: ResearchJobs, data_dir: Path) -> bool:
    claim = jobs.claim()
    if claim is None:
        return False
    if not supports_replay(claim.strategy, claim.scenario) or (
        claim.runtime_key is not None and claim.runtime_key != replay_runtime_key(claim.strategy)
    ):
        logger.warning("Replay %s requires unavailable runtime %s", claim.job_id, claim.runtime_key)
        jobs.finish(claim, error="STRATEGY_VERSION_UNAVAILABLE")
        return True
    logger.info("Started replay %s %s %s", claim.job_id, claim.strategy, claim.scenario)
    with jobs.keep_lease(claim):
        try:
            filenames = replay_input_filenames(claim.strategy)
            if filenames:
                root = jobs.path.parent / "replay-inputs"
                key = claim.input_snapshot
                if key is None:
                    key = capture_inputs(root, data_dir, filenames)
                    if not jobs.pin_snapshot(claim, key):
                        logger.warning("Replay %s lost its lease before pinning the inputs", claim.job_id)
                        return True
                data_dir = verify_inputs(root, key, filenames)
            result = execute_replay(claim.strategy, claim.scenario, data_dir, jobs.path.parent)
            saved = jobs.finish(claim, result=result)
        except (OSError, UnicodeError, ValueError, RuntimeError):
            logger.exception("Replay %s failed", claim.job_id)
            jobs.finish(claim, error="REPLAY_FAILED")
        else:
            if saved:
                logger.info("Completed replay %s", claim.job_id)
            else:
                logger.warning("Replay %s lease expired before saving the result", claim.job_id)
    return True


def main() -> None:
    data_dir, database = research_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--database", type=Path, default=database)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("strategy", choices=REPLAY_STRATEGY_IDS)
    run.add_argument("--scenario", choices=("base", "stress"), default="base")
    run.add_argument("--out", type=Path, required=True)
    observe = commands.add_parser("observe", help="Inspect strategies against a refreshed market cache")
    observe.add_argument("strategies", nargs="+", choices=tuple(STRATEGIES), metavar="STRATEGY")
    observe.add_argument("--cache-dir", type=Path)
    observe.add_argument("--as-of", type=datetime.fromisoformat, help="ISO timestamp with UTC offset; defaults to now")
    refresh = commands.add_parser("refresh", help="Fetch and validate Binance public candles")
    refresh.add_argument("symbol")
    refresh.add_argument("--market-type", choices=("PERPETUAL", "SPOT"), default="PERPETUAL")
    refresh.add_argument("--cache-dir", type=Path)
    worker = commands.add_parser("worker")
    worker.add_argument("--once", action="store_true")
    api = commands.add_parser("api")
    api.add_argument("--port", type=int, default=8769)
    demo = commands.add_parser("demo-data")
    demo.add_argument("--out", type=Path, required=True)
    commands.add_parser("prepare-frozen", help="Download and verify the frozen BTCUSDT baseline")
    args = parser.parse_args()
    replay_data_dir = args.data_dir if args.data_dir is not None else data_dir

    if args.command == "prepare-frozen":
        try:
            print(prepare_frozen_inputs(replay_data_dir).resolve())
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        return

    if args.command == "demo-data":
        try:
            write_demo_data(args.out)
        except FileExistsError:
            parser.error("The demo output directory already exists. Choose a new directory.")
        print(args.out.resolve())
        return

    if args.command == "api":
        if not 1 <= args.port <= 65535:
            parser.error("The port must be between 1 and 65535.")
        import uvicorn
        from cryptokolagent.interfaces.research_web.app import create_app

        uvicorn.run(create_app(args.database, data_dir=args.data_dir),
                    host="127.0.0.1", port=args.port, proxy_headers=False)
        return

    if args.command == "run":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        try:
            report = execute_replay(args.strategy, args.scenario, replay_data_dir, args.out.parent)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(args.out.resolve())
        return

    if args.command == "observe":
        from cryptokolagent.market_data.settings import MarketDataSettings

        cache_dir = args.cache_dir or Path(MarketDataSettings().CKA_LIVE_CACHE_DIR)
        as_of = args.as_of or datetime.now(timezone.utc)
        if as_of.utcoffset() is None:
            parser.error("--as-of must include a UTC offset")
        observations = []
        for strategy_id in args.strategies:
            strategy = STRATEGIES[strategy_id]
            try:
                observation = inspect_market_cache(strategy, cache_dir, replay_data_dir, as_of)
            except (OSError, ValueError) as exc:
                parser.error(f"{strategy_id}: {exc}")
            observations.append({"market_type": strategy.market_type, "status": observation.status,
                                 **asdict(observation)})
        print(json.dumps({"mode": "SHADOW", "observations": observations},
                         indent=2, default=datetime.isoformat, allow_nan=False))
        return

    if args.command == "refresh":
        from cryptokolagent.application.market_refresh import RefreshRejected, refresh_market_cache
        from cryptokolagent.market_data.settings import MarketDataSettings

        runtime = MarketDataSettings()
        try:
            report = refresh_market_cache(
                args.symbol, args.market_type, "SWING", runtime=runtime,
                cache_dir=args.cache_dir, seed_dir=replay_data_dir,
            )
        except (OSError, ValueError, RefreshRejected) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2, allow_nan=False))
        if report["status"] != "READY":
            raise SystemExit(1)
        return

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    jobs = ResearchJobs(args.database)
    jobs.initialize()
    if args.once:
        work_one(jobs, replay_data_dir)
        return
    stop = Event()

    def shutdown(*_args):
        stop.set()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    while not stop.is_set():
        if not work_one(jobs, replay_data_dir):
            stop.wait(1.0)


if __name__ == "__main__":
    main()
