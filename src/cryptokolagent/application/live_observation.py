"""Inspect live inputs and adapt the frozen hourly strategy to the observation API."""
from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from cryptokolagent.application.policy_shadow import ShadowObservation, inspect_market_cache, latest_aligned_close
from cryptokolagent.application.research_service import FROZEN_STRATEGY
from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision
from cryptokolagent.market_data.fear_greed import load_live_fear_greed
from cryptokolagent.market_data.frozen_strategy_inputs import FROZEN_SUBDIR
from cryptokolagent.market_data.replay_source import latest_closed_at, load_replay_series
from cryptokolagent.strategies.replay_registry import STRATEGIES
from cryptokolagent.strategies.swing.daily_structure_flip.strategy import replay

logger = logging.getLogger(__name__)


def sentiment_status(cache_dir: Path, data_dir: Path, now: datetime) -> dict:
    cutoff = latest_closed_at(now, "4h")
    result = {"status": "MISSING", "latest": None, "eligible": None, "decision_at": cutoff}
    try:
        series = load_live_fear_greed(cache_dir, data_dir)
    except FileNotFoundError:
        return result
    except (OSError, ValueError):
        return {**result, "status": "INVALID"}
    latest = series.latest(now)
    if latest is None:
        return result
    eligible = series.at(cutoff)
    return {
        "status": "CURRENT" if latest.observed_at.date() == now.date() else "STALE",
        "latest": latest.provenance(),
        "eligible": eligible.provenance() if eligible is not None else None,
        "decision_at": cutoff,
    }


@lru_cache(maxsize=2)
def _frozen_orders(hourly: tuple[Candle, ...], daily: tuple[Candle, ...], scratch_dir: Path) -> tuple[dict, ...]:
    with TemporaryDirectory(dir=scratch_dir) as tmp:
        directory = Path(tmp)
        paths = {}
        for timeframe, candles in (("1h", hourly), ("1d", daily)):
            path = directory / f"{timeframe}.csv"
            paths[timeframe] = path
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("datetime", "open_time", "close_time", "open", "high", "low", "close", "volume"))
                writer.writerows(
                    (bar.open_time_utc.isoformat(), bar.open_time_utc.isoformat(),
                     bar.close_time_utc.isoformat(), bar.open, bar.high, bar.low, bar.close, bar.volume)
                    for bar in candles
                )
        result_file = directory / "observation.json"
        process = replay(result_file, daily=paths["1d"], hourly=paths["1h"])
        if process.returncode:
            logger.error("Frozen observation failed: %s", process.stderr.strip())
            raise ValueError("The frozen strategy could not replay the live cache")
        report = json.loads(result_file.read_text(encoding="utf-8"))
    keys = ("id", "algorithm", "side", "signal_at", "expiry_at", "status", "entry", "active_stop", "tp1", "tp2", "tp3")
    return tuple(
        {key: order[key] for key in keys}
        for order in report["orders"] if order["status"] in {"PENDING", "FILLED"}
    )


def inspect_frozen_cache(
    cache_dir: Path, scratch_dir: Path, as_of: datetime, *, chart_limit: int = 0,
    allow_cached: bool = False,
) -> ShadowObservation:
    frames = ("1h", "1d")
    expected = {frame: latest_closed_at(as_of, frame) for frame in frames}
    visible = {
        frame: tuple(bar for bar in load_replay_series(cache_dir, frame).candles if bar.close_time_utc <= as_of)
        for frame in frames
    }
    observed = {frame: bars[-1].close_time_utc if bars else None for frame, bars in visible.items()}
    blockers = tuple(f"CANDLE_NOT_CURRENT_{frame.upper()}" for frame in frames if expected[frame] != observed[frame])
    cutoff = None if blockers else observed["1h"]
    if allow_cached:
        cutoff = latest_aligned_close(visible["1h"], visible["1d"])
        if cutoff is not None:
            blockers = ()
    orders = ()
    if cutoff is not None:
        hourly = tuple(bar for bar in visible["1h"] if bar.close_time_utc <= cutoff)
        daily = tuple(bar for bar in visible["1d"] if bar.close_time_utc <= cutoff)
        warmup = datetime(2020, 1, 1, tzinfo=timezone.utc)
        if hourly[0].open_time_utc != daily[0].open_time_utc or daily[0].open_time_utc > warmup:
            blockers = ("FROZEN_WARMUP_MISSING",)
            cutoff = None
        else:
            orders = _frozen_orders(hourly, daily, scratch_dir)
    return ShadowObservation(
        FROZEN_STRATEGY, "v35", as_of, expected, observed,
        {frame: len(bars) for frame, bars in visible.items()}, blockers,
        None if blockers else Decision(),
        {frame: bars[-chart_limit:] for frame, bars in visible.items()} if chart_limit else None,
        orders, decision_at=cutoff,
    )


def inspect_available_market(
    strategy_id: str, cache_dir: Path, data_dir: Path, scratch_dir: Path, as_of: datetime, *, chart_limit: int = 0,
    symbol: str = "BTCUSDT",
) -> tuple[ShadowObservation, str | None]:
    """Select the newest valid decision across live and historical inputs."""
    frozen = strategy_id == FROZEN_STRATEGY
    if frozen and symbol != "BTCUSDT":
        raise ValueError("Frozen replay is only supported for BTCUSDT")
    signal_frame = "1h" if frozen else "4h"
    expected = {frame: latest_closed_at(as_of, frame) for frame in (signal_frame, "1d")}
    sources = [
        ("LIVE_CACHE", cache_dir), ("SAVED_CACHE", data_dir / "saved-market"), ("HISTORICAL_CACHE", data_dir),
    ]
    if frozen:
        sources.append(("HISTORICAL_CACHE", data_dir / FROZEN_SUBDIR))
    selected = None
    selected_source = None
    invalid = False
    for source, directory in sources:
        try:
            if frozen:
                observation = inspect_frozen_cache(directory, scratch_dir, as_of,
                                                   chart_limit=chart_limit, allow_cached=True)
            else:
                observation = inspect_market_cache(
                    STRATEGIES[strategy_id], cache_dir, data_dir, as_of, chart_limit=chart_limit, allow_cached=True,
                    candle_dir=directory, historical=source == "HISTORICAL_CACHE", symbol=symbol,
                )
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            invalid = True
            continue
        if observation.decision_at == expected[signal_frame]:
            return observation, source
        if selected is None or (
            observation.decision_at is not None
            and (selected.decision_at is None or observation.decision_at > selected.decision_at)
        ):
            selected, selected_source = observation, source
    if selected is not None:
        return selected, selected_source
    version = "v35" if frozen else STRATEGIES[strategy_id].version
    blocker = "OBSERVATION_INPUTS_INVALID" if invalid else "OBSERVATION_INPUTS_MISSING"
    return ShadowObservation(
        strategy_id, version, as_of, expected, {frame: None for frame in expected}, {}, (blocker,), None,
    ), None
