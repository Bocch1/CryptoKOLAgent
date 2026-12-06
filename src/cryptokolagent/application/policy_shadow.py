"""Read-only decisions at a closed candle with matching daily context."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from cryptokolagent.application.research_replay import PolicyInputs, load_policy_inputs
from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision
from cryptokolagent.domain.sentiment import FearGreedReading
from cryptokolagent.market_data.fear_greed import load_live_fear_greed
from cryptokolagent.market_data.replay_source import CandleSeries, DURATIONS, latest_closed_at, load_replay_series
from cryptokolagent.market_data.spot_replay_source import load_spot_replay
from cryptokolagent.strategies.replay_registry import STRATEGIES, ReplayStrategy
from cryptokolagent.strategies.swing.policy_timeline import PolicyTimeline


@dataclass(frozen=True)
class ShadowObservation:
    strategy_id: str
    strategy_version: str
    as_of: datetime
    expected_closes: dict[str, datetime]
    observed_closes: dict[str, datetime | None]
    visible_bar_counts: dict[str, int]
    blockers: tuple[str, ...]
    decision: Decision | None
    chart: dict[str, tuple[Candle, ...]] | None = None
    paper_orders: tuple[dict, ...] = ()
    decision_at: datetime | None = None
    decision_sentiment: FearGreedReading | None = None

    @property
    def status(self) -> str:
        decision = self.decision
        if decision is None:
            return "BLOCKED"
        if self.paper_orders or decision.setups or decision.stop_updates or decision.exit_positions or decision.exit_reason:
            return "POLICY_EVENT"
        return "NO_NEW_SIGNAL"


def latest_aligned_close(
    signals: tuple[Candle, ...], daily: tuple[Candle, ...],
    *, eligible: Callable[[datetime], bool] | None = None,
) -> datetime | None:
    daily_closes = {bar.close_time_utc for bar in daily}
    for bar in reversed(signals):
        close = bar.close_time_utc
        if latest_closed_at(close, "1d") in daily_closes and (eligible is None or eligible(close)):
            return close
    return None


def inspect_policy_snapshot(
    strategy: ReplayStrategy, inputs: PolicyInputs, as_of: datetime, *, chart_limit: int = 0,
    allow_cached: bool = False,
) -> ShadowObservation:
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("Observation cutoff must include a timezone")
    as_of = as_of.astimezone(timezone.utc)
    if not strategy.needs_fear_greed and inputs.sentiment is not None:
        raise ValueError("Observation input does not match the strategy sentiment requirement")
    tapes = (inputs.signals, inputs.daily)
    if tuple(tape.timeframe for tape in tapes) != ("4h", "1d"):
        raise ValueError("Observation requires 4H signals and 1D context")

    expected = {tape.timeframe: latest_closed_at(as_of, tape.timeframe) for tape in tapes}
    visible: dict[str, tuple[Candle, ...]] = {
        tape.timeframe: tuple(bar for bar in tape.candles if bar.close_time_utc <= as_of) for tape in tapes
    }
    observed = {frame: bars[-1].close_time_utc if bars else None for frame, bars in visible.items()}
    blockers = tuple(f"CANDLE_NOT_CURRENT_{frame.upper()}" for frame, stamp in expected.items() if observed[frame] != stamp)
    cutoff = None if blockers else observed["4h"]
    sentiment_at = inputs.sentiment.at if inputs.sentiment is not None else None
    if allow_cached:
        cutoff = latest_aligned_close(visible["4h"], visible["1d"])
        if cutoff is not None:
            blockers = ()
            if sentiment_at is not None and sentiment_at(cutoff) is None:
                cutoff = latest_aligned_close(
                    visible["4h"], visible["1d"], eligible=lambda close: sentiment_at(close) is not None,
                )
    reading = sentiment_at(cutoff) if cutoff is not None and sentiment_at is not None else None
    if strategy.needs_fear_greed and (sentiment_at is None or (not blockers and reading is None)):
        blockers += ("SENTIMENT_NOT_AVAILABLE",)
        cutoff = None
    decision = None
    if cutoff is not None:
        timeline = PolicyTimeline(
            strategy.factory(), visible["1d"], sentiment_at=sentiment_at,
            reset_daily_swings_on_gap=strategy.market_type == "SPOT",
        )
        for candle in visible["4h"]:
            if candle.close_time_utc > cutoff:
                break
            decision = timeline.close(candle)
    counts = {frame: len(bars) for frame, bars in visible.items()}
    chart = {frame: bars[-chart_limit:] for frame, bars in visible.items()} if chart_limit else None
    return ShadowObservation(
        strategy.id, strategy.version, as_of, expected, observed, counts, blockers, decision, chart,
        decision_at=cutoff, decision_sentiment=reading,
    )


def inspect_cached_policy(strategy_id: str, data_dir: Path, as_of: datetime) -> ShadowObservation:
    strategy = STRATEGIES.get(strategy_id)
    if strategy is None:
        raise ValueError("No replay policy is available for the observation")
    return inspect_policy_snapshot(strategy, load_policy_inputs(strategy, data_dir), as_of)


def _continuously_observed_tail(series: CandleSeries, as_of: datetime) -> CandleSeries:
    candles = tuple(bar for bar in series.candles if bar.close_time_utc <= as_of)
    elapsed = DURATIONS[series.timeframe]
    for index in range(len(candles) - 1, 0, -1):
        if candles[index].open_time_utc - candles[index - 1].open_time_utc != elapsed:
            return replace(series, candles=candles[index:])
    return replace(series, candles=candles)


def inspect_market_cache(
    strategy: ReplayStrategy, cache_dir: Path, sentiment_dir: Path, as_of: datetime, *, chart_limit: int = 0,
    allow_cached: bool = False, candle_dir: Path | None = None, historical: bool = False, symbol: str = "BTCUSDT",
) -> ShadowObservation:
    """Inspect the live tapes or the configured historical dataset."""
    directory = candle_dir if candle_dir is not None else cache_dir
    if historical and strategy.market_type == "SPOT" and symbol == "BTCUSDT":
        spot = load_spot_replay(directory)
        h4, daily = spot.h4, spot.daily
    else:
        allow_gaps = symbol != "BTCUSDT" and directory != cache_dir
        h4 = load_replay_series(directory, "4h", market_type=strategy.market_type, symbol=symbol, allow_gaps=allow_gaps)
        daily = load_replay_series(directory, "1d", market_type=strategy.market_type, symbol=symbol, allow_gaps=allow_gaps)
    if symbol != "BTCUSDT":
        h4 = _continuously_observed_tail(h4, as_of)
        daily = _continuously_observed_tail(daily, as_of)
        if daily.candles:
            daily_start = daily.candles[0].open_time_utc
            h4 = replace(h4, candles=tuple(bar for bar in h4.candles if bar.open_time_utc >= daily_start))
        if len(h4.candles) < 121 or len(daily.candles) < 21:
            expected = {frame: latest_closed_at(as_of, frame) for frame in ("4h", "1d")}
            return ShadowObservation(strategy.id, strategy.version, as_of, expected, {}, {}, ("WARMUP_INCOMPLETE",), None)
    sentiment = None
    if strategy.needs_fear_greed:
        try:
            sentiment = load_live_fear_greed(cache_dir, sentiment_dir)
        except (OSError, ValueError):
            pass
    return inspect_policy_snapshot(
        strategy, PolicyInputs(h4, daily, {}, None, sentiment), as_of,
        chart_limit=chart_limit, allow_cached=allow_cached,
    )
