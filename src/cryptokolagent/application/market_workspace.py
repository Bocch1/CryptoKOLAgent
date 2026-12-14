"""Market charts and public actions for the trading workspace."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from cryptokolagent.application.decision_digest import legacy_actions, trade_plan
from cryptokolagent.application.live_observation import inspect_available_market
from cryptokolagent.application.policy_shadow import ShadowObservation
from cryptokolagent.application.research_service import FROZEN_STRATEGY, REPLAY_STRATEGY_IDS
from cryptokolagent.market_data.replay_source import latest_closed_at, load_replay_series
from cryptokolagent.market_data.spot_replay_source import load_spot_replay
from cryptokolagent.strategies.replay_registry import STRATEGIES

MARKETS = ("PERPETUAL", "SPOT")
CHART_TIMEFRAMES = ("4h", "1d")
WorkspaceSymbol = Literal["BTCUSDT", "ETHUSDT", "SOLUSDT"]


def workspace_strategies(symbol: WorkspaceSymbol) -> tuple[str, ...]:
    return REPLAY_STRATEGY_IDS if symbol == "BTCUSDT" else tuple(STRATEGIES)


def market_chart(
    market: str, cache_dir: Path, data_dir: Path, now: datetime, *, limit: int, symbol: WorkspaceSymbol = "BTCUSDT",
) -> dict:
    frames = {
        frame: {"expected_close": latest_closed_at(now, frame), "observed_close": None,
                "bar_count": 0, "source": None, "candles": ()}
        for frame in CHART_TIMEFRAMES
    }
    for source, directory in (
        ("LIVE_CACHE", cache_dir), ("SAVED_CACHE", data_dir / "saved-market"), ("HISTORICAL_CACHE", data_dir),
    ):
        pending = [frame for frame, item in frames.items() if item["observed_close"] != item["expected_close"]]
        if not pending:
            break
        spot = None
        if symbol == "BTCUSDT" and market == "SPOT" and source == "HISTORICAL_CACHE":
            try:
                spot = load_spot_replay(directory)
            except (OSError, ValueError):
                continue
        for frame in pending:
            try:
                if spot is None:
                    tape = load_replay_series(
                        directory, frame, market_type=market, symbol=symbol,
                        allow_gaps=symbol != "BTCUSDT" and source != "LIVE_CACHE",
                    )
                else:
                    tape = spot.h4 if frame == "4h" else spot.daily
            except (OSError, ValueError):
                continue
            visible = tuple(bar for bar in tape.candles if bar.close_time_utc <= now)
            previous = frames[frame]["observed_close"]
            if visible and (previous is None or visible[-1].close_time_utc > previous):
                frames[frame].update(
                    observed_close=visible[-1].close_time_utc, bar_count=len(visible),
                    source=source, candles=visible[-limit:],
                )
    return {"market_type": market, "frames": frames}


def public_actions(
    observation: ShadowObservation, market: str, source: str | None, refresh: dict | None,
) -> list[dict]:
    cutoff, decision = observation.decision_at, observation.decision
    if cutoff is None or decision is None:
        return []
    frame = "1h" if observation.strategy_id == FROZEN_STRATEGY else "4h"
    windows = refresh.get("windows", {}) if refresh is not None else {}
    ready = refresh is None or (bool(windows) and all(
        windows[item].get("status") == "READY" for item in (frame, "1d") if item in windows
    ))
    current = source == "LIVE_CACHE" and cutoff == observation.expected_closes[frame] and ready
    context = {"market_type": market, "evaluated_at": cutoff, "data_status": "CURRENT" if current else "CACHED"}
    actions = []
    for setup in decision.setups:
        if market == "SPOT" and setup.side < 0:
            continue
        action = ("LONG" if setup.side > 0 else "SHORT") if market == "PERPETUAL" else "BUY"
        actions.append({
            **context, "action": action, "order_type": "LIMIT" if setup.limit is not None else "NEXT_OPEN",
            "entry": setup.limit, "stop": setup.stop, "targets": [setup.target] if setup.target is not None else [],
        })
    for update in decision.stop_updates:
        actions.append({**context, "action": "UPDATE_STOP", "stop": update.price})
    if decision.exit_positions or decision.exit_reason:
        actions.append({**context, "action": "SELL" if market == "SPOT" else "CLOSE"})
    for order in observation.paper_orders:
        if order["status"] != "PENDING" or datetime.fromisoformat(order["expiry_at"]) <= observation.as_of:
            continue
        actions.append({
            **context, "action": order["side"], "order_type": "LIMIT", "entry": order["entry"],
            "stop": order["active_stop"], "targets": [order[key] for key in ("tp1", "tp2", "tp3") if order[key] is not None],
            "expires_at": order["expiry_at"],
        })
    return actions


def workspace_recommendations(
    cache_dir: Path, data_dir: Path, scratch_dir: Path, now: datetime, refresh: dict[str, dict],
    *, grouped: bool = False, symbol: WorkspaceSymbol = "BTCUSDT",
    audit_rows: list | None = None,
) -> tuple[list[dict], int]:
    results = []
    evaluated = 0
    for strategy_id in workspace_strategies(symbol):
        frozen = strategy_id == FROZEN_STRATEGY
        market = "PERPETUAL" if frozen else STRATEGIES[strategy_id].market_type
        options = {"symbol": symbol}
        if audit_rows is not None:
            from cryptokolagent.application.workspace_ai import CHART_LIMIT
            options["chart_limit"] = CHART_LIMIT
        observation, source = inspect_available_market(strategy_id, cache_dir, data_dir, scratch_dir, now, **options)
        evaluated += observation.decision_at is not None and observation.decision is not None
        result = trade_plan(observation, market, source, refresh.get(market), signal_frame="1h" if frozen else "4h")
        if audit_rows is not None:
            audit_rows.append((observation, source, market, result))
        if result is not None:
            results.append(result)
    results.sort(key=lambda result: result["evaluated_at"], reverse=True)
    return (results if grouped else legacy_actions(results)), evaluated
