"""Public trade plans derived from frozen observations."""
from __future__ import annotations

from datetime import datetime


ENTRY_REASONS = {
    "CONFIRMED_DAILY_BREAKOUT": "RANGE_BREAKOUT",
    "ACCEPTED_DAILY_BREAKOUT_RETEST": "RANGE_RETEST",
    "ACCEPTED_BREAKOUT_FAILURE": "FAILED_BREAKOUT",
    "DAILY_BIAS_SWEEP_SHIFT_RETEST": "SWEEP_RECLAIM",
    "DOW_ABC_WAVE_RECLAIM": "SPOT_RECLAIM",
}
EXIT_REASONS = {
    "BREAKOUT_INVALIDATED": "RANGE_INVALIDATED",
    "SMC_DAILY_BIAS_INVALIDATED": "DAILY_BIAS_INVALIDATED",
    "SPOT_DOW_TREND_INVALIDATED": "SPOT_TREND_INVALIDATED",
}
STOP_REASONS = {
    "BREAKOUT_TRAIL_PROPOSED": "BREAKOUT_TRAIL",
    "SPOT_CONFIRMED_HIGHER_LOW_TRAIL": "SPOT_TRAIL",
}
ENTRY_ACTIONS = frozenset({"LONG", "SHORT", "BUY"})
LEGACY_FIELDS = frozenset({
    "market_type", "evaluated_at", "data_status", "action", "order_type",
    "entry", "stop", "targets", "expires_at",
})


def trade_plan(observation, market, source, report, *, signal_frame):
    cutoff, decision = observation.decision_at, observation.decision
    if cutoff is None or decision is None:
        return None

    windows = report.get("windows", {}) if report is not None else {}
    ready = report is None or all(windows.get(frame, {}).get("status") == "READY"
                                  for frame in (signal_frame, "1d"))
    available = observation.expected_closes.get(signal_frame)
    current = source == "LIVE_CACHE" and cutoff == available and ready
    context = {"market_type": market, "evaluated_at": cutoff, "data_status": "CURRENT" if current else "CACHED"}
    steps = []
    if decision.exit_positions or decision.exit_reason:
        steps.append({
            **context, "action": "SELL" if market == "SPOT" else "CLOSE", "order_type": "NEXT_OPEN",
            "reason_code": EXIT_REASONS.get(decision.exit_reason, "EXIT_CONFIRMED"),
            "triggered_at": cutoff, "evidence": dict(decision.exit_evidence),
        })

    for setup in decision.setups:
        if market == "SPOT" and setup.side < 0:
            continue
        action = ("LONG" if setup.side > 0 else "SHORT") if market == "PERPETUAL" else "BUY"
        accumulating = market == "SPOT" and setup.cash_fraction is not None
        steps.append({
            **context, "action": action, "order_type": "LIMIT" if setup.limit is not None else "NEXT_OPEN",
            "entry": setup.limit, "stop": None if accumulating else setup.stop,
            "targets": [] if setup.target is None else [setup.target],
            "reason_code": ENTRY_REASONS.get(setup.reason, "ENTRY_CONFIRMED"), "reference_level": setup.source_level,
            "triggered_at": setup.known_at, "anchor_at": setup.anchor_at, "evidence": dict(setup.evidence),
            "sentiment_score": setup.sentiment.score if setup.sentiment is not None else None,
            "sentiment_at": setup.sentiment.observed_at if setup.sentiment is not None else None,
            "sentiment_classification": setup.sentiment.classification if setup.sentiment is not None else None,
            "management": "ACCUMULATE" if accumulating else ("TRAIL" if setup.target is None else None),
            **({"cash_fraction": setup.cash_fraction} if accumulating else {}),
        })

    if decision.stop_updates:
        reason = next((STOP_REASONS[event] for event in decision.events if event in STOP_REASONS), "STOP_CONFIRMED")
        steps.extend({**context, "action": "UPDATE_STOP", "stop": update.price, "reason_code": reason,
                      "triggered_at": update.known_at, "anchor_at": update.anchor_at,
                      "evidence": dict(update.evidence)}
                     for update in decision.stop_updates)

    for order in observation.paper_orders:
        if order["status"] != "PENDING" or datetime.fromisoformat(order["expiry_at"]) <= observation.as_of:
            continue
        steps.append({
            **context, "action": order["side"], "order_type": "LIMIT", "entry": order["entry"],
            "stop": order["active_stop"], "targets": [order[key] for key in ("tp1", "tp2", "tp3") if order[key] is not None],
            "expires_at": order["expiry_at"], "triggered_at": order.get("signal_at"), "reason_code": "DAILY_ZONE",
        })

    if not steps:
        return None
    primary = next((step for step in steps if step["action"] in ENTRY_ACTIONS), steps[0])
    return {**context, "action": primary["action"], "steps": steps}


def legacy_actions(results):
    """Keep the earlier flat workspace field and order of its action types."""
    priority = {"UPDATE_STOP": 1, "SELL": 2, "CLOSE": 2, "DAILY_ZONE": 3}
    return [
        {key: value for key, value in step.items() if key in LEGACY_FIELDS
         and not (key == "order_type" and step["action"] in {"SELL", "CLOSE"})}
        for result in results
        for step in sorted(result["steps"], key=lambda step: priority.get(step["reason_code"], priority.get(step["action"], 0)))
    ]
