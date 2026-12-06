"""Independent 1H OHLC/order-event audit for BTC Swing.

This module NEVER decides the trading strategy or fills an order. It verifies
what the evaluator says it executed, from published bar prices and a complete
ordered event ledger. Bar paths are not invented within one OHLC candle.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping

import pandas as pd


EXIT_TYPES = {
    "INITIAL_STOP", "PROTECTION_STOP", "STRUCTURE_INVALIDATION_EXIT",
    "FIXED_1R_PARTIAL", "STRUCTURAL_TP1_PARTIAL", "TIME_EXIT",
    "STAGNATION_EXIT", "POSITION_EXIT",
}
FILL_TYPES = {"LIMIT_FILLED", "MARKET_FILLED"}
STOP_UPDATE_TYPES = {"FIXED_1R_PROTECTION", "STRUCTURAL_TP2_TRAIL", "MFE_TRAIL", "STOP_TIGHTENED"}
UNRESOLVED = {"DATA_TRUNCATED", "GAP_THROUGH_STOP_UNRESOLVED", "NO_DATA"}


def _f(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise AssertionError(f"non-finite audit value {value!r}")
    return number


def _ts(value: Any) -> pd.Timestamp:
    timestamp = pd.to_datetime(value, utc=True, errors="raise")
    if pd.isna(timestamp):
        raise AssertionError("missing audit timestamp")
    return timestamp


def replay_execution(
    plan: Any,
    future: pd.DataFrame,
    result: Mapping[str, Any],
    *,
    wait_execution_bars: int,
    strict_quantity: bool = True,
) -> Dict[str, Any]:
    """Reconstruct *every* executed 1H close from raw prices and event receipts.

    Raises AssertionError when amount/sequence/price/ledger accounting conflicts.
    For open orders, cover the whole waiting interval; after filling stop at
    actual exit, not at the last bar supplied for evaluation.
    """
    status = str(result.get("status", ""))
    if status in {"INVALID_PLAN", "INVALID_DATA"}:
        raise AssertionError(f"cannot audit invalid execution: {status}")
    candles = future.copy()
    candles["datetime"] = pd.to_datetime(candles["datetime"], utc=True)
    candles = candles.sort_values("datetime", kind="stable").reset_index(drop=True)
    events = list(result.get("execution_events") or [])
    indexed_events: Dict[pd.Timestamp, List[dict]] = {}
    for event in events:
        indexed_events.setdefault(_ts(event["timestamp"]), []).append(event)

    fill_time = _ts(result["fill_time"]) if result.get("fill_time") else None
    exit_time = _ts(result["exit_time"]) if result.get("exit_time") else None
    if fill_time is not None:
        if status == "DATA_TRUNCATED":
            last = candles.iloc[-1]["datetime"]
        elif exit_time is None:
            raise AssertionError("filled settled trade missing exit timestamp")
        else:
            last = exit_time
        selected = candles.loc[candles["datetime"] <= last]
    else:
        selected = candles.iloc[:max(0, int(wait_execution_bars))]
        if result.get("cancel_time"):
            selected = selected.loc[selected["datetime"] <= _ts(result["cancel_time"])]

    action = str(plan.plan.action).upper()
    side = 1.0 if action == "LONG" else -1.0
    current_stop = _f(result.get("initial_stop_loss") or plan.plan.stop_loss)
    entry = _f(result["fill_price"]) if fill_time else 0.0
    qty = _f(result.get("position_quantity", 0)) if fill_time else 0.0
    # Estimated *round-trip*, not exchange-proven fees. Allocate half to
    # entry, half across closed fractions; preserve clear provenance.
    # The evaluator publishes cent-rounded money for human-facing output,
    # but computes net R with full-precision estimated fees. Replay with the
    # SAME raw fee, independently checking that the displayed cents agree.
    # Do not fall back to the rounded money field: it masks accounting drift.
    if fill_time and "estimated_cost_usd_raw" not in result:
        raise AssertionError("missing high-precision fee basis for net R audit")
    total_cost_estimate = _f(result["estimated_cost_usd_raw"]) if fill_time else 0.0
    if total_cost_estimate < 0:
        raise AssertionError("negative estimated transaction cost")
    if fill_time and abs(_f(result["estimated_cost_usd"]) - round(total_cost_estimate, 2)) > 1e-8:
        raise AssertionError("cent-rounded fee contradicts raw fee basis")
    cumulative_cost_estimate = 0.0
    if fill_time and strict_quantity and result.get("position_quantity_source") != "RISK_METRICS_POSITION_QUANTITY":
        raise AssertionError("production position quantity was inferred rather than provided")
    if fill_time and qty <= 0:
        raise AssertionError("filled order has zero position quantity")

    order_state = "PENDING"
    remaining = 0.0
    gross_replayed = 0.0
    trace: List[dict] = []
    seen_exit_quantity = 0.0
    fill_count = 0
    ambiguities = 0
    event_times = []
    # A second, price-trigger-based consistency check independently checks
    # that a recorded resting order or active stop wasn't silently skipped.
    entry_limit = _f(plan.plan.entry_target) if plan.plan.entry_target is not None else (
        _f(plan.plan.entry_zone[1]) if action == "LONG" else _f(plan.plan.entry_zone[0])
    )
    tol = 1e-7
    for i, row in selected.iterrows():
        timestamp = row["datetime"]
        open_, high, low, close = (_f(row[name]) for name in ("open", "high", "low", "close"))
        if not (0 < low <= min(open_, close) <= max(open_, close) <= high):
            raise AssertionError(f"invalid candle at {timestamp}")
        before_state, before_remaining, before_stop = order_state, remaining, current_stop
        bar_events = indexed_events.get(timestamp, [])
        if (before_state == "PENDING" and fill_time is not None and timestamp < fill_time
            and str(getattr(plan.plan, "order_type", "LIMIT")).upper() == "LIMIT"
            and str(getattr(plan.plan, "entry_mode", "")).upper() != "SR_CONFIRMED_RETEST_LIMIT"):
            if (low <= entry_limit if action == "LONG" else high >= entry_limit):
                raise AssertionError("resting limit crossed but recorded fill was delayed")
        if before_state == "OPEN" and remaining > tol:
            crossed_stop = low <= before_stop if action == "LONG" else high >= before_stop
            if crossed_stop and not any(e.get("type") in {"INITIAL_STOP", "PROTECTION_STOP"} for e in bar_events):
                raise AssertionError("active stop crossed without a recorded stop execution")
        
        bar_exit_qty = 0.0
        for event in bar_events:
            kind = str(event["type"])
            event_times.append(timestamp)
            if kind in FILL_TYPES:
                fill_count += 1
                if fill_count != 1 or order_state != "PENDING":
                    raise AssertionError("duplicate fill or fill after terminal event")
                if _ts(event["timestamp"]) != fill_time:
                    raise AssertionError("fill timestamp differs from recorded fill")
                if abs(_f(event["price"]) - entry) > tol:
                    raise AssertionError("fill event price mismatch")
                if not (low-tol <= entry <= high+tol):
                    raise AssertionError("fill price outside execution candle")
                remaining = 1.0
                cumulative_cost_estimate += 0.5 * total_cost_estimate
                order_state = "OPEN"
                if abs(_f(event.get("quantity", qty))-qty) > max(1e-8,qty*1e-8):
                    raise AssertionError("filled quantity inconsistent")
            elif kind in EXIT_TYPES:
                if order_state != "OPEN":
                    raise AssertionError(f"exit {kind} with no open position")
                fraction = _f(event["fraction"])
                price = _f(event["price"])
                if fraction <= 0 or fraction > remaining + tol:
                    raise AssertionError("exit fraction outside remaining position")
                if price < low-tol or price > high+tol:
                    raise AssertionError(f"exit price outside OHLC: {kind} at {timestamp}")
                if kind in {"INITIAL_STOP", "PROTECTION_STOP"}:
                    expected = min(current_stop, open_) if action == "LONG" else max(current_stop, open_)
                    if abs(price-expected) > 1e-6:
                        raise AssertionError(f"incorrect stop execution price {price} != {expected}")
                expected_gross_r = (price-entry)*side / abs(entry-_f(result["initial_stop_loss"])) * fraction
                if abs(expected_gross_r-_f(event.get("net_r_contribution_before_cost", 0))) > 1e-6:
                    raise AssertionError("event R does not match traded quantity and price")
                gross_replayed += qty * fraction * (price-entry)*side
                cumulative_cost_estimate += total_cost_estimate * 0.5 * fraction
                bar_exit_qty += qty*fraction
                seen_exit_quantity += fraction
                remaining = max(0.0, remaining-fraction)
                if abs(_f(event.get("remaining_fraction", remaining))-remaining) > 1e-6:
                    raise AssertionError("remaining position does not reconcile")
                if remaining <= tol:
                    remaining = 0.0
                    order_state = "CLOSED"
            elif kind in STOP_UPDATE_TYPES:
                if order_state != "OPEN":
                    raise AssertionError("stop changed without an open position")
                previous, updated = _f(event["previous_stop"]), _f(event["new_stop"])
                if abs(previous-current_stop) > 1e-6:
                    raise AssertionError("stop update from incorrect previous stop")
                if side*(updated-previous) < -tol:
                    raise AssertionError("stop was loosened")
                current_stop = updated
            else:
                raise AssertionError(f"unknown execution event: {kind}")
        if any(k in {"INITIAL_STOP", "PROTECTION_STOP"} for k in [e["type"] for e in bar_events]):
            high_target = any(e["type"] in {"FIXED_1R_PARTIAL", "STRUCTURAL_TP1_PARTIAL"} for e in bar_events)
            if high_target:
                ambiguities += 1
        remaining_mark_pnl = qty * remaining * (close-entry) * side if fill_count else 0.0
        realized_net = gross_replayed - cumulative_cost_estimate
        base_risk = qty * abs(entry - _f(result["initial_stop_loss"])) if fill_count else 0.0
        trace.append({
            "bar_index": len(trace)+1,
            "datetime": str(timestamp),
            "open":open_, "high":high, "low":low, "close":close,
            "state_before":before_state, "state_after":order_state,
            "remaining_quantity_before":round(qty*before_remaining, 10),
            "remaining_quantity_after":round(qty*remaining, 10),
            "active_stop_before":before_stop if before_state=="OPEN" else None,
            "active_stop_after":current_stop if order_state=="OPEN" else None,
            "exit_quantity_this_bar":round(bar_exit_qty, 10),
            "cumulative_gross_pnl_usd":round(gross_replayed, 8),
            "cumulative_estimated_cost_usd":round(cumulative_cost_estimate, 8),
            "cumulative_realized_net_pnl_usd":round(realized_net, 8),
            "unrealized_mark_to_close_pnl_usd":round(remaining_mark_pnl, 8),
            "mark_to_close_net_pnl_usd":round(realized_net + remaining_mark_pnl, 8),
            "cumulative_realized_net_r":round(realized_net/base_risk, 8) if base_risk>0 else None,
            "events":bar_events,
            "ohlc_path_order_known":False,
        })

    if fill_time is None and trace:
        trace[-1]["state_after"] = (
            "EXPIRED" if status == "EXPIRED_UNFILLED" else
            "UNRESOLVED" if status == "DATA_TRUNCATED" else "CANCELLED"
        )
        trace[-1]["terminal_reason"] = status
    if fill_time is not None and status == "DATA_TRUNCATED" and trace:
        trace[-1]["state_after"] = "OPEN_UNRESOLVED"
        trace[-1]["terminal_reason"] = status

    if fill_time is None:
        if fill_count or events:
            raise AssertionError("unfilled order contains trade receipts")
    else:
        if fill_count != 1:
            raise AssertionError("filled order missing exactly one fill event")
        if status == "DATA_TRUNCATED":
            if not remaining > tol:
                raise AssertionError("truncated trade unexpectedly fully closed")
        elif abs(remaining) > tol or abs(seen_exit_quantity-1) > tol:
            raise AssertionError("completed trade was not completely closed")
        initial_risk = qty * abs(entry-_f(result["initial_stop_loss"]))
        if abs(initial_risk-_f(result["actual_initial_risk_usd"])) > max(1e-4,initial_risk*1e-8):
            raise AssertionError("risk basis does not equal executed quantity × stop distance")
        reported_gross = _f(result["gross_pnl_usd"])
        if abs(gross_replayed-reported_gross) > 0.011:
            raise AssertionError(f"gross PnL mismatch: {gross_replayed} vs {reported_gross}")
        reported_gross_r = _f(result["gross_r_multiple"])
        if abs(reported_gross_r-gross_replayed/initial_risk) > 1e-6:
            raise AssertionError("gross R mismatch")
        cost = total_cost_estimate
        if status != "DATA_TRUNCATED" and abs(cumulative_cost_estimate-cost) > 1e-6:
            raise AssertionError("allocated entry/exit fees do not reconcile to estimated round trip")
        if abs(_f(result["cost_r_multiple"])-cost/initial_risk) > 1e-6:
            raise AssertionError("cost R mismatch with full-precision fee basis")
        expected_net_r = (gross_replayed-cost)/initial_risk
        if abs(_f(result["net_r_multiple"])-expected_net_r) > 1e-6:
            raise AssertionError(
                f"net R mismatch: reported={result['net_r_multiple']}, "
                f"replayed={expected_net_r:.10f}, "
                f"raw_cost_usd={cost:.10f}, "
                f"display_cost_usd={result['estimated_cost_usd']}"
            )
        if abs(_f(result["pnl_usd"])-(gross_replayed-cost)) > 0.0050001:
            raise AssertionError("net USD PnL mismatch")
        if abs(_f(result["remaining_position_ratio"])-remaining) > 1e-6:
            raise AssertionError("remaining position contract mismatch")
        if status != "DATA_TRUNCATED" and exit_time != trace[-1]["datetime"] and str(exit_time) != trace[-1]["datetime"]:
            if exit_time != _ts(trace[-1]["datetime"]):
                raise AssertionError("bar trace does not end at final exit")

    selected_times = set(selected["datetime"])
    for event_time in indexed_events:
        if event_time not in selected_times:
            raise AssertionError("execution event outside audited candle window")

    return {
        "audit_version": "swing-execution-audit-v23.33",
        "passed": True,
        "status": status,
        "bars_audited": len(trace),
        "fill_count": fill_count,
        "exit_fraction_sum": round(seen_exit_quantity, 10),
        "replayed_gross_pnl_usd": round(gross_replayed, 8),
        "replayed_estimated_cost_usd_raw": total_cost_estimate,
        "cost_estimate_semantics": "POSITION_LEVEL_ESTIMATED_ROUND_TRIP_NOT_EXCHANGE_FILLS; HALF_ENTRY_HALF_EXIT_FRACTION",
        "intrabar_sequence_known": False,
        "same_bar_policy": result.get("same_bar_policy"),
        "same_bar_ambiguous": bool(result.get("same_bar_ambiguous")),
        "bar_trace": trace,
    }
