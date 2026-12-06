"""Executable delayed-entry timing resimulation for Swing backtests.

v23.20 research-only module.

Purpose
-------
The official v23.16+ strategy remains unchanged.  This module tests whether a
future strategy could replace first-touch PASSIVE_LIMIT execution with a causal
1H defence/reclaim trigger *without relaxing the existing RR framework*.

For each official filled trade we inspect only causally available 1H bars.
Two execution families are compared:

1. delayed MARKET chase controls from v23.18/v23.19; and
2. confirmed-retest LIMIT execution introduced in v23.20.

For confirmed retests, the original touch must first FULL_DEFEND, or an adverse
close must be followed by a one-bar FULL_DEFEND reclaim.  Only after that close
is known does the original official LIMIT price become active again.  The order
then waits either one 1H bar or one natural 4H signal window for a real retest.
If filled, the original entry, structural stop, target ladder and management
semantics are preserved exactly, so RR is not relaxed and chase slippage is not
introduced.

This remains research-only because RecommendationEngine market facts are not
rebuilt at the later confirmation/retest time.
"""

from __future__ import annotations

import math
from collections import Counter
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd


ENTRY_TIMING_RESIM_VERSION = "swing-entry-timing-resimulation-2026-10-v23.20"

POLICY_FULL_DEFEND_NEXT_OPEN = "FULL_DEFEND_NEXT_OPEN"
POLICY_ADAPTIVE_DEFEND_OR_FAST_RECLAIM = "ADAPTIVE_DEFEND_OR_FAST_RECLAIM"
POLICY_FULL_DEFEND_NEXT_HOLD = "FULL_DEFEND_NEXT_HOLD"
POLICY_DEFEND_OR_FAST_RECLAIM = "DEFEND_OR_FAST_RECLAIM"
POLICY_CONFIRMED_RETEST_1H = "CONFIRMED_RETEST_1H"
POLICY_CONFIRMED_RETEST_4H = "CONFIRMED_RETEST_4H"
POLICIES = (
    POLICY_CONFIRMED_RETEST_1H,
    POLICY_CONFIRMED_RETEST_4H,
    POLICY_FULL_DEFEND_NEXT_OPEN,
    POLICY_ADAPTIVE_DEFEND_OR_FAST_RECLAIM,
    POLICY_FULL_DEFEND_NEXT_HOLD,
    POLICY_DEFEND_OR_FAST_RECLAIM,
)

RETEST_POLICY_BARS = {
    POLICY_CONFIRMED_RETEST_1H: 1,
    POLICY_CONFIRMED_RETEST_4H: 4,
}

COMPLETED_STATUSES = {
    "TARGET_HIT",
    "STOPPED_OUT",
    "HOLD_TIMEOUT",
    "HOLDING_TIMEOUT",
    "TP1_PROFIT_LOCKED",
    "TP2_PROFIT_RUN",
    "PROTECTION_STOP",
    "TP_TIMEOUT_CLOSE",
    "TP2_TIMEOUT_CLOSE",
    "BREAK_EVEN",
    "BREAKOUT_FAILED",
    "STAGNANT_EXIT",
}


def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _time(value: Any) -> Optional[pd.Timestamp]:
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed)


def _zone(record: Mapping[str, Any]) -> Optional[Tuple[float, float]]:
    values = record.get("entry_zone")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        return None
    if len(values) < 2:
        return None
    first = _finite(values[0])
    second = _finite(values[1])
    if first is None or second is None:
        return None
    low, high = sorted((first, second))
    if low <= 0 or high <= low:
        return None
    return low, high


def _close_state(action: str, close: float, zone_low: float, zone_high: float) -> str:
    side = str(action or "").upper()
    if side == "LONG":
        if close >= zone_high:
            return "FULL_DEFEND"
        if close >= zone_low:
            return "INSIDE_ZONE"
        return "ADVERSE_SIDE"
    if side == "SHORT":
        if close <= zone_low:
            return "FULL_DEFEND"
        if close <= zone_high:
            return "INSIDE_ZONE"
        return "ADVERSE_SIDE"
    return "UNKNOWN"


def _bar_close(row: pd.Series) -> Optional[float]:
    close = _finite(row.get("close"))
    if close is None or close <= 0:
        return None
    return close


def _gross_rr(action: str, entry: float, stop: float, target: float) -> float:
    risk = abs(entry - stop)
    if risk <= 1e-12:
        return 0.0
    reward = target - entry if action == "LONG" else entry - target
    return max(float(reward) / risk, 0.0) if reward > 0 else 0.0


def _cost_r_proxy(record: Mapping[str, Any]) -> float:
    cost = _finite(record.get("estimated_cost_usd")) or 0.0
    risk_usd = _finite(record.get("risk_budget_usd")) or 0.0
    if risk_usd <= 0:
        return 0.0
    return max(cost / risk_usd, 0.0)


def _rr_recheck(
    record: Mapping[str, Any],
    *,
    action: str,
    entry: float,
    stop: float,
    minimum_net_rr: float,
    minimum_tp1_net_rr: float,
) -> Dict[str, Any]:
    raw_targets = record.get("take_profit_targets") or []
    targets = [
        value
        for value in (_finite(item) for item in raw_targets)
        if value is not None and value > 0
    ]

    # Planner execution-target contract:
    # [0] fixed +1R management trigger; [1:] real S/R objectives.
    structural_targets = targets[1:] if len(targets) > 1 else []
    if not structural_targets:
        return {
            "pass": False,
            "reason": "NO_STRUCTURAL_TARGET",
            "cost_r_proxy": _cost_r_proxy(record),
            "target_rr": [],
        }

    cost_r = _cost_r_proxy(record)
    records: List[Dict[str, Any]] = []
    for target in structural_targets:
        gross = _gross_rr(action, entry, stop, target)
        if gross <= 0:
            continue
        records.append({
            "target": float(target),
            "gross_rr": float(gross),
            "net_rr_proxy": max(float(gross) - cost_r, 0.0),
        })

    records.sort(key=lambda item: abs(float(item["target"]) - entry))
    first_two = records[:2]
    if not first_two:
        return {
            "pass": False,
            "reason": "NO_PROFIT_SIDE_STRUCTURAL_TARGET",
            "cost_r_proxy": cost_r,
            "target_rr": records,
        }

    tp1_pass = bool(first_two[0]["net_rr_proxy"] + 1e-12 >= minimum_tp1_net_rr)
    strategic_pass = any(
        item["net_rr_proxy"] + 1e-12 >= minimum_net_rr
        for item in first_two
    )

    if not tp1_pass:
        reason = "INSUFFICIENT_TP1_SPACE_AFTER_DELAY"
    elif not strategic_pass:
        reason = "INSUFFICIENT_STRATEGIC_RR_AFTER_DELAY"
    else:
        reason = "PASS"

    return {
        "pass": bool(tp1_pass and strategic_pass),
        "reason": reason,
        "cost_r_proxy": cost_r,
        "target_rr": records,
        "nearest_structural_net_rr_proxy": float(first_two[0]["net_rr_proxy"]),
        "best_first_two_net_rr_proxy": float(max(item["net_rr_proxy"] for item in first_two)),
    }


def _policy_trigger(
    policy: str,
    fill_state: str,
    next_state: str,
) -> Tuple[bool, str, int]:
    """Return (accepted, trigger_type, trigger_bar_offset).

    Offset 0 means the trigger becomes known when the original touch/fill 1H
    bar closes, so causal execution is the immediately following 1H open.
    Offset 1 means one additional 1H close is required before execution.
    """

    if policy in RETEST_POLICY_BARS:
        if fill_state == "FULL_DEFEND":
            return True, "IMMEDIATE_DEFEND", 0
        if fill_state == "ADVERSE_SIDE" and next_state == "FULL_DEFEND":
            return True, "FAST_RECLAIM", 1
        return False, "TIMING_REJECT", 0

    if policy == POLICY_FULL_DEFEND_NEXT_OPEN:
        accepted = fill_state == "FULL_DEFEND"
        return accepted, "IMMEDIATE_DEFEND" if accepted else "TIMING_REJECT", 0

    if policy == POLICY_ADAPTIVE_DEFEND_OR_FAST_RECLAIM:
        if fill_state == "FULL_DEFEND":
            return True, "IMMEDIATE_DEFEND", 0
        if fill_state == "ADVERSE_SIDE" and next_state == "FULL_DEFEND":
            return True, "FAST_RECLAIM", 1
        return False, "TIMING_REJECT", 0

    if policy == POLICY_FULL_DEFEND_NEXT_HOLD:
        accepted = bool(
            fill_state == "FULL_DEFEND"
            and next_state in {"FULL_DEFEND", "INSIDE_ZONE"}
        )
        return accepted, "DEFEND_HOLD" if accepted else "TIMING_REJECT", 1

    if policy == POLICY_DEFEND_OR_FAST_RECLAIM:
        if (
            fill_state == "FULL_DEFEND"
            and next_state in {"FULL_DEFEND", "INSIDE_ZONE"}
        ):
            return True, "DEFEND_HOLD", 1
        if fill_state == "ADVERSE_SIDE" and next_state == "FULL_DEFEND":
            return True, "FAST_RECLAIM", 1
        return False, "TIMING_REJECT", 1

    raise ValueError(f"Unknown timing policy: {policy}")


def _execution_future(
    data: pd.DataFrame,
    *,
    trigger_time: pd.Timestamp,
    max_bars: int,
    bars_per_signal: int,
    execution_timeframe: str,
) -> pd.DataFrame:
    future = (
        data.loc[data["_close_time"] > trigger_time]
        .head(max(int(max_bars), 1))
        .copy()
        .reset_index(drop=True)
    )
    if future.empty:
        return future
    future["source_open_time"] = future["datetime"]
    future["datetime"] = future["_close_time"]
    future.attrs["bars_per_signal_bar"] = max(int(bars_per_signal), 1)
    future.attrs["execution_timeframe"] = str(execution_timeframe)
    return future


def _proxy_plan(
    record: Mapping[str, Any],
    *,
    trigger_time: pd.Timestamp,
    order_type: str = "MARKET",
    entry_mode: str = "SR_DELAYED_DEFENCE_RESEARCH",
) -> Any:
    action = str(record.get("recommendation_action") or record.get("action") or "").upper()
    zone = list(record.get("entry_zone") or [])
    targets = list(record.get("take_profit_targets") or [])
    stop = _finite(record.get("stop_loss"))
    entry = _finite(record.get("entry_target"))
    structural_invalidation = _finite(record.get("structural_invalidation"))

    inner = SimpleNamespace(
        action=action,
        strategy_style="SWING",
        order_type=str(order_type).upper(),
        entry_zone=zone,
        entry_target=entry,
        entry_mode=str(entry_mode),
        stop_loss=stop,
        take_profit_targets=targets,
        # Preserve current official evaluator semantics.  The v23.16 planner
        # carries STRUCTURAL_INVALIDATION in a string form that the evaluator's
        # typed break-rule parser does not activate, so the shadow must not
        # silently introduce a new close-based invalidation rule.
        break_level=None,
        confirm_bars=None,
        invalidation_condition="",
        structure_event_id=None,
        structure_event_type="SR_DELAYED_DEFENCE_RESEARCH",
        same_bar_policy="CONSERVATIVE_WITH_AMBIGUITY_FLAG",
    )

    risk_budget = _finite(record.get("risk_budget_usd")) or 1.0
    estimated_cost = _finite(record.get("estimated_cost_usd")) or 0.0
    risk_metrics = SimpleNamespace(
        actual_stop_risk_usd=risk_budget,
        risk_budget_usd=risk_budget,
        estimated_cost_usd=estimated_cost,
    )

    return SimpleNamespace(
        timestamp=trigger_time.isoformat(),
        candidate_id=record.get("candidate_id"),
        plan=inner,
        risk_metrics=risk_metrics,
    )


def _first_limit_retest_index(
    future: pd.DataFrame,
    *,
    action: str,
    entry: float,
    max_wait_bars: int,
) -> Optional[int]:
    """Return the first post-confirmation bar that causally retests entry.

    The order becomes active only after the confirmation close.  The original
    passive entry price is then restored as a resting LIMIT.  A LONG retest is
    observed when low <= entry; a SHORT retest when high >= entry.
    """

    window = future.head(max(int(max_wait_bars), 1))
    for index, row in window.iterrows():
        low = _finite(row.get("low"))
        high = _finite(row.get("high"))
        if low is None or high is None:
            continue
        if action == "LONG" and low <= entry:
            return int(index)
        if action == "SHORT" and high >= entry:
            return int(index)
    return None


def _policy_summary(records: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    rows = list(records)
    completed = [
        item for item in rows
        if str(item.get("shadow_status") or "").upper() in COMPLETED_STATUSES
    ]
    wins = [item for item in completed if (_finite(item.get("shadow_r")) or 0.0) > 1e-12]
    losses = [item for item in completed if (_finite(item.get("shadow_r")) or 0.0) < -1e-12]
    flats = [item for item in completed if abs(_finite(item.get("shadow_r")) or 0.0) <= 1e-12]
    gross_profit = sum(max(_finite(item.get("shadow_r")) or 0.0, 0.0) for item in completed)
    gross_loss = abs(sum(min(_finite(item.get("shadow_r")) or 0.0, 0.0) for item in completed))
    total_r = sum(_finite(item.get("shadow_r")) or 0.0 for item in completed)
    admission = Counter(str(item.get("admission") or "UNKNOWN") for item in rows)
    trigger_types = Counter(
        str(item.get("trigger_type"))
        for item in rows
        if item.get("trigger_type") not in (None, "", "TIMING_REJECT")
    )
    trigger_offsets = Counter(
        str(item.get("trigger_bar_offset"))
        for item in rows
        if item.get("admission") != "TIMING_REJECT"
    )
    slippages = [
        value
        for value in (_finite(item.get("entry_slippage_original_r")) for item in rows)
        if value is not None
    ]
    executed_slippages = [
        value
        for value in (
            _finite(item.get("entry_slippage_original_r"))
            for item in rows
            if item.get("admission") == "EXECUTED"
        )
        if value is not None
    ]

    decided = len(wins) + len(losses)
    avg_win = sum(_finite(item.get("shadow_r")) or 0.0 for item in wins) / len(wins) if wins else None
    avg_loss = sum(_finite(item.get("shadow_r")) or 0.0 for item in losses) / len(losses) if losses else None

    return {
        "input_official_filled": len(rows),
        "timing_triggered": sum(item.get("admission") != "TIMING_REJECT" for item in rows),
        "rr_passed": sum(item.get("admission") == "EXECUTED" for item in rows),
        "completed": len(completed),
        "wins": len(wins),
        "losses": len(losses),
        "flats": len(flats),
        "win_rate_pct": round(100.0 * len(wins) / decided, 4) if decided else None,
        "profit_factor_r": round(gross_profit / gross_loss, 6) if gross_loss > 1e-12 else None,
        "total_r": round(total_r, 6),
        "average_r": round(total_r / len(completed), 6) if completed else None,
        "average_win_r": round(avg_win, 6) if avg_win is not None else None,
        "average_loss_r": round(avg_loss, 6) if avg_loss is not None else None,
        "admission_counts": dict(admission),
        "trigger_type_counts": dict(trigger_types),
        "trigger_bar_offset_counts": dict(trigger_offsets),
        "average_entry_slippage_original_r": (
            round(sum(slippages) / len(slippages), 6) if slippages else None
        ),
        "median_entry_slippage_original_r": (
            round(float(pd.Series(slippages).median()), 6) if slippages else None
        ),
        "average_executed_entry_slippage_original_r": (
            round(sum(executed_slippages) / len(executed_slippages), 6)
            if executed_slippages else None
        ),
        "retest_filled": sum(item.get("retest_fill_bar_offset") is not None for item in rows),
        "retest_fill_bar_offset_counts": dict(Counter(
            str(item.get("retest_fill_bar_offset"))
            for item in rows
            if item.get("retest_fill_bar_offset") is not None
        )),
        "execution_model_counts": dict(Counter(
            str(item.get("execution_model") or "UNKNOWN")
            for item in rows
            if item.get("admission") != "TIMING_REJECT"
        )),
    }


def _summary_by_year(records: Iterable[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for item in records:
        year = str(item.get("trigger_year") or item.get("fill_year") or "UNKNOWN")
        grouped.setdefault(year, []).append(item)
    return {year: _policy_summary(values) for year, values in sorted(grouped.items())}


def build_entry_timing_resimulation(
    execution_records: Iterable[Mapping[str, Any]],
    execution_df: pd.DataFrame,
    *,
    evaluator: Any,
    bars_per_signal: int,
    execution_timeframe: str,
    max_future_bars: int,
    minimum_net_rr: float,
    minimum_tp1_net_rr: float = 1.0,
    policies: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Resimulate causal timing alternatives without mutating official results.

    v23.20 adds confirmed-retest LIMIT paths that restore the original entry
    only after defence/reclaim is known.  Legacy delayed-MARKET paths remain as
    controls.
    """

    if execution_df is None or execution_df.empty:
        return {
            "version": ENTRY_TIMING_RESIM_VERSION,
            "summary": {"eligible_trade_count": 0, "reason": "NO_EXECUTION_DATA"},
            "policies": {},
            "records": {},
        }
    if "datetime" not in execution_df.columns or "close_time" not in execution_df.columns:
        return {
            "version": ENTRY_TIMING_RESIM_VERSION,
            "summary": {"eligible_trade_count": 0, "reason": "MISSING_EXECUTION_TIME_COLUMNS"},
            "policies": {},
            "records": {},
        }

    selected_policies = tuple(policies or POLICIES)
    unknown_policies = [item for item in selected_policies if item not in POLICIES]
    if unknown_policies:
        raise ValueError(f"Unknown timing policies: {unknown_policies}")

    data = execution_df.copy()
    data["_close_time"] = pd.to_datetime(data["close_time"], errors="coerce", utc=True)
    data["datetime"] = pd.to_datetime(data["datetime"], errors="coerce", utc=True)
    data = (
        data.dropna(subset=["_close_time", "datetime"])
        .sort_values("_close_time", kind="stable")
        .reset_index(drop=True)
    )
    index_by_close = {pd.Timestamp(value): idx for idx, value in enumerate(data["_close_time"])}

    eligible: List[Mapping[str, Any]] = []
    base_skip = Counter()
    for record in execution_records:
        fill_time = _time(record.get("fill_time"))
        if fill_time is None:
            base_skip["NO_FILL_TIME"] += 1
            continue
        if index_by_close.get(fill_time) is None:
            base_skip["FILL_CLOSE_TIME_NOT_FOUND"] += 1
            continue
        if _zone(record) is None:
            base_skip["INVALID_ENTRY_ZONE"] += 1
            continue
        action = str(record.get("recommendation_action") or record.get("action") or "").upper()
        if action not in {"LONG", "SHORT"}:
            base_skip["INVALID_ACTION"] += 1
            continue
        eligible.append(record)

    policy_records: Dict[str, List[Dict[str, Any]]] = {policy: [] for policy in selected_policies}

    for record in eligible:
        fill_time = _time(record.get("fill_time"))
        assert fill_time is not None
        fill_idx = index_by_close[fill_time]
        action = str(record.get("recommendation_action") or record.get("action") or "").upper()
        zone_low, zone_high = _zone(record) or (0.0, 0.0)
        stop = _finite(record.get("stop_loss"))
        original_entry = _finite(record.get("entry_target")) or _finite(record.get("fill_price"))

        fill_close = _bar_close(data.iloc[fill_idx])
        next_close = _bar_close(data.iloc[fill_idx + 1]) if fill_idx + 1 < len(data) else None
        fill_state = (
            _close_state(action, fill_close, zone_low, zone_high)
            if fill_close is not None else "UNKNOWN"
        )
        next_state = (
            _close_state(action, next_close, zone_low, zone_high)
            if next_close is not None else "UNKNOWN"
        )

        for policy in selected_policies:
            accepted, trigger_type, trigger_offset = _policy_trigger(
                policy, fill_state, next_state
            )
            base: Dict[str, Any] = {
                "candidate_id": record.get("candidate_id"),
                "original_fill_time": fill_time.isoformat(),
                "fill_year": str(fill_time.year),
                "action": action,
                "policy": policy,
                "original_status": str(record.get("status") or ""),
                "original_r": _finite(record.get("r_multiple")) or 0.0,
                "original_entry": original_entry,
                "stop_loss": stop,
                "fill_close_state": fill_state,
                "next_close_state": next_state,
                "trigger_type": trigger_type,
                "trigger_bar_offset": int(trigger_offset),
                "trigger_time": None,
                "trigger_year": str(fill_time.year),
                "shadow_entry": None,
                "entry_slippage_original_r": None,
                "rr_recheck": None,
                "admission": "TIMING_REJECT",
                "shadow_status": None,
                "shadow_r": None,
                "shadow_fill_time": None,
                "shadow_exit_time": None,
                "shadow_mfe_r": None,
                "shadow_mae_r": None,
                "shadow_same_bar_ambiguous": None,
                "execution_model": (
                    "CONFIRMED_RETEST_LIMIT" if policy in RETEST_POLICY_BARS
                    else "DELAYED_MARKET_CHASE"
                ),
                "retest_wait_limit_bars": RETEST_POLICY_BARS.get(policy),
                "retest_fill_bar_offset": None,
            }

            if not accepted:
                policy_records[policy].append(base)
                continue

            trigger_idx = fill_idx + int(trigger_offset)
            if trigger_idx >= len(data):
                base["admission"] = "NO_TRIGGER_BAR"
                policy_records[policy].append(base)
                continue

            trigger_time = pd.Timestamp(data.iloc[trigger_idx]["_close_time"])
            base["trigger_time"] = trigger_time.isoformat()
            base["trigger_year"] = str(trigger_time.year)

            future = _execution_future(
                data,
                trigger_time=trigger_time,
                max_bars=max_future_bars,
                bars_per_signal=bars_per_signal,
                execution_timeframe=execution_timeframe,
            )
            if future.empty:
                base["admission"] = "NO_POST_TRIGGER_DATA"
                policy_records[policy].append(base)
                continue

            if policy in RETEST_POLICY_BARS:
                if original_entry is None or original_entry <= 0 or stop is None or stop <= 0:
                    base["admission"] = "INVALID_ORIGINAL_ENTRY_OR_STOP"
                    policy_records[policy].append(base)
                    continue
                if (action == "LONG" and stop >= original_entry) or (action == "SHORT" and stop <= original_entry):
                    base["admission"] = "STOP_INVALID_AT_ORIGINAL_ENTRY"
                    base["shadow_entry"] = original_entry
                    policy_records[policy].append(base)
                    continue

                retest_idx = _first_limit_retest_index(
                    future,
                    action=action,
                    entry=float(original_entry),
                    max_wait_bars=int(RETEST_POLICY_BARS[policy]),
                )
                if retest_idx is None:
                    base["admission"] = "CONFIRMED_RETEST_UNFILLED"
                    policy_records[policy].append(base)
                    continue

                base["retest_fill_bar_offset"] = int(retest_idx)
                base["shadow_entry"] = float(original_entry)
                base["entry_slippage_original_r"] = 0.0
                base["rr_recheck"] = {
                    "pass": True,
                    "reason": "ORIGINAL_ENTRY_GEOMETRY_PRESERVED",
                }

                # Start evaluator on the first actual retest bar.  The LIMIT
                # order became active after trigger_time, so all bars supplied
                # here remain strictly causal.  Using the original entry price
                # preserves the official stop/target/RR geometry exactly.
                execution_future = future.iloc[int(retest_idx):].copy().reset_index(drop=True)
                proxy = _proxy_plan(
                    record,
                    trigger_time=trigger_time,
                    order_type="LIMIT",
                    entry_mode="SR_CONFIRMED_RETEST_LIMIT_RESEARCH",
                )
                result = evaluator.evaluate(proxy, execution_future)
            else:
                shadow_entry = _finite(future.iloc[0].get("open"))
                if shadow_entry is None or shadow_entry <= 0 or stop is None or stop <= 0:
                    base["admission"] = "INVALID_DELAYED_ENTRY_OR_STOP"
                    policy_records[policy].append(base)
                    continue
                if (action == "LONG" and stop >= shadow_entry) or (action == "SHORT" and stop <= shadow_entry):
                    base["admission"] = "STOP_INVALID_AT_DELAYED_ENTRY"
                    base["shadow_entry"] = shadow_entry
                    policy_records[policy].append(base)
                    continue

                base["shadow_entry"] = shadow_entry
                if original_entry is not None:
                    original_risk = abs(original_entry - stop)
                    if original_risk > 1e-12:
                        direction = 1.0 if action == "LONG" else -1.0
                        base["entry_slippage_original_r"] = round(
                            direction * (shadow_entry - original_entry) / original_risk,
                            6,
                        )

                rr = _rr_recheck(
                    record,
                    action=action,
                    entry=shadow_entry,
                    stop=stop,
                    minimum_net_rr=float(minimum_net_rr),
                    minimum_tp1_net_rr=float(minimum_tp1_net_rr),
                )
                base["rr_recheck"] = rr
                if not bool(rr.get("pass")):
                    base["admission"] = str(rr.get("reason") or "RR_REJECT")
                    policy_records[policy].append(base)
                    continue

                proxy = _proxy_plan(record, trigger_time=trigger_time)
                result = evaluator.evaluate(proxy, future)
            base["admission"] = "EXECUTED"
            base["shadow_status"] = str(result.get("status") or "")
            base["shadow_r"] = _finite(result.get("r_multiple")) or 0.0
            base["shadow_fill_time"] = result.get("fill_time")
            base["shadow_exit_time"] = result.get("exit_time")
            base["shadow_mfe_r"] = _finite(result.get("mfe_r")) or 0.0
            base["shadow_mae_r"] = _finite(result.get("mae_r")) or 0.0
            base["shadow_same_bar_ambiguous"] = bool(result.get("same_bar_ambiguous"))
            policy_records[policy].append(base)

    policies: Dict[str, Dict[str, Any]] = {}
    for policy, records in policy_records.items():
        values = _policy_summary(records)
        values["by_year"] = _summary_by_year(records)
        policies[policy] = values

    baseline_completed = [
        item for item in eligible
        if str(item.get("status") or "").upper() in COMPLETED_STATUSES
    ]
    baseline_wins = sum((_finite(item.get("r_multiple")) or 0.0) > 1e-12 for item in baseline_completed)
    baseline_losses = sum((_finite(item.get("r_multiple")) or 0.0) < -1e-12 for item in baseline_completed)
    baseline_total_r = sum(_finite(item.get("r_multiple")) or 0.0 for item in baseline_completed)

    summary = {
        "input_execution_record_count": len(list(execution_records)) if isinstance(execution_records, Sequence) else None,
        "eligible_official_filled_count": len(eligible),
        "base_skip_reason_counts": dict(base_skip),
        "baseline_completed": len(baseline_completed),
        "baseline_winners": baseline_wins,
        "baseline_losses": baseline_losses,
        "baseline_win_rate_pct": round(100.0 * baseline_wins / (baseline_wins + baseline_losses), 4)
        if baseline_wins + baseline_losses else None,
        "baseline_total_r": round(baseline_total_r, 6),
        "execution_contract": (
            "policy-specific trigger latency: immediate-defend is known at the original touch-bar close; "
            "fast-reclaim may require one additional 1H close; chase policies enter next open, while confirmed-"
            "retest policies activate the original LIMIT only after confirmation and wait 1H or one 4H window"
        ),
        "rr_contract": (
            "original structural stop/targets preserved. MARKET-chase policies recheck delayed-entry RR; "
            "confirmed-retest LIMIT policies preserve the original entry price and therefore the original RR geometry"
        ),
        "research_limitation": (
            "RecommendationEngine market facts/targets are not rebuilt at trigger time; this is an execution-level "
            "counterfactual using the original structural plan."
        ),
    }

    return {
        "version": ENTRY_TIMING_RESIM_VERSION,
        "summary": summary,
        "policies": policies,
        "records": policy_records,
    }


__all__ = [
    "ENTRY_TIMING_RESIM_VERSION",
    "POLICY_FULL_DEFEND_NEXT_OPEN",
    "POLICY_ADAPTIVE_DEFEND_OR_FAST_RECLAIM",
    "POLICY_FULL_DEFEND_NEXT_HOLD",
    "POLICY_DEFEND_OR_FAST_RECLAIM",
    "POLICY_CONFIRMED_RETEST_1H",
    "POLICY_CONFIRMED_RETEST_4H",
    "build_entry_timing_resimulation",
]
