"""Truth-first price-path autopsy for Swing S/R stop-outs.

This module is diagnostics only. It does not classify trend, quality, liquidity,
confluence, or a setup's probability of success. It reconstructs observable
price behaviour around the exact entry zone of a completed STOPPED_OUT trade.

v23.14 fixes a v23.13 diagnostic bug: candidate.created_at is the lifecycle
creation time, not the time the selected S/R level came into existence. Using it
as the start of history erased nearly all pre-decision price action whenever a
candidate was born at the decision bar. v23.14 therefore reconstructs the exact
zone's history directly from closed 4H candles before decision_time.

v23.15 additionally separates fill-bar ambiguity from resolved stop-outs and
transports the exact S/R role contract used by the live candidate.  A 1H bar
that contains both LIMIT fill and initial stop has unknown intrabar ordering;
it remains a conservative -1R in official performance, but is not treated as a
clean structural-failure sample.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional

import pandas as pd

AUTOPSY_VERSION = "swing-sr-failure-autopsy-2026-10-v23.15"


def _finite(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _timestamp(value: Any) -> Optional[pd.Timestamp]:
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed).tz_convert(None)


def _distribution(values: Iterable[Any]) -> Dict[str, Any]:
    clean = [float(value) for raw in values if (value := _finite(raw)) is not None]
    if not clean:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    return {
        "count": len(clean),
        "min": round(min(clean), 6),
        "median": round(statistics.median(clean), 6),
        "mean": round(statistics.fmean(clean), 6),
        "max": round(max(clean), 6),
    }


def _prepared_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    result = frame.copy()
    time_column = "close_time" if "close_time" in result.columns else "datetime"
    required = {time_column, "open", "high", "low", "close"}
    if not required.issubset(result.columns):
        return pd.DataFrame()
    result["_autopsy_time"] = pd.to_datetime(
        result[time_column], errors="coerce", utc=True
    ).dt.tz_convert(None)
    for column in ("open", "high", "low", "close"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return (
        result.dropna(subset=["_autopsy_time", "open", "high", "low", "close"])
        .sort_values("_autopsy_time", kind="stable")
        .drop_duplicates(subset=["_autopsy_time"], keep="last")
        .reset_index(drop=True)
    )


def _touch_episodes(frame: pd.DataFrame, *, zone_low: float, zone_high: float) -> List[tuple[int, int]]:
    if frame.empty:
        return []
    touched = ((frame["low"] <= zone_high) & (frame["high"] >= zone_low)).tolist()
    episodes: List[tuple[int, int]] = []
    start: Optional[int] = None
    for index, is_touch in enumerate(touched):
        if is_touch and start is None:
            start = index
        elif not is_touch and start is not None:
            episodes.append((start, index - 1))
            start = None
    if start is not None:
        episodes.append((start, len(touched) - 1))
    return episodes


def _episode_reactions(
    frame: pd.DataFrame,
    episodes: List[tuple[int, int]],
    *,
    direction: str,
    zone_low: float,
    zone_high: float,
    risk: float,
    reaction_bars: int,
) -> List[Dict[str, Any]]:
    """Describe actual prior interactions with this exact price zone.

    Role is inferred only from the close immediately before the touch:
    ABOVE_ZONE -> support-style approach; BELOW_ZONE -> resistance-style
    approach; otherwise MIXED. No learned/semantic classifier is involved.
    """
    rows: List[Dict[str, Any]] = []
    if frame.empty or risk <= 0:
        return rows

    expected_role = "SUPPORT" if direction == "LONG" else "RESISTANCE"
    horizon = max(1, int(reaction_bars))

    for start, end in episodes:
        previous_close = float(frame.iloc[start - 1]["close"]) if start > 0 else None
        if previous_close is None:
            role = "UNKNOWN"
        elif previous_close > zone_high:
            role = "SUPPORT"
        elif previous_close < zone_low:
            role = "RESISTANCE"
        else:
            role = "MIXED"

        reaction_end = min(len(frame) - 1, end + horizon)
        window = frame.iloc[end : reaction_end + 1]
        if window.empty:
            continue

        invalidated = False
        effective = window
        if role == "SUPPORT":
            invalid_positions = [
                pos for pos, value in enumerate((window["close"] < zone_low).tolist()) if bool(value)
            ]
            if invalid_positions:
                invalidated = True
                cut = invalid_positions[0]
                effective = window.iloc[:cut]
            reaction_r = (
                max(float(effective["high"].max()) - zone_high, 0.0) / risk
                if not effective.empty else 0.0
            )
        elif role == "RESISTANCE":
            invalid_positions = [
                pos for pos, value in enumerate((window["close"] > zone_high).tolist()) if bool(value)
            ]
            if invalid_positions:
                invalidated = True
                cut = invalid_positions[0]
                effective = window.iloc[:cut]
            reaction_r = (
                max(zone_low - float(effective["low"].min()), 0.0) / risk
                if not effective.empty else 0.0
            )
        else:
            up = max(float(effective["high"].max()) - zone_high, 0.0) / risk
            down = max(zone_low - float(effective["low"].min()), 0.0) / risk
            reaction_r = max(up, down)

        rows.append({
            "start_time": frame.iloc[start]["_autopsy_time"].isoformat(),
            "end_time": frame.iloc[end]["_autopsy_time"].isoformat(),
            "bars_in_zone": int(end - start + 1),
            "approach_role": role,
            "matches_trade_role": bool(role == expected_role),
            "reaction_r": round(float(reaction_r), 6),
            "invalidated_within_reaction_window": bool(invalidated),
        })
    return rows


def _approach_path(
    frame: pd.DataFrame,
    *,
    direction: str,
    zone_low: float,
    zone_high: float,
    risk: float,
    bars: int,
) -> Dict[str, Any]:
    if frame.empty or risk <= 0:
        return {
            "bars": 0,
            "close_distance_r": [],
            "toward_zone_steps": 0,
            "closer_distance_steps": 0,
            "zone_touch_bars": 0,
            "zone_close_bars": 0,
            "near_zone_close_bars_0_5r": 0,
        }

    sample = frame.tail(max(2, int(bars))).copy()
    closes = [float(x) for x in sample["close"]]
    if direction == "LONG":
        distances = [(close - zone_high) / risk for close in closes]
    else:
        distances = [(zone_low - close) / risk for close in closes]

    # Smaller absolute positive distance means price is pressing toward the
    # level from the expected side. Once price is through the zone, signed
    # distance becomes negative; that fact is preserved rather than re-labeled.
    closer_steps = sum(current < previous for previous, current in zip(distances, distances[1:]))
    toward_steps = closer_steps
    zone_touch = (sample["low"] <= zone_high) & (sample["high"] >= zone_low)
    zone_close = (sample["close"] >= zone_low) & (sample["close"] <= zone_high)
    near_zone = [abs(distance) <= 0.5 for distance in distances]

    return {
        "bars": int(len(sample)),
        "first_time": sample.iloc[0]["_autopsy_time"].isoformat(),
        "last_time": sample.iloc[-1]["_autopsy_time"].isoformat(),
        "close_distance_r": [round(float(x), 6) for x in distances],
        "toward_zone_steps": int(toward_steps),
        "closer_distance_steps": int(closer_steps),
        "zone_touch_bars": int(zone_touch.sum()),
        "zone_close_bars": int(zone_close.sum()),
        "near_zone_close_bars_0_5r": int(sum(near_zone)),
    }


def _prefill_path(
    execution: pd.DataFrame,
    *,
    decision_time: pd.Timestamp,
    fill_time: Optional[pd.Timestamp],
    direction: str,
    zone_low: float,
    zone_high: float,
    risk: float,
    bars: int,
) -> Dict[str, Any]:
    if fill_time is None or execution.empty:
        return {"bars": 0}
    sample = execution.loc[
        (execution["_autopsy_time"] > decision_time)
        & (execution["_autopsy_time"] < fill_time)
    ].copy()
    return _approach_path(
        sample,
        direction=direction,
        zone_low=zone_low,
        zone_high=zone_high,
        risk=risk,
        bars=bars,
    )


def _hours_between(start: pd.Timestamp, end: Optional[pd.Timestamp]) -> Optional[float]:
    if end is None:
        return None
    return round(float((end - start).total_seconds() / 3600.0), 6)


def _stop_bar_anatomy(
    execution: pd.DataFrame,
    *,
    exit_time: pd.Timestamp,
    direction: str,
    zone_low: float,
    zone_high: float,
    entry: float,
    stop: float,
    risk: float,
) -> Dict[str, Any]:
    if execution.empty or risk <= 0:
        return {}
    exact = execution.loc[execution["_autopsy_time"] == exit_time]
    if exact.empty:
        return {}
    bar = exact.iloc[-1]
    o, h, l, c = (float(bar[key]) for key in ("open", "high", "low", "close"))
    if direction == "LONG":
        if c >= zone_high:
            close_state = "FULL_RECLAIM"
        elif c >= zone_low:
            close_state = "INSIDE_ZONE"
        else:
            close_state = "ADVERSE_SIDE"
        stop_overshoot_r = max(stop - l, 0.0) / risk
        favorable_range_r = max(h - entry, 0.0) / risk
        adverse_range_r = max(entry - l, 0.0) / risk
    else:
        if c <= zone_low:
            close_state = "FULL_RECLAIM"
        elif c <= zone_high:
            close_state = "INSIDE_ZONE"
        else:
            close_state = "ADVERSE_SIDE"
        stop_overshoot_r = max(h - stop, 0.0) / risk
        favorable_range_r = max(entry - l, 0.0) / risk
        adverse_range_r = max(h - entry, 0.0) / risk

    return {
        "time": exit_time.isoformat(),
        "open": round(o, 8),
        "high": round(h, 8),
        "low": round(l, 8),
        "close": round(c, 8),
        "close_state_vs_zone": close_state,
        "stop_overshoot_r": round(float(stop_overshoot_r), 6),
        "bar_range_favorable_r": round(float(favorable_range_r), 6),
        "bar_range_adverse_r": round(float(adverse_range_r), 6),
    }


def _post_stop_path(
    frame: pd.DataFrame,
    *,
    exit_time: pd.Timestamp,
    direction: str,
    zone_low: float,
    zone_high: float,
    entry: float,
    risk: float,
    hours: int,
) -> Dict[str, Any]:
    if frame.empty or risk <= 0:
        return {}
    end_time = exit_time + pd.Timedelta(hours=max(1, int(hours)))
    available = frame.loc[frame["_autopsy_time"] > exit_time].copy()
    coverage_hours = (
        max(0.0, min(float((available.iloc[-1]["_autopsy_time"] - exit_time).total_seconds() / 3600.0), float(hours)))
        if not available.empty else 0.0
    )
    sample = available.loc[available["_autopsy_time"] <= end_time].copy()
    if sample.empty:
        return {"bars": 0, "window_hours": int(hours), "coverage_hours": round(float(coverage_hours), 6), "window_complete": False}

    if direction == "LONG":
        inside_or_better = sample["close"] >= zone_low
        full_reclaim = sample["close"] >= zone_high
        adverse_close = sample["close"] < zone_low
        best_trade_r = (float(sample["high"].max()) - entry) / risk
        worst_trade_r = (float(sample["low"].min()) - entry) / risk
    else:
        inside_or_better = sample["close"] <= zone_high
        full_reclaim = sample["close"] <= zone_low
        adverse_close = sample["close"] > zone_high
        best_trade_r = (entry - float(sample["low"].min())) / risk
        worst_trade_r = (entry - float(sample["high"].max())) / risk

    first_inside = None
    first_full = None
    inside_indices = sample.index[inside_or_better]
    full_indices = sample.index[full_reclaim]
    if len(inside_indices):
        first_inside = pd.Timestamp(sample.loc[inside_indices[0], "_autopsy_time"])
    if len(full_indices):
        first_full = pd.Timestamp(sample.loc[full_indices[0], "_autopsy_time"])

    max_consecutive_adverse = 0
    running = 0
    for value in adverse_close.tolist():
        if bool(value):
            running += 1
            max_consecutive_adverse = max(max_consecutive_adverse, running)
        else:
            running = 0

    full_reclaim_hours = _hours_between(exit_time, first_full)
    inside_hours = _hours_between(exit_time, first_inside)
    return {
        "bars": int(len(sample)),
        "window_hours": int(hours),
        "coverage_hours": round(float(coverage_hours), 6),
        "window_complete": bool(coverage_hours + 1e-9 >= float(hours)),
        "first_close_back_inside_zone_hours": inside_hours,
        "first_full_zone_reclaim_hours": full_reclaim_hours,
        "full_reclaim_within_3h": bool(full_reclaim_hours is not None and full_reclaim_hours <= 3.0),
        "full_reclaim_within_6h": bool(full_reclaim_hours is not None and full_reclaim_hours <= 6.0),
        "full_reclaim_within_12h": bool(full_reclaim_hours is not None and full_reclaim_hours <= 12.0),
        "full_reclaim_within_24h": bool(full_reclaim_hours is not None and full_reclaim_hours <= 24.0),
        "best_trade_direction_r_after_stop": round(float(best_trade_r), 6),
        "worst_trade_direction_r_after_stop": round(float(worst_trade_r), 6),
        "reached_plus_1r_after_stop": bool(best_trade_r >= 1.0),
        "max_consecutive_adverse_zone_closes": int(max_consecutive_adverse),
    }


def build_sr_failure_autopsy(
    record: Mapping[str, Any],
    signal_frame: pd.DataFrame,
    execution_frame: pd.DataFrame,
    *,
    history_lookback_bars: int = 720,
    prior_reaction_bars: int = 6,
    approach_bars: int = 6,
    prefill_approach_bars: int = 12,
    post_stop_hours: int = 24,
) -> Optional[Dict[str, Any]]:
    if str(record.get("status") or "").upper() != "STOPPED_OUT":
        return None

    direction = str(record.get("action") or record.get("recommendation_action") or "").upper().strip()
    if direction not in {"LONG", "SHORT"}:
        return None

    raw_zone = list(record.get("entry_zone") or [])
    zone_values = [x for x in (_finite(v) for v in raw_zone) if x is not None and x > 0]
    entry = _finite(record.get("entry_target") or record.get("planned_entry"))
    stop = _finite(record.get("stop_loss") or record.get("structural_invalidation"))
    if len(zone_values) < 2 or entry is None or stop is None or entry <= 0 or stop <= 0:
        return None

    zone_low, zone_high = min(zone_values), max(zone_values)
    risk = abs(entry - stop)
    if risk <= 0:
        return None

    decision_time = _timestamp(record.get("decision_time"))
    created_at = _timestamp(record.get("candidate_created_at"))
    fill_time = _timestamp(record.get("fill_time"))
    exit_time = _timestamp(record.get("exit_time"))
    if decision_time is None or exit_time is None:
        return None

    signal = _prepared_frame(signal_frame)
    execution = _prepared_frame(execution_frame)

    historical = signal.loc[signal["_autopsy_time"] < decision_time].copy()
    if history_lookback_bars > 0:
        historical = historical.tail(int(history_lookback_bars)).reset_index(drop=True)

    episodes = _touch_episodes(historical, zone_low=zone_low, zone_high=zone_high)
    prior_reactions = _episode_reactions(
        historical,
        episodes,
        direction=direction,
        zone_low=zone_low,
        zone_high=zone_high,
        risk=risk,
        reaction_bars=prior_reaction_bars,
    )
    matched = [x for x in prior_reactions if bool(x.get("matches_trade_role"))]
    matched_values = [float(x["reaction_r"]) for x in matched]
    opposite = [x for x in prior_reactions if x.get("approach_role") in {"SUPPORT", "RESISTANCE"} and not bool(x.get("matches_trade_role"))]

    approach = _approach_path(
        historical,
        direction=direction,
        zone_low=zone_low,
        zone_high=zone_high,
        risk=risk,
        bars=approach_bars,
    )
    prefill = _prefill_path(
        execution,
        decision_time=decision_time,
        fill_time=fill_time,
        direction=direction,
        zone_low=zone_low,
        zone_high=zone_high,
        risk=risk,
        bars=prefill_approach_bars,
    )
    stop_bar = _stop_bar_anatomy(
        execution,
        exit_time=exit_time,
        direction=direction,
        zone_low=zone_low,
        zone_high=zone_high,
        entry=entry,
        stop=stop,
        risk=risk,
    )
    post_stop = _post_stop_path(
        execution,
        exit_time=exit_time,
        direction=direction,
        zone_low=zone_low,
        zone_high=zone_high,
        entry=entry,
        risk=risk,
        hours=post_stop_hours,
    )

    first_matched = matched_values[0] if matched_values else None
    last_matched = matched_values[-1] if matched_values else None
    last_vs_first = (
        last_matched / first_matched
        if first_matched is not None and first_matched > 1e-12 and last_matched is not None
        else None
    )
    last_touch_time = _timestamp(prior_reactions[-1].get("end_time")) if prior_reactions else None

    return {
        "version": AUTOPSY_VERSION,
        "candidate_id": str(record.get("candidate_id") or ""),
        "direction": direction,
        "decision_time": decision_time.isoformat(),
        "candidate_created_at": created_at.isoformat() if created_at is not None else None,
        "candidate_age_hours_at_decision": (
            round(float((decision_time - created_at).total_seconds() / 3600.0), 6)
            if created_at is not None else None
        ),
        "fill_time": fill_time.isoformat() if fill_time is not None else None,
        "stop_time": exit_time.isoformat(),
        "entry": round(float(entry), 8),
        "stop": round(float(stop), 8),
        "risk_distance": round(float(risk), 8),
        "zone_low": round(float(zone_low), 8),
        "zone_high": round(float(zone_high), 8),
        "zone_width_r": round(float((zone_high - zone_low) / risk), 6),
        "pre_stop_mfe_r": round(float(_finite(record.get("mfe_r"), 0.0) or 0.0), 6),
        "pre_stop_mae_r": round(float(_finite(record.get("mae_r"), 0.0) or 0.0), 6),
        "active_bar_count": int(_finite(record.get("active_bar_count"), 0.0) or 0),
        "same_bar_ambiguous": bool(record.get("same_bar_ambiguous")),
        "entry_mode": str(record.get("entry_mode") or ""),
        "order_type": str(record.get("order_type") or ""),
        "sr_entry_zone_snapshot": dict(record.get("sr_entry_zone_snapshot") or {}),
        # Backward-readable alias: this now means trade-role-matched historical
        # touch episodes reconstructed from the pre-decision lookback.
        "prior_zone_visit_episodes": int(len(matched)),
        "predecision_history": {
            "lookback_bars": int(len(historical)),
            "all_touch_episodes": int(len(prior_reactions)),
            "trade_role_touch_episodes": int(len(matched)),
            "opposite_role_touch_episodes": int(len(opposite)),
            "last_touch_age_hours": (
                round(float((decision_time - last_touch_time).total_seconds() / 3600.0), 6)
                if last_touch_time is not None else None
            ),
            "episodes": prior_reactions,
            "first_trade_role_reaction_r": round(first_matched, 6) if first_matched is not None else None,
            "last_trade_role_reaction_r": round(last_matched, 6) if last_matched is not None else None,
            "last_vs_first_trade_role_reaction_ratio": round(last_vs_first, 6) if last_vs_first is not None else None,
            "last_trade_role_reaction_weaker_than_first": bool(
                len(matched_values) >= 2 and last_matched is not None and first_matched is not None and last_matched < first_matched
            ),
        },
        "predecision_approach": approach,
        "prefill_approach": prefill,
        "stop_bar": stop_bar,
        "post_stop": post_stop,
    }


def summarize_sr_failure_autopsies(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    items = [dict(row) for row in rows]
    resolved_items = [row for row in items if not bool(row.get("same_bar_ambiguous"))]
    mfe_buckets = Counter()
    resolved_mfe_buckets = Counter()
    matched_touch_buckets = Counter()
    stop_close_states = Counter()
    comparable_reactions = 0
    weaker_last_reactions = 0

    for row in items:
        mfe = float(_finite(row.get("pre_stop_mfe_r"), 0.0) or 0.0)
        if mfe < 0.25:
            mfe_buckets["<0.25R"] += 1
        elif mfe < 0.50:
            mfe_buckets["0.25-0.50R"] += 1
        elif mfe < 1.0:
            mfe_buckets["0.50-1.00R"] += 1
        else:
            mfe_buckets[">=1.00R"] += 1

        if not bool(row.get("same_bar_ambiguous")):
            if mfe < 0.25:
                resolved_mfe_buckets["<0.25R"] += 1
            elif mfe < 0.50:
                resolved_mfe_buckets["0.25-0.50R"] += 1
            elif mfe < 1.0:
                resolved_mfe_buckets["0.50-1.00R"] += 1
            else:
                resolved_mfe_buckets[">=1.00R"] += 1

        history = row.get("predecision_history") or {}
        visits = int(history.get("trade_role_touch_episodes") or 0)
        matched_touch_buckets["0"] += int(visits == 0)
        matched_touch_buckets["1"] += int(visits == 1)
        matched_touch_buckets["2"] += int(visits == 2)
        matched_touch_buckets["3+"] += int(visits >= 3)
        first = _finite(history.get("first_trade_role_reaction_r"))
        last = _finite(history.get("last_trade_role_reaction_r"))
        if first is not None and last is not None and visits >= 2:
            comparable_reactions += 1
            weaker_last_reactions += int(last < first)

        stop_close_states[str((row.get("stop_bar") or {}).get("close_state_vs_zone") or "UNKNOWN")] += 1

    def count_post(key: str) -> int:
        return sum(bool((row.get("post_stop") or {}).get(key)) for row in items)

    complete_24h = sum(bool((row.get("post_stop") or {}).get("window_complete")) for row in items)
    no_full_reclaim_24h = sum(
        bool((row.get("post_stop") or {}).get("window_complete"))
        and not bool((row.get("post_stop") or {}).get("full_reclaim_within_24h"))
        for row in items
    )
    three_adverse_closes = sum(
        int((row.get("post_stop") or {}).get("max_consecutive_adverse_zone_closes") or 0) >= 3
        for row in items
    )

    fast_reclaim_and_plus_1r = sum(
        bool((row.get("post_stop") or {}).get("full_reclaim_within_6h"))
        and bool((row.get("post_stop") or {}).get("reached_plus_1r_after_stop"))
        for row in items
    )
    persistent_break_no_plus1 = sum(
        not bool((row.get("post_stop") or {}).get("full_reclaim_within_12h"))
        and not bool((row.get("post_stop") or {}).get("reached_plus_1r_after_stop"))
        and int((row.get("post_stop") or {}).get("max_consecutive_adverse_zone_closes") or 0) >= 3
        for row in items
    )
    resolved_persistent_break_no_plus1 = sum(
        not bool(row.get("same_bar_ambiguous"))
        and not bool((row.get("post_stop") or {}).get("full_reclaim_within_12h"))
        and not bool((row.get("post_stop") or {}).get("reached_plus_1r_after_stop"))
        and int((row.get("post_stop") or {}).get("max_consecutive_adverse_zone_closes") or 0) >= 3
        for row in items
    )
    stop_bar_reclaims = sum(
        str((row.get("stop_bar") or {}).get("close_state_vs_zone") or "") in {"INSIDE_ZONE", "FULL_RECLAIM"}
        for row in items
    )

    predecision_pressure = 0
    prefill_pressure = 0
    for row in items:
        approach = row.get("predecision_approach") or {}
        bars = int(approach.get("bars") or 0)
        toward = int(approach.get("toward_zone_steps") or 0)
        near = int(approach.get("near_zone_close_bars_0_5r") or 0)
        if bars >= 4 and toward >= bars - 2 and near >= 2:
            predecision_pressure += 1
        approach = row.get("prefill_approach") or {}
        bars = int(approach.get("bars") or 0)
        toward = int(approach.get("toward_zone_steps") or 0)
        near = int(approach.get("near_zone_close_bars_0_5r") or 0)
        if bars >= 3 and toward >= bars - 2 and near >= 1:
            prefill_pressure += 1

    role_proven = sum(
        bool((row.get("sr_entry_zone_snapshot") or {}).get("entry_role_proven"))
        for row in items
    )
    role_confirmation_required = sum(
        bool((row.get("sr_entry_zone_snapshot") or {}).get("entry_role_confirmation_required"))
        for row in items
    )
    passive_while_role_unproven = sum(
        not bool((row.get("sr_entry_zone_snapshot") or {}).get("entry_role_proven"))
        and str(row.get("entry_mode") or "").upper()
        in {"PASSIVE_LIMIT", "SR_CONFIRMED_RETEST_LIMIT"}
        for row in items
    )

    return {
        "version": AUTOPSY_VERSION,
        "stop_out_count": len(items),
        "same_bar_stop_count": sum(bool(row.get("same_bar_ambiguous")) for row in items),
        "non_same_bar_stop_count": len(resolved_items),
        "pre_stop_mfe_r": _distribution(row.get("pre_stop_mfe_r") for row in items),
        "pre_stop_mfe_buckets": dict(mfe_buckets),
        "non_same_bar_pre_stop_mfe_r": _distribution(row.get("pre_stop_mfe_r") for row in resolved_items),
        "non_same_bar_pre_stop_mfe_buckets": dict(resolved_mfe_buckets),
        "entry_role_proven_count": role_proven,
        "entry_role_confirmation_required_count": role_confirmation_required,
        "passive_limit_while_entry_role_unproven_count": passive_while_role_unproven,
        "trade_role_prior_touch_episode_distribution": dict(matched_touch_buckets),
        "comparable_multi_visit_reaction_count": comparable_reactions,
        "last_trade_role_reaction_weaker_than_first_count": weaker_last_reactions,
        "stop_bar_close_state_distribution": dict(stop_close_states),
        "stop_bar_closed_back_inside_or_better": stop_bar_reclaims,
        "post_stop_full_reclaim_within_3h": count_post("full_reclaim_within_3h"),
        "post_stop_full_reclaim_within_6h": count_post("full_reclaim_within_6h"),
        "post_stop_full_reclaim_within_12h": count_post("full_reclaim_within_12h"),
        "post_stop_full_reclaim_within_24h": count_post("full_reclaim_within_24h"),
        "post_stop_reached_plus_1r_within_24h": count_post("reached_plus_1r_after_stop"),
        "post_stop_complete_24h_windows": complete_24h,
        "post_stop_no_full_reclaim_within_24h": no_full_reclaim_24h,
        "post_stop_three_plus_consecutive_adverse_zone_closes": three_adverse_closes,
        "observed_price_path_counts": {
            "stop_bar_closed_back_inside_or_better": stop_bar_reclaims,
            "full_reclaim_within_6h_and_plus_1r_after_stop": fast_reclaim_and_plus_1r,
            "persistent_break_12h_no_plus_1r": persistent_break_no_plus1,
            "non_same_bar_persistent_break_12h_no_plus_1r": resolved_persistent_break_no_plus1,
            "predecision_pressure_into_zone": predecision_pressure,
            "prefill_pressure_into_zone": prefill_pressure,
        },
    }


__all__ = ["AUTOPSY_VERSION", "build_sr_failure_autopsy", "summarize_sr_failure_autopsies"]
