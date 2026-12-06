"""Causal entry-timing contrast diagnostics for Swing backtests.

v23.17 research-only module.

The official strategy remains unchanged.  This module asks a narrower question:
after the original passive order's first fill/touch bar has CLOSED, did price
actually defend the traded S/R zone?  The information is not available at the
original passive fill, so it must never be used to relabel the official trade.
It is only a causal proxy for a *future* wait-for-defence entry policy.

The lab intentionally reuses the original trade outcome only as an association
label.  It is NOT a counterfactual PnL simulator; later entry price, fill rate,
RR and management would all need to be re-simulated before promoting any gate
into live logic.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd


ENTRY_TIMING_CONTRAST_VERSION = "swing-entry-timing-contrast-2026-10-v23.18"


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
    if low <= 0 or high <= 0 or high <= low:
        return None
    return low, high


def _close_state(action: str, close: float, zone_low: float, zone_high: float) -> str:
    action = str(action or "").upper()
    if action == "LONG":
        if close >= zone_high:
            return "FULL_DEFEND"
        if close >= zone_low:
            return "INSIDE_ZONE"
        return "ADVERSE_SIDE"
    if action == "SHORT":
        if close <= zone_low:
            return "FULL_DEFEND"
        if close <= zone_high:
            return "INSIDE_ZONE"
        return "ADVERSE_SIDE"
    return "UNKNOWN"


def _bar_values(row: pd.Series) -> Optional[Tuple[float, float, float]]:
    high = _finite(row.get("high"))
    low = _finite(row.get("low"))
    close = _finite(row.get("close"))
    if high is None or low is None or close is None:
        return None
    if low <= 0 or high < low or not low <= close <= high:
        return None
    return high, low, close


def _outcome(record: Mapping[str, Any]) -> str:
    r_multiple = _finite(record.get("r_multiple"))
    if r_multiple is None:
        return "UNKNOWN"
    if r_multiple > 1e-12:
        return "WIN"
    if r_multiple < -1e-12:
        return "LOSS"
    return "FLAT"


def _gate_summary(records: Iterable[Mapping[str, Any]], key: str) -> Dict[str, Any]:
    rows = [item for item in records if bool(item.get(key))]
    wins = sum(item.get("outcome") == "WIN" for item in rows)
    losses = sum(item.get("outcome") == "LOSS" for item in rows)
    flats = sum(item.get("outcome") == "FLAT" for item in rows)
    total_r = sum(float(item.get("original_r") or 0.0) for item in rows)
    decided = wins + losses
    return {
        "pass_count": len(rows),
        "wins": wins,
        "losses": losses,
        "flats": flats,
        "original_outcome_win_rate_pct": round(100.0 * wins / decided, 4) if decided else None,
        "original_outcome_total_r": round(total_r, 6),
    }


def _gate_by_year(records: Iterable[Mapping[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for item in records:
        if not bool(item.get(key)):
            continue
        year = str(item.get("fill_year") or "UNKNOWN")
        grouped.setdefault(year, []).append(item)
    return {year: _gate_summary(values, key) for year, values in sorted(grouped.items())}


def build_entry_timing_contrast(
    execution_records: Iterable[Mapping[str, Any]],
    execution_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Build research-only winner/loss timing contrasts.

    Every gate uses information available only after the original passive fill
    bar closes.  Therefore the output measures discriminatory association and
    winner/loss retention, not executable counterfactual PnL.
    """

    if execution_df is None or execution_df.empty or "datetime" not in execution_df.columns:
        return {
            "version": ENTRY_TIMING_CONTRAST_VERSION,
            "summary": {"eligible_trade_count": 0, "reason": "NO_EXECUTION_DATA"},
            "records": [],
        }

    data = execution_df.copy()

    # Historical execution-frame time contract:
    #   datetime   = candle OPEN time
    #   close_time = candle CLOSE time
    # Evaluator execution_result.fill_time is emitted from the normalized
    # future frame where datetime has been replaced by close_time.  Therefore
    # the contrast lab must join official fill_time against raw close_time, not
    # raw datetime/open_time.  Joining against open_time shifts every 1H bar by
    # one hour and silently makes all official fills ineligible.
    match_column = "close_time" if "close_time" in data.columns else "datetime"
    data["_execution_match_time"] = pd.to_datetime(
        data[match_column], errors="coerce", utc=True
    )
    data = (
        data.dropna(subset=["_execution_match_time"])
        .sort_values("_execution_match_time", kind="stable")
        .reset_index(drop=True)
    )
    index_by_time = {
        pd.Timestamp(value): idx
        for idx, value in enumerate(data["_execution_match_time"])
    }

    output: List[Dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()
    input_record_count = 0

    for record in execution_records:
        input_record_count += 1
        fill_time = _time(record.get("fill_time"))
        if fill_time is None:
            skip_reasons["NO_FILL_TIME"] += 1
            continue
        outcome = _outcome(record)
        if outcome not in {"WIN", "LOSS", "FLAT"}:
            skip_reasons["UNKNOWN_OUTCOME"] += 1
            continue
        zone = _zone(record)
        if zone is None:
            skip_reasons["INVALID_ENTRY_ZONE"] += 1
            continue
        action = str(record.get("recommendation_action") or record.get("action") or "").upper()
        if action not in {"LONG", "SHORT"}:
            skip_reasons["INVALID_ACTION"] += 1
            continue
        fill_idx = index_by_time.get(fill_time)
        if fill_idx is None:
            skip_reasons["FILL_CLOSE_TIME_NOT_FOUND"] += 1
            continue
        values = _bar_values(data.iloc[fill_idx])
        if values is None:
            skip_reasons["INVALID_FILL_BAR"] += 1
            continue
        high, low, close = values
        zone_low, zone_high = zone
        entry = _finite(record.get("entry_target"))
        stop = _finite(record.get("stop_loss"))
        if entry is None:
            entry = _finite(record.get("fill_price"))
        if entry is None or stop is None:
            skip_reasons["MISSING_ENTRY_OR_STOP"] += 1
            continue
        risk = abs(entry - stop)
        if risk <= 1e-12:
            skip_reasons["ZERO_RISK_DISTANCE"] += 1
            continue

        fill_state = _close_state(action, close, zone_low, zone_high)
        next_state = None
        next_close = None
        if fill_idx + 1 < len(data):
            next_values = _bar_values(data.iloc[fill_idx + 1])
            if next_values is not None:
                _, _, next_close = next_values
                next_state = _close_state(action, next_close, zone_low, zone_high)

        if action == "LONG":
            adverse_penetration_r = max(0.0, (zone_low - low) / risk)
            favorable_range_r = max(0.0, (high - entry) / risk)
            swept_zone = low < zone_low
        else:
            adverse_penetration_r = max(0.0, (high - zone_high) / risk)
            favorable_range_r = max(0.0, (entry - low) / risk)
            swept_zone = high > zone_high

        close_not_adverse = fill_state in {"FULL_DEFEND", "INSIDE_ZONE"}
        full_defend = fill_state == "FULL_DEFEND"
        next_hold = next_state in {"FULL_DEFEND", "INSIDE_ZONE"}

        original_r = _finite(record.get("r_multiple")) or 0.0
        fill_year = str(fill_time.year)

        output.append({
            "candidate_id": record.get("candidate_id"),
            "fill_time": fill_time.isoformat(),
            "fill_year": fill_year,
            "action": action,
            "status": str(record.get("status") or ""),
            "entry_mode": str(record.get("entry_mode") or ""),
            "outcome": outcome,
            "original_r": round(original_r, 6),
            "same_bar_ambiguous": bool(record.get("same_bar_ambiguous")),
            "zone_low": zone_low,
            "zone_high": zone_high,
            "fill_close": close,
            "fill_close_state": fill_state,
            "next_close": next_close,
            "next_close_state": next_state,
            "swept_zone_on_fill_bar": bool(swept_zone),
            "adverse_zone_penetration_r": round(adverse_penetration_r, 6),
            "favorable_fill_bar_range_r": round(favorable_range_r, 6),
            # Research-only trigger proxies.  These are known after the first
            # touch/fill bar, so a future strategy could wait for them before
            # entering; they are not known at the original passive fill.
            "gate_close_not_adverse": close_not_adverse,
            "gate_full_defend": full_defend,
            "gate_close_not_adverse_next_hold": bool(close_not_adverse and next_hold),
            "gate_full_defend_next_hold": bool(full_defend and next_hold),
            "gate_defend_or_fast_reclaim": bool(
                (full_defend and next_hold)
                or (fill_state == "ADVERSE_SIDE" and next_state == "FULL_DEFEND")
            ),
            "gate_sweep_full_defend": bool(swept_zone and full_defend),
        })

    total_winners = sum(item["outcome"] == "WIN" for item in output)
    total_losses = sum(item["outcome"] == "LOSS" for item in output)
    baseline_total_r = sum(item["original_r"] for item in output)

    state_by_outcome: Dict[str, Dict[str, int]] = {}
    next_state_by_outcome: Dict[str, Dict[str, int]] = {}
    same_bar_by_outcome: Dict[str, int] = {}
    for outcome in ("WIN", "LOSS", "FLAT"):
        values = [item for item in output if item["outcome"] == outcome]
        if not values:
            continue
        state_by_outcome[outcome] = dict(Counter(str(item["fill_close_state"]) for item in values))
        next_state_by_outcome[outcome] = dict(Counter(str(item["next_close_state"]) for item in values))
        same_bar_by_outcome[outcome] = sum(bool(item["same_bar_ambiguous"]) for item in values)

    gate_keys = [
        "gate_close_not_adverse",
        "gate_full_defend",
        "gate_close_not_adverse_next_hold",
        "gate_full_defend_next_hold",
        "gate_defend_or_fast_reclaim",
        "gate_sweep_full_defend",
    ]
    gates: Dict[str, Dict[str, Any]] = {}
    for key in gate_keys:
        values = _gate_summary(output, key)
        values["winner_retention_pct"] = (
            round(100.0 * values["wins"] / total_winners, 4) if total_winners else None
        )
        values["loser_retention_pct"] = (
            round(100.0 * values["losses"] / total_losses, 4) if total_losses else None
        )
        values["by_year"] = _gate_by_year(output, key)
        gates[key] = values

    summary = {
        "input_execution_record_count": input_record_count,
        "eligible_trade_count": len(output),
        "skipped_record_count": input_record_count - len(output),
        "skip_reason_counts": dict(skip_reasons),
        "execution_time_match_column": match_column,
        "baseline_winners": total_winners,
        "baseline_losses": total_losses,
        "baseline_original_total_r": round(baseline_total_r, 6),
        "fill_close_state_by_outcome": state_by_outcome,
        "next_close_state_by_outcome": next_state_by_outcome,
        "same_bar_ambiguous_by_outcome": same_bar_by_outcome,
        "gates": gates,
        "interpretation_contract": (
            "Gate rows reuse original outcomes only to measure discriminatory association. "
            "They are not executable PnL estimates and must be re-simulated before promotion."
        ),
    }

    return {
        "version": ENTRY_TIMING_CONTRAST_VERSION,
        "summary": summary,
        "records": output,
    }
