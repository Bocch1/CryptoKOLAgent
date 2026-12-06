"""Causal stop placement for v23.48 native 1D Pure/Lookback zones.

This module changes ONLY stop placement. It does not detect zones, change LuxAlgo
lifecycle, establish a candidate, size a position, or set risk percentages.
A caller must supply the exact ACTIVE zone behind its candidate, with matching
IDs and native geometry already known by decision time.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Any, Mapping


class NativeZoneStopError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _number(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise NativeZoneStopError(f"INVALID_NATIVE_{name.upper()}") from exc
    if not math.isfinite(number) or number <= 0:
        raise NativeZoneStopError(f"INVALID_NATIVE_{name.upper()}")
    return number


def _ts(value: Any, name: str) -> datetime:
    if value is None or not str(value).strip():
        raise NativeZoneStopError(f"MISSING_NATIVE_{name.upper()}")
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError as exc:
        raise NativeZoneStopError(f"INVALID_NATIVE_{name.upper()}") from exc
    # All timestamp comparisons are in UTC. The project's naive candle times
    # are UTC; they must never be interpreted as the local computer time.
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


@dataclass(frozen=True)
class NativeStop:
    stop: float
    structural_boundary: float
    buffer_price: float
    zone_id: str
    algorithm: str
    source_timeframe: str = "1D"


def stop_outside_native_wick(
    *,
    side: str,
    entry: float,
    zone: Mapping[str, Any],
    expected_zone_id: str,
    decision_time: str,
    daily_atr: float | None = None,
    explicit_buffer_price: float | None = None,
    buffer_atr_multiple: float = 0.15,
    tick_size: float | None = None,
) -> NativeStop:
    """Use an original candle's wick, not its BODY, for SL.

    To avoid silently consuming a historical event from a different S/R zone,
    both zone_id and expected_zone_id MUST be supplied and identical. The
    caller is responsible for verifying that the zone is still active at the
    decision snapshot. A zone's last event timestamp may not be in the future.
    """
    if side not in {"LONG", "SHORT"}:
        raise NativeZoneStopError("INVALID_NATIVE_DIRECTION")
    entry = _number(entry, "entry")
    if not isinstance(zone, Mapping) or not zone:
        raise NativeZoneStopError("MISSING_NATIVE_1D_ZONE")
    zone_id = str(zone.get("zone_id") or "")
    expected_zone_id = str(expected_zone_id or "")
    if not zone_id or not expected_zone_id or zone_id != expected_zone_id:
        raise NativeZoneStopError("NATIVE_ZONE_ID_MISMATCH")
    if str(zone.get("source_tf") or "").upper() != "1D":
        raise NativeZoneStopError("NATIVE_ZONE_NOT_1D")
    alg = str(zone.get("algorithm") or "").upper()
    if alg == "PURE":
        prefix = "PPA:1D:"
    elif alg == "LOOKBACK":
        prefix = "OBB:1D:"
    else:
        raise NativeZoneStopError("INVALID_NATIVE_ALGORITHM")
    if not zone_id.startswith(prefix):
        raise NativeZoneStopError("NATIVE_ALGORITHM_ID_MISMATCH")
    role = str(zone.get("role") or "").upper()
    if role != ("SUPPORT" if side == "LONG" else "RESISTANCE"):
        raise NativeZoneStopError("NATIVE_ZONE_ROLE_MISMATCH")
    if str(zone.get("event") or "").upper() == "REMOVE":
        raise NativeZoneStopError("NATIVE_ZONE_REMOVED")
    if _ts(zone.get("confirmed_at"), "confirmation_time") > _ts(decision_time, "decision_time"):
        raise NativeZoneStopError("NATIVE_ZONE_FUTURE_EVENT")

    core_low = _number(zone.get("core_low"), "core_low")
    core_high = _number(zone.get("core_high"), "core_high")
    wick_low = _number(zone.get("wick_low"), "wick_low")
    wick_high = _number(zone.get("wick_high"), "wick_high")
    if not (wick_low <= core_low <= core_high <= wick_high):
        raise NativeZoneStopError("INVALID_NATIVE_WICK_GEOMETRY")
    native_low = _number(zone.get("low"), "zone_low")
    native_high = _number(zone.get("high"), "zone_high")
    if alg == "PURE":
        match_low, match_high = core_low, core_high
    else:
        match_low, match_high = wick_low, wick_high
    tolerance = max(1e-6, match_high * 1e-9)
    if abs(native_low - match_low) > tolerance or abs(native_high - match_high) > tolerance:
        raise NativeZoneStopError("NATIVE_BOUNDS_PROVENANCE_MISMATCH")

    if not math.isfinite(buffer_atr_multiple) or buffer_atr_multiple <= 0:
        raise NativeZoneStopError("INVALID_NATIVE_BUFFER_MULTIPLE")
    if explicit_buffer_price is not None:
        buffer = _number(explicit_buffer_price, "buffer_price")
    elif daily_atr is not None:
        buffer = _number(daily_atr, "daily_atr") * buffer_atr_multiple
    else:
        raise NativeZoneStopError("MISSING_NATIVE_1D_BUFFER")
    if tick_size is not None:
        buffer = max(buffer, _number(tick_size, "tick_size"))

    boundary = wick_low if side == "LONG" else wick_high
    stop = boundary - buffer if side == "LONG" else boundary + buffer
    if stop <= 0 or (side == "LONG" and stop >= entry) or (side == "SHORT" and stop <= entry):
        raise NativeZoneStopError("INVALID_NATIVE_STOP_SIDE")
    if not (stop < boundary if side == "LONG" else stop > boundary):
        raise NativeZoneStopError("NATIVE_STOP_INSIDE_WICK")
    return NativeStop(stop=stop, structural_boundary=boundary, buffer_price=buffer,
                      zone_id=zone_id, algorithm=alg)
