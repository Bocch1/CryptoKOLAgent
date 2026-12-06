"""Causal native 1D LuxAlgo zone tape and Candidate metadata adapter.

CC BY-NC-SA 4.0 (noncommercial) derivative of the user-supplied LuxAlgo
Pure Price Action and Order Blocks / Breaker Blocks algorithms.  No change to
native CREATE/FLIP/REMOVE rules or the selected origin candle.

This is deliberately a provenance-preserving event reader, NOT another S/R
algorithm, not an independently calibrated score, and not a backtest result.

v23.53: entry zone discovery does not require a simultaneous opposing native
zone. Missing native target remains a separate plan-feasibility blocker.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import pandas as pd

from cryptokolagent.analysis.market_structure.price_action import PurePriceActionStream
from cryptokolagent.analysis.market_structure.order_blocks import OrderBlocksLookbackStream


def _time(value: Any) -> pd.Timestamp:
    x = pd.Timestamp(value)
    if x.tzinfo is None:
        return x.tz_localize("UTC")
    return x.tz_convert("UTC")


def active_from_events(events: list[Mapping[str, Any]], as_of: Any) -> list[dict[str, Any]]:
    """Exact native lifecycle replay at the supplied closed-bar decision time."""
    cutoff = _time(as_of)
    active: dict[tuple[str, str], dict[str, Any]] = {}
    for e in sorted(events, key=lambda r: _time(r["timestamp"])):
        ts = _time(e["timestamp"])
        if ts > cutoff:
            break
        alg = str(e["algorithm"]).upper()
        key = (alg, str(e["zone_id"]))
        if e["event"] == "REMOVE":
            active.pop(key, None)
        else:
            item = dict(e)
            item["confirmed_at"] = ts.isoformat()
            active[key] = item
    return list(active.values())


class NativeDailyZoneTape:
    """Incremental 1D event replay across overlapping closed-candle snapshots.

    The FIRST supplied snapshot must include all history intended to match the
    v23.48 research run; sliding-window starts change LONG fractal warmup and
    the native zone IDs. It cannot reconstruct missing historical candles.
    """

    def __init__(self) -> None:
        self.pure = PurePriceActionStream(rank="LONG", use_body=True, source_tf="1D")
        self.lookback = OrderBlocksLookbackStream(length=10, use_body=False, source_tf="1D")
        self.first_close: pd.Timestamp | None = None
        self.last_close: pd.Timestamp | None = None
        self.prev_close_price: float | None = None
        self._bar_count = 0
        self._atr_ema: float | None = None
        self._atr_at: dict[pd.Timestamp, float] = {}
        self._fingerprints: dict[pd.Timestamp, tuple[float, float, float, float]] = {}

    def append(self, daily: pd.DataFrame, *, through: Any) -> None:
        """Append only causal, contiguous daily candles; do not fetch remote data."""
        required = {"datetime", "close_time", "open", "high", "low", "close"}
        if daily is None or not required.issubset(daily.columns):
            raise ValueError("NATIVE_1D_MISSING_OHLC_TIMES")
        cutoff = _time(through)
        close_times = pd.to_datetime(daily["close_time"], utc=True, errors="coerce")
        if close_times.isna().any() or not close_times.is_monotonic_increasing or close_times.duplicated().any():
            raise ValueError("NATIVE_1D_INVALID_TIME_SERIES")
        for i, bar in enumerate(daily.itertuples(index=False)):
            ts = close_times.iloc[i]
            if ts > cutoff:
                break
            o, h, lo, c = map(float, (bar.open, bar.high, bar.low, bar.close))
            if not all(map(math.isfinite, (o, h, lo, c))) or lo <= 0 or lo > min(o, c) or h < max(o, c):
                raise ValueError("NATIVE_1D_INVALID_OHLC")
            candle = (o, h, lo, c)
            if self.last_close is not None and ts <= self.last_close:
                prior = self._fingerprints.get(ts)
                if prior is not None and candle != prior:
                    raise ValueError("NATIVE_1D_HISTORICAL_CANDLE_CHANGED")
                continue
            if self.last_close is not None:
                delta = ts - self.last_close
                if abs(delta - pd.Timedelta(days=1)) > pd.Timedelta(milliseconds=2):
                    raise ValueError("NATIVE_1D_HISTORY_GAP")
            open_time = str(bar.datetime)
            close_time = str(bar.close_time)
            self.pure.update(open_time=open_time, close_time=close_time,
                             open=o, high=h, low=lo, close=c)
            self.lookback.update(open_time=open_time, close_time=close_time,
                                 open=o, high=h, low=lo, close=c)
            tr = max(h-lo, abs(h-self.prev_close_price), abs(lo-self.prev_close_price)) if self.prev_close_price is not None else h-lo
            self._atr_ema = tr if self._atr_ema is None else (self._atr_ema * 13 + tr) / 14
            self._bar_count += 1
            if self._bar_count >= 14:
                self._atr_at[ts] = float(self._atr_ema)
            self.prev_close_price = c
            self._fingerprints[ts] = candle
            self.last_close = ts
            if self.first_close is None:
                self.first_close = ts

    def active(self, at: Any) -> list[dict[str, Any]]:
        events = [dict(e, algorithm="PURE") for e in self.pure.events]
        events += [dict(e, algorithm="LOOKBACK") for e in self.lookback.events]
        return active_from_events(events, at)

    def atr(self, at: Any) -> float | None:
        cutoff = _time(at)
        matches = (value for ts, value in self._atr_at.items() if ts <= cutoff)
        return next(reversed(list(matches)), None)

    def facts(self, *, as_of: Any, close_price: float, atr_for_distance: float) -> dict[str, Any] | None:
        """Choose a native active zone on the passive side of market.

        No non-native confluence or strength scoring. A missing opposing native
        zone gives no fabricated target. Candidate selection is a new routing
        policy and must be validated separately from native event parity.
        """
        if close_price <= 0 or atr_for_distance <= 0:
            return None
        zones = self.active(as_of)
        possibilities = []
        for z in zones:
            lo, hi = float(z["low"]), float(z["high"])
            mid = (lo + hi) / 2
            role = str(z.get("role") or "")
            if role == "SUPPORT" and mid <= close_price:
                direction = "LONG"
            elif role == "RESISTANCE" and mid >= close_price:
                direction = "SHORT"
            else:
                continue
            gap = 0.0 if lo <= close_price <= hi else min(abs(lo-close_price), abs(hi-close_price))
            possibilities.append((gap / atr_for_distance, 0 if z["algorithm"] == "PURE" else 1,
                                  str(z["zone_id"]), direction, z))
        if not possibilities:
            return None
        possibilities.sort(key=lambda x: (x[0], x[1], x[2]))
        # Native entry zone is defined entirely by the chosen source algorithm.
        for _, _, _, direction, zone in possibilities:
            entry_mid = (float(zone["low"]) + float(zone["high"])) / 2
            opposing = sorted(
                (z for z in zones if z["role"] == ("RESISTANCE" if direction == "LONG" else "SUPPORT")
                 and ((float(z["low"])+float(z["high"]))/2 > entry_mid if direction == "LONG"
                      else (float(z["low"])+float(z["high"]))/2 < entry_mid)),
                key=lambda z: abs((float(z["low"])+float(z["high"]))/2-entry_mid),
            )
            # An opposing native zone is an optional TARGET fact, never a
            # prerequisite for discovering the entry S/R zone. In price
            # discovery there may be only supports (or only resistances).
            # The Planner must reject a trade without a native target rather
            # than suppressing the source zone or inventing a non-native TP.
            atr_day = self.atr(as_of)
            if atr_day is None or atr_day <= 0:
                return None
            wick_boundary = float(zone["wick_low"] if direction == "LONG" else zone["wick_high"])
            # Only SL buffer; NOT an S/R construction or strength parameter.
            buffer_price = float(atr_day) * 0.15
            inv = wick_boundary
            if direction == "LONG" and not inv < entry_mid:
                continue
            if direction == "SHORT" and not inv > entry_mid:
                continue
            def target(z: Mapping[str, Any]) -> dict[str, Any]:
                zl, zh = float(z["low"]), float(z["high"])
                return {"side": z["role"], "center": (zl+zh)/2, "zone_low": zl,
                        "zone_high": zh, "zone_id": z["zone_id"],
                        "zone_kind": "NATIVE_OB_BREAKER", "grade": "UNRATED",
                        "historical_validated": False, "target_tier": "TACTICAL",
                        "structural_significance": "UNRATED", "hard_obstacle": False,
                        "sources": [z["algorithm"]], "methods": ["NATIVE_OB"], "timeframes": ["1D"]}
            return {
                "location_qualified": True,
                "location_contract": "NATIVE_1D_ORIGINAL_ZONE",
                "passive_eligible": True,
                "trade_direction": direction,
                "sr_engine_version": "native-1d-v23.53-pure-long-lookback10-target-separated",
                "zone_low": float(zone["low"]), "zone_high": float(zone["high"]),
                "zone_midpoint": entry_mid, "entry_zone_center": entry_mid,
                "entry_zone_id": zone["zone_id"],
                "entry_zone_side": zone["role"],
                "structural_invalidation": inv,
                "native_1d_zone": zone,
                "native_stop_buffer_price": buffer_price,
                "entry_zone_sources": [zone["algorithm"]],
                "entry_zone_methods": ["NATIVE_OB"],
                "entry_zone_timeframes": ["1D"],
                "sr_target_zones": [target(z) for z in opposing[:10]],
                "native_1d_opposing_target_available": bool(opposing),
                "opposing_zone_center": (
                    (float(opposing[0]["low"]) + float(opposing[0]["high"])) / 2
                    if opposing else None
                ),
                "created_from_closed_bars": True,
                "decision_reference_close": float(close_price),
                "native_source_first_closed_bar": self.first_close.isoformat() if self.first_close is not None else None,
            }
        return None
