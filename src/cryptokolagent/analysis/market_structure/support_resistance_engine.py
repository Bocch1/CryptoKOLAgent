"""Reusable candle-only support/resistance structure engine.

Design contract
---------------
The engine is deliberately location-first rather than prediction-first.

1. Historical price reaction is the strongest source of S/R information.
2. Confirmed multi-timeframe price structure provides the next anchor layer.
3. EMA, Fibonacci, and calendar references may strengthen or create a
   confirmation-only zone, but they do not become directional confidence.
4. Price-discovery / structure-vacuum areas are represented explicitly.
   Projection zones can be targets, never fake "historically validated" S/R.
5. Every fact is causal and derived only from closed OHLCV candles.

The deterministic grade PRIMARY/STRONG/NORMAL/WEAK is a backtest routing
proxy, not a win probability.  Live AI receives the raw zone evidence and may
make the qualitative judgement without treating the grade as calibrated odds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import pandas as pd
import numpy as np

from .history import CausalOHLCVHistory


SR_ENGINE_VERSION = "market-structure-sr-2026-10-v23.40-bounded-historical-body-clusters"


@dataclass(frozen=True)
class SupportResistanceConfig:
    # Set LEGACY explicitly only for comparison against the frozen v23.33.2 baseline.
    construction_mode: str = "STRUCTURE_FIRST"
    # Candidate-routing proximity band; a heuristic, not a learned probability.
    entry_selection_band_atr: float = 1.0
    # Zone construction.
    cluster_tolerance_atr: float = 0.20
    zone_half_width_atr: float = 0.12
    max_reference_distance_atr: float = 18.0
    historical_nearby_limit_atr: float = 6.0

    # Causal history retained for current-map evaluation.
    h4_history_bars: int = 1200
    daily_history_bars: int = 900
    weekly_history_bars: int = 320
    reaction_scan_bars: int = 720
    reaction_horizon_bars: int = 6
    meaningful_reaction_atr: float = 0.75
    strong_reaction_atr: float = 1.25
    reaction_invalidation_close_buffer_atr: float = 0.15

    # Structural significance is intentionally stricter than generic
    # historical validation.  A zone can be historically observed/validated
    # and still be only an intermediate or minor friction point.  Hard trade
    # vetoes require MAJOR significance, which is based on side-specific
    # realized reactions (or exceptionally strong HTF price structure), not
    # merely on pivot count / EMA / Fib confluence.
    major_min_directional_reactions: int = 3
    major_min_reaction_rate: float = 0.60
    major_min_median_reaction_atr: float = 1.25
    major_anchor_only_min_prominence_atr: float = 1.50

    # ZigZag reversals filter confirmed wick pivots (fraction, not probability).
    # These are engineering defaults requiring independent forward-path review.
    zigzag_h4_reversal_pct: float = 0.015
    zigzag_daily_reversal_pct: float = 0.025
    zigzag_weekly_reversal_pct: float = 0.040

    # Core clustering compares FROZEN origin-time ATR, never the snapshot ATR.
    # Bounds control geometrical mixing, NOT trade count or win probabilities.
    cluster_max_core_span_source_atr: float = 1.0
    cluster_max_center_gap_source_atr: float = 0.55
    cluster_max_disjoint_gap_source_atr: float = 0.15

    # Confirmed pivot construction.
    h4_pivot_left: int = 3
    h4_pivot_right: int = 2
    h4_min_prominence_atr: float = 0.50
    daily_pivot_left: int = 2
    daily_pivot_right: int = 2
    daily_min_prominence_atr: float = 0.65
    weekly_pivot_left: int = 2
    weekly_pivot_right: int = 1
    weekly_min_prominence_atr: float = 0.80
    max_h4_pivots: int = 120
    max_daily_pivots: int = 48
    max_weekly_pivots: int = 24

    # Fib is intentionally multi-swing.  Same-method confluence is retained.
    fib_h4_legs: int = 4
    fib_daily_legs: int = 3
    fib_weekly_legs: int = 2

    max_zones_per_side_for_ai: int = 6
    max_target_zones_for_candidate: int = 10


class SupportResistanceEngine:
    """Build an auditable S/R map from causal OHLCV history."""

    def __init__(
        self,
        config: Optional[SupportResistanceConfig] = None,
        *,
        history: Optional[CausalOHLCVHistory] = None,
    ) -> None:
        self.config = config or SupportResistanceConfig()
        self.history = history
        # Daily history changes much less frequently than H4.  Rebuilding the
        # same weekly resample for multiple candidate births on the same day is
        # pure duplicate work.
        self._weekly_cache_key: tuple[int, str] | None = None
        self._weekly_cache: pd.DataFrame = pd.DataFrame()

    @staticmethod
    def _finite(value: Any, default: float = 0.0) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return float(default)
        return number if math.isfinite(number) else float(default)

    @staticmethod
    def _time(value: Any) -> pd.Timestamp:
        ts = pd.Timestamp(value)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        return ts

    @classmethod
    def _atr(cls, frame: pd.DataFrame, period: int = 14) -> pd.Series:
        if frame is None or frame.empty:
            return pd.Series(dtype=float)
        high = pd.to_numeric(frame.get("high"), errors="coerce")
        low = pd.to_numeric(frame.get("low"), errors="coerce")
        close = pd.to_numeric(frame.get("close"), errors="coerce")
        previous = close.shift(1)
        tr = pd.concat(
            [(high - low).abs(), (high - previous).abs(), (low - previous).abs()],
            axis=1,
        ).max(axis=1)
        return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    @staticmethod
    def _time_col(frame: pd.DataFrame) -> Optional[str]:
        for name in ("close_time", "datetime", "timestamp"):
            if name in frame.columns:
                return name
        return None

    @classmethod
    def _cutoff_frame(cls, frame: pd.DataFrame, event_time: object) -> pd.DataFrame:
        if frame is None or frame.empty:
            return pd.DataFrame()
        result = frame.copy()
        time_col = cls._time_col(result)
        if time_col is None:
            return result.reset_index(drop=True)
        times = pd.to_datetime(result[time_col], errors="coerce", utc=True).dt.tz_convert(None)
        result = result.loc[times <= cls._time(event_time)].copy()
        return result.reset_index(drop=True)

    @classmethod
    def _relative_volume(cls, frame: pd.DataFrame, index: int) -> float:
        if frame is None or frame.empty or "volume" not in frame.columns:
            return 0.0
        volume = pd.to_numeric(frame["volume"], errors="coerce")
        if index < 0 or index >= len(volume):
            return 0.0
        window = volume.iloc[max(0, index - 19): index + 1].dropna()
        if window.empty:
            return 0.0
        mean = cls._finite(window.mean(), 0.0)
        current = cls._finite(volume.iloc[index], 0.0)
        return current / mean if mean > 0 else 0.0

    @classmethod
    def _resample_weekly(cls, daily: pd.DataFrame) -> pd.DataFrame:
        if daily is None or daily.empty:
            return pd.DataFrame()
        time_col = cls._time_col(daily)
        if time_col is None:
            return pd.DataFrame()
        work = daily.copy()
        work["_t"] = pd.to_datetime(work[time_col], errors="coerce", utc=True).dt.tz_convert(None)
        work = work.dropna(subset=["_t"]).set_index("_t").sort_index()
        if work.empty:
            return pd.DataFrame()
        aggregations: dict[str, str] = {
            "open": "first", "high": "max", "low": "min", "close": "last",
        }
        if "volume" in work.columns:
            aggregations["volume"] = "sum"
        weekly = work.resample("W-SUN", label="right", closed="right").agg(aggregations).dropna(subset=["close"])
        if weekly.empty:
            return pd.DataFrame()
        weekly = weekly.reset_index().rename(columns={"_t": "close_time"})
        weekly["close_time"] = weekly["close_time"] + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
        return weekly.reset_index(drop=True)

    @classmethod
    def _confirmed_pivots(
        cls,
        frame: pd.DataFrame,
        *,
        timeframe: str,
        left: int,
        right: int,
        min_prominence_atr: float,
        max_points: int,
    ) -> list[dict[str, Any]]:
        """Confirmed pivots using NumPy arrays on the hot path.

        The old implementation repeatedly used ``Series.iloc`` and small
        pandas reductions inside the pivot loop.  The algorithm is unchanged;
        only the execution representation is different.
        """
        if frame is None or frame.empty or len(frame) < left + right + 3:
            return []
        highs = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float, copy=False)
        lows = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float, copy=False)
        atr_values = cls._atr(frame).to_numpy(dtype=float, copy=False)
        volumes = (
            pd.to_numeric(frame["volume"], errors="coerce").to_numpy(dtype=float, copy=False)
            if "volume" in frame.columns else None
        )
        time_col = cls._time_col(frame)
        times = frame[time_col].to_numpy(copy=False) if time_col is not None else None
        points: list[dict[str, Any]] = []
        n = len(frame)

        def relative_volume(i: int) -> float:
            if volumes is None or i >= len(volumes) or not np.isfinite(volumes[i]):
                return 0.0
            start = max(0, i - 19)
            window = volumes[start:i + 1]
            finite = window[np.isfinite(window)]
            if finite.size == 0:
                return 0.0
            mean = float(finite.mean())
            return float(volumes[i]) / mean if mean > 0 else 0.0

        for i in range(left, n - right):
            high = highs[i]
            low = lows[i]
            a = atr_values[i] if i < len(atr_values) else np.nan
            if not (np.isfinite(high) and np.isfinite(low) and np.isfinite(a)) or high <= 0 or low <= 0 or a <= 1e-12:
                continue
            left_high = float(np.nanmax(highs[i-left:i]))
            right_high = float(np.nanmax(highs[i+1:i+1+right]))
            left_low = float(np.nanmin(lows[i-left:i]))
            right_low = float(np.nanmin(lows[i+1:i+1+right]))
            known_at = i + right
            pivot_time = str(times[i]) if times is not None else None
            known_time = str(times[known_at]) if times is not None and known_at < n else None
            rv = relative_volume(i)
            if high >= left_high and high >= right_high:
                prominence = max(0.0, float(high) - max(left_low, right_low)) / float(a)
                if prominence >= min_prominence_atr:
                    points.append({
                        "kind": "HIGH", "index": i, "known_at_index": known_at,
                        "price": float(high), "prominence_atr": prominence,
                        "relative_volume": rv, "timeframe": timeframe,
                        "pivot_time": pivot_time, "known_time": known_time,
                    })
            if low <= left_low and low <= right_low:
                prominence = max(0.0, min(left_high, right_high) - float(low)) / float(a)
                if prominence >= min_prominence_atr:
                    points.append({
                        "kind": "LOW", "index": i, "known_at_index": known_at,
                        "price": float(low), "prominence_atr": prominence,
                        "relative_volume": rv, "timeframe": timeframe,
                        "pivot_time": pivot_time, "known_time": known_time,
                    })
        points.sort(key=lambda x: int(x.get("index", 0)))
        return points[-max(int(max_points), 1):]

    @staticmethod
    def _alternating_legs(
        points: Sequence[Mapping[str, Any]], max_legs: int
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        compressed: list[dict[str, Any]] = []
        for raw in sorted((dict(p) for p in points), key=lambda x: int(x.get("index", 0))):
            kind = str(raw.get("kind") or "").upper()
            if kind not in {"HIGH", "LOW"}:
                continue
            if not compressed or str(compressed[-1].get("kind")) != kind:
                compressed.append(raw)
                continue
            if kind == "HIGH" and float(raw.get("price", 0.0)) >= float(compressed[-1].get("price", 0.0)):
                compressed[-1] = raw
            elif kind == "LOW" and float(raw.get("price", 0.0)) <= float(compressed[-1].get("price", 0.0)):
                compressed[-1] = raw
        legs = [(compressed[i - 1], compressed[i]) for i in range(1, len(compressed))]
        return legs[-max(int(max_legs), 1):]

    @classmethod
    def _pivot_refs(
        cls,
        points: Sequence[Mapping[str, Any]],
        *,
        current_price: float,
        atr_value: float,
        max_distance_atr: float,
        bars: int,
    ) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        for point in points:
            price = cls._finite(point.get("price"), 0.0)
            if price <= 0:
                continue
            distance = abs(price - current_price) / max(atr_value, 1e-12)
            if distance > max_distance_atr:
                continue
            tf = str(point.get("timeframe") or "UNKNOWN")
            kind = str(point.get("kind") or "UNKNOWN")
            index = int(point.get("index", 0))
            refs.append({
                "price": price,
                "method": "PRICE_REACTION",
                "timeframe": tf,
                "source": f"{tf}_CONFIRMED_REACTION_{kind}",
                "evidence_key": f"REACTION:{tf}:{kind}:{point.get('pivot_time') or index}",
                "independence_key": f"REACTION:{tf}:{kind}:{point.get('pivot_time') or index}",
                "pivot_kind": kind,
                "anchor_index": index,
                "prominence_atr": cls._finite(point.get("prominence_atr"), 0.0),
                "relative_volume": cls._finite(point.get("relative_volume"), 0.0),
                "age_bars": max(bars - 1 - index, 0),
                "pivot_time": point.get("pivot_time"),
                "known_time": point.get("known_time"),
                "distance_atr": distance,
            })
        return refs

    @classmethod
    def _ema_refs(
        cls,
        frame: pd.DataFrame,
        *,
        timeframe: str,
        current_price: float,
        atr_value: float,
        max_distance_atr: float,
    ) -> list[dict[str, Any]]:
        if frame is None or frame.empty or "close" not in frame.columns:
            return []
        closes = pd.to_numeric(frame["close"], errors="coerce").dropna()
        refs: list[dict[str, Any]] = []
        for span in (20, 50, 200):
            if len(closes) < span:
                continue
            value = cls._finite(closes.ewm(span=span, adjust=False).mean().iloc[-1], 0.0)
            if value <= 0:
                continue
            distance = abs(value - current_price) / max(atr_value, 1e-12)
            if distance > max_distance_atr:
                continue
            refs.append({
                "price": value,
                "method": "DYNAMIC_EMA",
                "timeframe": timeframe,
                "source": f"{timeframe}_EMA{span}",
                "evidence_key": f"EMA:{timeframe}:{span}",
                "independence_key": f"EMA:{timeframe}:{span}",
                "span": span,
                "distance_atr": distance,
            })
        return refs

    @classmethod
    def _calendar_refs(
        cls,
        daily: pd.DataFrame,
        h4: pd.DataFrame,
        *,
        event_time: object,
        current_price: float,
        atr_value: float,
        max_distance_atr: float,
    ) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        cutoff = cls._time(event_time)

        def add(price: Any, source: str, timeframe: str) -> None:
            value = cls._finite(price, 0.0)
            if value <= 0:
                return
            distance = abs(value - current_price) / max(atr_value, 1e-12)
            if distance > max_distance_atr:
                return
            method = "HTF_REFERENCE" if source.startswith("PREVIOUS_") else "SESSION_REFERENCE"
            refs.append({
                "price": value, "method": method, "timeframe": timeframe,
                "source": source, "evidence_key": f"HTF:{source}",
                "independence_key": f"HTF:{source}", "distance_atr": distance,
            })

        if daily is not None and not daily.empty:
            d = daily.copy()
            time_col = cls._time_col(d)
            if time_col is not None:
                d["_t"] = pd.to_datetime(d[time_col], errors="coerce", utc=True).dt.tz_convert(None)
                d = d.loc[d["_t"] <= cutoff]
            if not d.empty:
                previous_day = d.iloc[-1]
                add(previous_day.get("high"), "PREVIOUS_DAY_HIGH", "1D")
                add(previous_day.get("low"), "PREVIOUS_DAY_LOW", "1D")

                d = d.copy()
                if "_t" not in d.columns:
                    d["_t"] = pd.to_datetime(d[time_col], errors="coerce", utc=True).dt.tz_convert(None)
                current_week = (int(cutoff.isocalendar().year), int(cutoff.isocalendar().week))
                week_key = d["_t"].map(lambda x: (int(x.isocalendar().year), int(x.isocalendar().week)))
                prior_week = d.loc[week_key.map(lambda x: x < current_week)]
                if not prior_week.empty:
                    prior_keys = prior_week["_t"].map(lambda x: (int(x.isocalendar().year), int(x.isocalendar().week)))
                    key = prior_keys.iloc[-1]
                    block = prior_week.loc[prior_keys == key]
                    add(pd.to_numeric(block["high"], errors="coerce").max(), "PREVIOUS_WEEK_HIGH", "1W")
                    add(pd.to_numeric(block["low"], errors="coerce").min(), "PREVIOUS_WEEK_LOW", "1W")

                month_key = d["_t"].dt.to_period("M")
                current_month = cutoff.to_period("M")
                prior_month = d.loc[month_key < current_month]
                if not prior_month.empty:
                    prior_keys = prior_month["_t"].dt.to_period("M")
                    key = prior_keys.iloc[-1]
                    block = prior_month.loc[prior_keys == key]
                    add(pd.to_numeric(block["high"], errors="coerce").max(), "PREVIOUS_MONTH_HIGH", "1M")
                    add(pd.to_numeric(block["low"], errors="coerce").min(), "PREVIOUS_MONTH_LOW", "1M")

        if h4 is not None and not h4.empty:
            work = h4.copy()
            time_col = cls._time_col(work)
            if time_col is not None:
                work["_t"] = pd.to_datetime(work[time_col], errors="coerce", utc=True).dt.tz_convert(None)
                work = work.loc[work["_t"] <= cutoff]
            if not work.empty:
                iso = cutoff.isocalendar()
                week = work.loc[work["_t"].map(
                    lambda x: (int(x.isocalendar().year), int(x.isocalendar().week)) == (int(iso.year), int(iso.week))
                )]
                if not week.empty:
                    add(pd.to_numeric(week["high"], errors="coerce").max(), "WEEK_TO_DATE_HIGH", "1W")
                    add(pd.to_numeric(week["low"], errors="coerce").min(), "WEEK_TO_DATE_LOW", "1W")
                    monday = week.loc[week["_t"].dt.weekday == 0]
                    if not monday.empty:
                        add(pd.to_numeric(monday["high"], errors="coerce").max(), "MONDAY_HIGH", "1W")
                        add(pd.to_numeric(monday["low"], errors="coerce").min(), "MONDAY_LOW", "1W")
                month = work.loc[work["_t"].dt.to_period("M") == cutoff.to_period("M")]
                if not month.empty:
                    add(pd.to_numeric(month["high"], errors="coerce").max(), "MONTH_TO_DATE_HIGH", "1M")
                    add(pd.to_numeric(month["low"], errors="coerce").min(), "MONTH_TO_DATE_LOW", "1M")
        return refs

    @classmethod
    def _fib_refs(
        cls,
        legs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
        *,
        timeframe: str,
        current_price: float,
        atr_value: float,
        max_distance_atr: float,
    ) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        retracements = (0.382, 0.5, 0.618, 0.786)
        # Fraction-of-leg projections beyond the completed endpoint.  0.382/0.5
        # are deliberately retained because practitioners often use these as
        # first price-discovery decision areas; 1.272/1.618 cover extensions.
        projections = (0.382, 0.5, 0.618, 1.0, 1.272, 1.618, 2.0, 2.618)
        for leg_no, (start, end) in enumerate(reversed(list(legs)), start=1):
            p0 = cls._finite(start.get("price"), 0.0)
            p1 = cls._finite(end.get("price"), 0.0)
            if p0 <= 0 or p1 <= 0 or p0 == p1:
                continue
            up = p1 > p0
            size = abs(p1 - p0)
            anchor = f"{timeframe}:LEG{leg_no}:{start.get('pivot_time') or start.get('index')}-{end.get('pivot_time') or end.get('index')}"
            for ratio in retracements:
                price = p1 - ratio * size if up else p1 + ratio * size
                distance = abs(price - current_price) / max(atr_value, 1e-12)
                if distance <= max_distance_atr:
                    refs.append({
                        "price": float(price), "method": "FIBONACCI", "timeframe": timeframe,
                        "source": f"{timeframe}_FIB_RETRACE_{ratio:.3f}",
                        "evidence_key": f"FIB:{anchor}:RETRACE:{ratio:.3f}",
                        "independence_key": f"FIB:{anchor}:RETRACEMENT",
                        "fib_kind": "RETRACEMENT", "ratio": ratio, "anchor": anchor,
                        "leg_direction": "UP" if up else "DOWN", "distance_atr": distance,
                        "is_projection": False,
                    })
            for ratio in projections:
                price = p1 + ratio * size if up else p1 - ratio * size
                distance = abs(price - current_price) / max(atr_value, 1e-12)
                if distance <= max_distance_atr:
                    refs.append({
                        "price": float(price), "method": "FIBONACCI", "timeframe": timeframe,
                        "source": f"{timeframe}_FIB_PROJECTION_{ratio:.3f}",
                        "evidence_key": f"FIB:{anchor}:PROJECTION:{ratio:.3f}",
                        "independence_key": f"FIB:{anchor}:PROJECTION",
                        "fib_kind": "PROJECTION", "ratio": ratio, "anchor": anchor,
                        "leg_direction": "UP" if up else "DOWN", "distance_atr": distance,
                        "is_projection": True,
                    })
        return refs

    @classmethod
    def _touch_reaction_metrics(
        cls,
        frame: pd.DataFrame,
        *,
        low: float,
        high: float,
        lookback: int,
        horizon: int,
        meaningful_reaction_atr: float,
        invalidation_close_buffer_atr: float = 0.15,
        atr_series: Optional[pd.Series] = None,
    ) -> dict[str, Any]:
        """Evaluate historical touches using NumPy arrays, not per-row pandas.

        This runs once per candidate zone, so avoiding ``frame.iloc`` inside the
        scan is critical for multi-year backtests.
        """
        if frame is None or frame.empty or len(frame) < 3:
            return {
                "touch_count": 0, "meaningful_reaction_count": 0,
                "reaction_rate": 0.0, "median_reaction_atr": 0.0,
                "max_reaction_atr": 0.0, "support_reaction_count": 0,
                "resistance_reaction_count": 0, "mixed_reaction_count": 0,
            }
        highs = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float, copy=False)
        lows = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float, copy=False)
        closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float, copy=False)
        atr_values = (
            pd.to_numeric(atr_series, errors="coerce").to_numpy(dtype=float, copy=False)
            if atr_series is not None
            else cls._atr(frame).to_numpy(dtype=float, copy=False)
        )
        n = len(frame)
        start = max(1, n - max(int(lookback), 1))
        reactions: list[float] = []
        roles: list[str] = []
        center = (low + high) / 2.0

        # NumPy touch discovery: find all bars intersecting the zone and keep
        # only the first bar of each contiguous touch episode.  This is
        # equivalent to the old per-row loop but avoids scanning up to 720 bars
        # in Python for every candidate zone.
        scan_lows = lows[start:n]
        scan_highs = highs[start:n]
        touch_mask = (
            np.isfinite(scan_lows)
            & np.isfinite(scan_highs)
            & (scan_lows <= high)
            & (scan_highs >= low)
        )
        touch_indices = np.flatnonzero(touch_mask) + start
        if touch_indices.size:
            first_mask = np.r_[True, np.diff(touch_indices) > 1]
            episodes = touch_indices[first_mask].astype(int).tolist()
        else:
            episodes = []

        for i in episodes:
            previous_close = closes[i - 1] if np.isfinite(closes[i - 1]) else center
            end = min(n - 1, i + max(int(horizon), 1))
            a = atr_values[i] if i < len(atr_values) and np.isfinite(atr_values[i]) else 0.0
            a = max(float(a), 1e-12)
            close_buffer = max(float(invalidation_close_buffer_atr), 0.0) * a

            # A level only "worked" if the reaction happened before price was
            # accepted through the far edge.  The previous implementation took
            # the max excursion over the whole horizon even after a decisive
            # break, which made ordinary/random levels look historically
            # successful.  A close beyond the zone plus a small ATR buffer is
            # used as causal invalidation; wick-throughs alone are tolerated.
            eval_end = end
            if previous_close > high:
                role = "SUPPORT"
                future_closes = closes[i:end + 1]
                invalid = np.flatnonzero(np.isfinite(future_closes) & (future_closes < (low - close_buffer)))
                if invalid.size:
                    eval_end = i + max(int(invalid[0]) - 1, 0)
                if eval_end < i:
                    reaction = 0.0
                else:
                    future_high = float(np.nanmax(highs[i:eval_end + 1]))
                    reaction = max(0.0, future_high - high) / a
            elif previous_close < low:
                role = "RESISTANCE"
                future_closes = closes[i:end + 1]
                invalid = np.flatnonzero(np.isfinite(future_closes) & (future_closes > (high + close_buffer)))
                if invalid.size:
                    eval_end = i + max(int(invalid[0]) - 1, 0)
                if eval_end < i:
                    reaction = 0.0
                else:
                    future_low = float(np.nanmin(lows[i:eval_end + 1]))
                    reaction = max(0.0, low - future_low) / a
            else:
                # When price was already inside the zone before the touch we
                # cannot infer a clean support/resistance approach.  Keep it as
                # MIXED context but do not let it contribute directional major
                # significance.
                future_high = float(np.nanmax(highs[i:end + 1]))
                future_low = float(np.nanmin(lows[i:end + 1]))
                reaction = max(max(0.0, future_high - high), max(0.0, low - future_low)) / a
                role = "MIXED"
            reactions.append(float(reaction))
            roles.append(role)
        meaningful_values = [x for x in reactions if x >= meaningful_reaction_atr]
        meaningful = len(meaningful_values)
        touch_count = len(episodes)

        support_values = [
            value for role, value in zip(roles, reactions)
            if role == "SUPPORT" and value >= meaningful_reaction_atr
        ]
        resistance_values = [
            value for role, value in zip(roles, reactions)
            if role == "RESISTANCE" and value >= meaningful_reaction_atr
        ]
        mixed_values = [
            value for role, value in zip(roles, reactions)
            if role == "MIXED" and value >= meaningful_reaction_atr
        ]
        support_touches = sum(1 for role in roles if role == "SUPPORT")
        resistance_touches = sum(1 for role in roles if role == "RESISTANCE")
        mixed_touches = sum(1 for role in roles if role == "MIXED")

        return {
            "touch_count": touch_count,
            "meaningful_reaction_count": meaningful,
            "reaction_rate": meaningful / touch_count if touch_count else 0.0,
            "median_reaction_atr": float(np.median(meaningful_values)) if meaningful_values else 0.0,
            "max_reaction_atr": max(meaningful_values) if meaningful_values else 0.0,
            "support_touch_count": support_touches,
            "resistance_touch_count": resistance_touches,
            "mixed_touch_count": mixed_touches,
            "support_reaction_count": len(support_values),
            "resistance_reaction_count": len(resistance_values),
            "mixed_reaction_count": len(mixed_values),
            "support_reaction_rate": len(support_values) / support_touches if support_touches else 0.0,
            "resistance_reaction_rate": len(resistance_values) / resistance_touches if resistance_touches else 0.0,
            "support_median_reaction_atr": float(np.median(support_values)) if support_values else 0.0,
            "resistance_median_reaction_atr": float(np.median(resistance_values)) if resistance_values else 0.0,
            "last_touch_age_bars": (n - 1 - episodes[-1]) if episodes else None,
            "fresh": bool(touch_count <= 1),
            "overtested": bool(touch_count >= 5 and (meaningful / touch_count if touch_count else 0.0) < 0.50),
        }

    def _reaction_quality(self, zone: Mapping[str, Any]) -> str:
        count = int(zone.get("meaningful_reaction_count", 0))
        rate = self._finite(zone.get("reaction_rate"), 0.0)
        median = self._finite(zone.get("median_reaction_atr"), 0.0)
        pivot_count = int(zone.get("reaction_anchor_count", 0))
        pivot_median = self._finite(zone.get("reaction_anchor_prominence_median"), 0.0)
        if (
            count >= 3 and rate >= 0.50 and median >= self.config.meaningful_reaction_atr
        ) or (
            pivot_count >= 3 and pivot_median >= self.config.meaningful_reaction_atr
        ):
            return "ROBUST"
        if (
            count >= 2 and median >= self.config.meaningful_reaction_atr
        ) or (
            pivot_count >= 2 and pivot_median >= self.config.meaningful_reaction_atr
        ):
            return "VALIDATED"
        if count >= 1 or pivot_count >= 1:
            return "OBSERVED"
        return "NONE"

    @staticmethod
    def _reference_structural_role(reference: Mapping[str, Any]) -> str:
        """Return the observed S/R role encoded by a raw reference.

        HIGH references are resistance-origin facts and LOW references are
        support-origin facts. Fibonacci / EMA references intentionally have no
        intrinsic role. The current location of price must never silently
        rewrite an old resistance into support (or vice versa).
        """
        pivot_kind = str(reference.get("pivot_kind") or "").upper()
        if pivot_kind == "HIGH":
            return "RESISTANCE"
        if pivot_kind == "LOW":
            return "SUPPORT"

        source = str(reference.get("source") or "").upper()
        if source.endswith("_HIGH"):
            return "RESISTANCE"
        if source.endswith("_LOW"):
            return "SUPPORT"
        return "UNKNOWN"

    @classmethod
    def _entry_role_facts(cls, zone: Mapping[str, Any]) -> dict[str, Any]:
        """Describe whether the zone has actually behaved as its current role.

        ``zone.side`` is only a location fact (below/above current price). It is
        not proof that the market has accepted that S/R role. A former
        resistance sitting below price is therefore confirmation-only until
        support behaviour has actually been observed.

        This is a boolean/raw-count contract, never a probability or score.
        """
        side = str(zone.get("side") or "").upper()
        references = [
            item for item in (zone.get("references") or [])
            if isinstance(item, Mapping)
        ]
        support_anchor_count = sum(
            cls._reference_structural_role(item) == "SUPPORT"
            for item in references
        )
        resistance_anchor_count = sum(
            cls._reference_structural_role(item) == "RESISTANCE"
            for item in references
        )
        support_reactions = int(zone.get("support_reaction_count", 0) or 0)
        resistance_reactions = int(zone.get("resistance_reaction_count", 0) or 0)

        if side == "SUPPORT":
            same_reactions = support_reactions
            opposite_reactions = resistance_reactions
            same_anchors = support_anchor_count
            opposite_anchors = resistance_anchor_count
            same_role = "SUPPORT"
            opposite_role = "RESISTANCE"
        elif side == "RESISTANCE":
            same_reactions = resistance_reactions
            opposite_reactions = support_reactions
            same_anchors = resistance_anchor_count
            opposite_anchors = support_anchor_count
            same_role = "RESISTANCE"
            opposite_role = "SUPPORT"
        else:
            same_reactions = 0
            opposite_reactions = 0
            same_anchors = 0
            opposite_anchors = 0
            same_role = "UNKNOWN"
            opposite_role = "UNKNOWN"

        same_role_observed = bool(same_reactions > 0 or same_anchors > 0)
        opposite_role_observed = bool(opposite_reactions > 0 or opposite_anchors > 0)
        return {
            "entry_role": same_role,
            "opposite_role": opposite_role,
            "entry_role_reaction_count": same_reactions,
            "opposite_role_reaction_count": opposite_reactions,
            "entry_role_anchor_count": same_anchors,
            "opposite_role_anchor_count": opposite_anchors,
            "entry_role_proven": same_role_observed,
            "opposite_role_observed": opposite_role_observed,
            "entry_role_confirmation_required": bool(
                opposite_role_observed and not same_role_observed
            ),
            "entry_role_evidence_available": bool(
                same_role_observed or opposite_role_observed
            ),
        }

    def _zone_kind(self, zone: Mapping[str, Any]) -> str:
        reaction_quality = str(zone.get("reaction_quality") or "NONE")
        methods = set(zone.get("methods") or [])
        projection_only = bool(zone.get("projection_only"))
        contains_projection = bool(zone.get("contains_projection"))
        has_historical_anchor = bool(methods & {"PRICE_REACTION", "HTF_REFERENCE"})
        if projection_only or (contains_projection and not has_historical_anchor and reaction_quality == "NONE"):
            return "PRICE_DISCOVERY_PROJECTION"
        if reaction_quality in {"ROBUST", "VALIDATED"}:
            return "HISTORICAL_REACTION"
        if "PRICE_REACTION" in methods or "HTF_REFERENCE" in methods:
            return "CONFIRMED_STRUCTURE"
        if methods & {"DYNAMIC_EMA", "FIBONACCI"} and int(zone.get("independent_evidence_count", 0)) >= 2:
            return "DYNAMIC_CONFLUENCE"
        return "WEAK_REFERENCE"

    def _grade_zone(self, zone: Mapping[str, Any]) -> str:
        reaction_quality = str(zone.get("reaction_quality") or "NONE")
        kind = str(zone.get("zone_kind") or "WEAK_REFERENCE")
        timeframe_count = int(zone.get("timeframe_count", 0))
        method_count = int(zone.get("method_count", 0))
        htf_refs = int(zone.get("htf_reference_count", 0))
        reaction_anchors = int(zone.get("reaction_anchor_count", 0))
        max_prominence = self._finite(zone.get("reaction_anchor_prominence_max"), 0.0)
        confluence = int(zone.get("non_reaction_confluence_count", 0))
        role_reversal = bool(zone.get("role_reversal_observed"))
        if bool(zone.get("overtested")) and reaction_quality not in {"ROBUST", "VALIDATED"}:
            return "WEAK"
        if kind == "PRICE_DISCOVERY_PROJECTION":
            return "NORMAL"
        if reaction_quality == "ROBUST" and (
            timeframe_count >= 2 or htf_refs >= 1 or role_reversal
        ):
            return "PRIMARY"
        if reaction_quality in {"ROBUST", "VALIDATED"}:
            return "STRONG"
        if (
            reaction_anchors >= 1
            and max_prominence >= self.config.strong_reaction_atr
            and confluence >= 1
        ):
            return "STRONG"
        if reaction_quality == "OBSERVED":
            return "NORMAL"
        if kind == "CONFIRMED_STRUCTURE" and (confluence >= 1 or htf_refs >= 1):
            return "NORMAL"
        if kind == "DYNAMIC_CONFLUENCE" and (
            timeframe_count >= 2 or method_count >= 2 or bool(zone.get("multi_anchor_fibonacci_confluence"))
        ):
            return "NORMAL"
        return "WEAK"

    def _structural_significance(self, zone: Mapping[str, Any]) -> tuple[str, list[str]]:
        """Classify trading significance without pretending it is a probability.

        The key distinction is:

        * a confirmed pivot / prior reaction proves that structure exists;
        * only repeated, side-relevant realized reactions prove that the zone
          is important enough to *block* a trade path.

        EMA/Fibonacci/calendar confluence may strengthen the interpretation but
        can never by itself create a MAJOR obstacle.  This keeps target-side
        logic close to discretionary practice: minor resistance may be a TP or
        management checkpoint, while only genuinely major structure inside 1R
        vetoes the setup.
        """
        side = str(zone.get("side") or "").upper()
        touches = int(zone.get("touch_count", 0) or 0)
        overall_rate = self._finite(zone.get("reaction_rate"), 0.0)
        support_reactions = int(zone.get("support_reaction_count", 0) or 0)
        resistance_reactions = int(zone.get("resistance_reaction_count", 0) or 0)
        directional_reactions = (
            resistance_reactions if side == "RESISTANCE"
            else support_reactions if side == "SUPPORT"
            else max(support_reactions, resistance_reactions)
        )
        directional_rate = (
            self._finite(zone.get("resistance_reaction_rate"), overall_rate) if side == "RESISTANCE"
            else self._finite(zone.get("support_reaction_rate"), overall_rate) if side == "SUPPORT"
            else overall_rate
        )
        directional_median = (
            self._finite(zone.get("resistance_median_reaction_atr"), 0.0) if side == "RESISTANCE"
            else self._finite(zone.get("support_median_reaction_atr"), 0.0) if side == "SUPPORT"
            else self._finite(zone.get("median_reaction_atr"), 0.0)
        )
        opposite_reactions = (
            support_reactions if side == "RESISTANCE"
            else resistance_reactions if side == "SUPPORT"
            else min(support_reactions, resistance_reactions)
        )

        refs = [x for x in (zone.get("references") or []) if isinstance(x, Mapping)]
        aligned_kind = "HIGH" if side == "RESISTANCE" else "LOW" if side == "SUPPORT" else ""
        aligned_price_refs = [
            x for x in refs
            if str(x.get("method") or "").upper() == "PRICE_REACTION"
            and (not aligned_kind or str(x.get("pivot_kind") or "").upper() == aligned_kind)
        ]
        aligned_timeframes = {str(x.get("timeframe") or "").upper() for x in aligned_price_refs}
        htf_aligned = [x for x in aligned_price_refs if str(x.get("timeframe") or "").upper() in {"1D", "1W"}]
        max_aligned_prominence = max(
            (self._finite(x.get("prominence_atr"), 0.0) for x in aligned_price_refs),
            default=0.0,
        )
        multi_tf_price_structure = len(aligned_timeframes) >= 2
        role_reversal = bool(zone.get("role_reversal_observed"))
        overtested = bool(zone.get("overtested"))
        confluence = int(zone.get("non_reaction_confluence_count", 0) or 0)

        evidence: list[str] = []
        if directional_reactions:
            evidence.append(f"DIRECTIONAL_REACTIONS_{directional_reactions}")
        if directional_rate > 0:
            evidence.append(f"DIRECTIONAL_REACTION_RATE_{directional_rate:.2f}")
        if directional_median > 0:
            evidence.append(f"DIRECTIONAL_MEDIAN_REACTION_{directional_median:.2f}ATR")
        if htf_aligned:
            evidence.append(f"HTF_ALIGNED_PIVOTS_{len(htf_aligned)}")
        if multi_tf_price_structure:
            evidence.append("MULTI_TIMEFRAME_PRICE_STRUCTURE")
        if role_reversal:
            evidence.append("ROLE_REVERSAL")
        if overtested:
            evidence.append("OVERTESTED")

        # Primary MAJOR path: repeated realized rejection/hold behavior on the
        # same side as the current zone.  Generic touch count is not enough.
        realized_major = bool(
            directional_reactions >= self.config.major_min_directional_reactions
            and directional_rate >= self.config.major_min_reaction_rate
            and directional_median >= self.config.major_min_median_reaction_atr
            and not overtested
        )

        # A fresh HTF level can still be major before it accumulates many future
        # retests, but require unusually strong, aligned price structure.  EMA,
        # Fib and calendar references are allowed only as supporting context.
        anchor_major = bool(
            len(htf_aligned) >= 1
            and len(aligned_price_refs) >= 2
            and multi_tf_price_structure
            and max_aligned_prominence >= self.config.major_anchor_only_min_prominence_atr
            and directional_reactions >= 2
            and directional_rate >= self.config.major_min_reaction_rate
            and directional_median >= self.config.major_min_median_reaction_atr
            and (role_reversal or len(htf_aligned) >= 2)
            and not overtested
        )

        if realized_major or anchor_major:
            evidence.append("MAJOR_REALIZED_REACTION" if realized_major else "MAJOR_HTF_STRUCTURE")
            return "MAJOR", evidence

        # INTERMEDIATE zones are real structure and deserve TP/management
        # attention, but must not hard-veto a trade merely because they exist.
        intermediate = bool(
            (directional_reactions >= 1 and directional_median >= self.config.meaningful_reaction_atr)
            or len(htf_aligned) >= 1
            or (len(aligned_price_refs) >= 2 and max_aligned_prominence >= self.config.strong_reaction_atr)
            or (role_reversal and opposite_reactions >= 1)
        )
        if intermediate:
            evidence.append("INTERMEDIATE_STRUCTURE")
            return "INTERMEDIATE", evidence

        # Pure EMA/Fib/session overlap, single weak pivots and unproven levels
        # remain MINOR.  They are useful as tactical targets/checkpoints only.
        if confluence > 0:
            evidence.append(f"AUX_CONFLUENCE_{confluence}")
        return "MINOR", evidence

    @staticmethod
    def _priority_score(zone: Mapping[str, Any]) -> float:
        """Deterministic sorting proxy; intentionally not a probability."""
        reaction_rank = {"NONE": 0.0, "OBSERVED": 4.0, "VALIDATED": 8.0, "ROBUST": 12.0}
        score = reaction_rank.get(str(zone.get("reaction_quality") or "NONE"), 0.0)
        score += min(float(zone.get("reaction_anchor_count", 0)), 4.0) * 1.25
        score += min(float(zone.get("htf_reference_count", 0)), 3.0) * 0.75
        score += min(float(zone.get("non_reaction_confluence_count", 0)), 5.0) * 0.45
        score += 0.75 if zone.get("multi_timeframe_ema_confluence") else 0.0
        score += 0.75 if zone.get("multi_anchor_fibonacci_confluence") else 0.0
        score += 0.50 if zone.get("role_reversal_observed") else 0.0
        score -= 1.0 if zone.get("overtested") else 0.0
        return round(max(score, 0.0), 4)

    def _history_frames(
        self,
        *,
        frame: pd.DataFrame,
        daily_frame: pd.DataFrame,
        event_time: object,
        as_of_index: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        local_h4 = pd.DataFrame()
        local_daily = pd.DataFrame()
        if self.history is not None:
            local_h4 = self.history.snapshot(
                "4H", as_of=event_time, max_bars=self.config.h4_history_bars, copy_result=False
            )
            local_daily = self.history.snapshot(
                "1D", as_of=event_time, max_bars=self.config.daily_history_bars, copy_result=False
            )
        # Fallback for standalone/unit callers without a populated causal store.
        # Do not allocate/cut the local sliding frames when remembered history
        # already exists.
        if local_h4.empty:
            local_h4 = frame.iloc[: as_of_index + 1] if frame is not None and not frame.empty else pd.DataFrame()
            local_h4 = self._cutoff_frame(local_h4, event_time)
        if local_daily.empty:
            local_daily = self._cutoff_frame(daily_frame, event_time)
        if len(local_h4) > self.config.h4_history_bars:
            local_h4 = local_h4.iloc[-self.config.h4_history_bars:]
        if len(local_daily) > self.config.daily_history_bars:
            local_daily = local_daily.iloc[-self.config.daily_history_bars:]

        daily_last = ""
        if not local_daily.empty:
            tc = self._time_col(local_daily)
            if tc is not None:
                daily_last = str(local_daily.iloc[-1].get(tc))
        weekly_key = (len(local_daily), daily_last)
        if weekly_key == self._weekly_cache_key and not self._weekly_cache.empty:
            weekly = self._weekly_cache
        else:
            weekly = self._resample_weekly(local_daily)
            if len(weekly) > self.config.weekly_history_bars:
                weekly = weekly.iloc[-self.config.weekly_history_bars:].reset_index(drop=True)
            self._weekly_cache_key = weekly_key
            self._weekly_cache = weekly
        return local_h4, local_daily, weekly

    def build_map(self, *, frame: pd.DataFrame, daily_frame: pd.DataFrame,
                  as_of_index: int, event_time: str, current_atr: float,
                  swing_highs: Sequence[Mapping[str, Any]] | None = None,
                  swing_lows: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
        if self.config.construction_mode.upper() == "LEGACY":
            return self._build_map_legacy(
                frame=frame, daily_frame=daily_frame, as_of_index=as_of_index,
                event_time=event_time, current_atr=current_atr,
                swing_highs=swing_highs, swing_lows=swing_lows,
            )
        if self.config.construction_mode.upper() != "STRUCTURE_FIRST":
            raise ValueError(f"Unknown S/R construction mode: {self.config.construction_mode}")
        from .structure_first import build_structure_first_map
        return build_structure_first_map(
            self, frame=frame, daily_frame=daily_frame,
            as_of_index=as_of_index, event_time=event_time,
            current_atr=current_atr, swing_highs=swing_highs, swing_lows=swing_lows,
        )

    def _build_map_legacy(
        self,
        *,
        frame: pd.DataFrame,
        daily_frame: pd.DataFrame,
        as_of_index: int,
        event_time: str,
        current_atr: float,
        swing_highs: Sequence[Mapping[str, Any]] | None = None,
        swing_lows: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if frame is None or frame.empty or as_of_index < 0 or as_of_index >= len(frame):
            return {"engine_version": SR_ENGINE_VERSION, "zones": [], "ai_context": {}}
        h4, daily, weekly = self._history_frames(
            frame=frame, daily_frame=daily_frame, event_time=event_time, as_of_index=as_of_index,
        )
        if h4.empty:
            return {"engine_version": SR_ENGINE_VERSION, "zones": [], "ai_context": {}}
        current_price = self._finite(h4.iloc[-1].get("close"), 0.0)
        current_atr = max(self._finite(current_atr, 0.0), 1e-12)
        if current_price <= 0:
            return {"engine_version": SR_ENGINE_VERSION, "zones": [], "ai_context": {}}

        h4_points = self._confirmed_pivots(
            h4, timeframe="4H", left=self.config.h4_pivot_left,
            right=self.config.h4_pivot_right,
            min_prominence_atr=self.config.h4_min_prominence_atr,
            max_points=self.config.max_h4_pivots,
        )
        daily_points = self._confirmed_pivots(
            daily, timeframe="1D", left=self.config.daily_pivot_left,
            right=self.config.daily_pivot_right,
            min_prominence_atr=self.config.daily_min_prominence_atr,
            max_points=self.config.max_daily_pivots,
        )
        weekly_points = self._confirmed_pivots(
            weekly, timeframe="1W", left=self.config.weekly_pivot_left,
            right=self.config.weekly_pivot_right,
            min_prominence_atr=self.config.weekly_min_prominence_atr,
            max_points=self.config.max_weekly_pivots,
        )

        refs: list[dict[str, Any]] = []
        refs.extend(self._pivot_refs(
            h4_points, current_price=current_price, atr_value=current_atr,
            max_distance_atr=self.config.max_reference_distance_atr, bars=len(h4),
        ))
        refs.extend(self._pivot_refs(
            daily_points, current_price=current_price, atr_value=current_atr,
            max_distance_atr=self.config.max_reference_distance_atr, bars=len(daily),
        ))
        refs.extend(self._pivot_refs(
            weekly_points, current_price=current_price, atr_value=current_atr,
            max_distance_atr=self.config.max_reference_distance_atr, bars=len(weekly),
        ))
        refs.extend(self._calendar_refs(
            daily, h4, event_time=event_time, current_price=current_price,
            atr_value=current_atr, max_distance_atr=self.config.max_reference_distance_atr,
        ))
        for tf, source in (("4H", h4), ("1D", daily), ("1W", weekly)):
            refs.extend(self._ema_refs(
                source, timeframe=tf, current_price=current_price, atr_value=current_atr,
                max_distance_atr=self.config.max_reference_distance_atr,
            ))

        fib_specs = (
            (h4_points, "4H", self.config.fib_h4_legs),
            (daily_points, "1D", self.config.fib_daily_legs),
            (weekly_points, "1W", self.config.fib_weekly_legs),
        )
        for points, tf, max_legs in fib_specs:
            refs.extend(self._fib_refs(
                self._alternating_legs(points, max_legs), timeframe=tf,
                current_price=current_price, atr_value=current_atr,
                max_distance_atr=self.config.max_reference_distance_atr,
            ))

        if not refs:
            return {"engine_version": SR_ENGINE_VERSION, "zones": [], "ai_context": {}}

        tolerance = max(current_atr * self.config.cluster_tolerance_atr, current_price * 1e-5)
        clusters: list[dict[str, Any]] = []
        for ref in sorted(refs, key=lambda x: float(x["price"])):
            price = float(ref["price"])
            matched: Optional[dict[str, Any]] = None
            distance = float("inf")
            for cluster in clusters:
                d = abs(price - float(cluster["center"]))
                if d <= tolerance and d < distance:
                    matched = cluster
                    distance = d
            if matched is None:
                clusters.append({"center": price, "prices": [price], "references": [dict(ref)]})
            else:
                matched["prices"].append(price)
                matched["references"].append(dict(ref))
                # Median-like robust center is less sensitive to many same-family refs.
                matched["center"] = float(pd.Series(matched["prices"]).median())

        atr_series = self._atr(h4)
        zones: list[dict[str, Any]] = []
        for cluster in clusters:
            center = float(cluster["center"])
            prices = [float(x) for x in cluster["prices"]]
            references = list(cluster["references"])
            half_width = max(
                current_atr * self.config.zone_half_width_atr,
                (max(prices) - min(prices)) / 2.0 + current_atr * 0.03,
            )
            zone_low = center - half_width
            zone_high = center + half_width
            history_metrics = self._touch_reaction_metrics(
                h4, low=zone_low, high=zone_high,
                lookback=self.config.reaction_scan_bars,
                horizon=self.config.reaction_horizon_bars,
                meaningful_reaction_atr=self.config.meaningful_reaction_atr,
                invalidation_close_buffer_atr=self.config.reaction_invalidation_close_buffer_atr,
                atr_series=atr_series,
            )
            evidence_keys = sorted({str(x.get("evidence_key") or x.get("source") or "") for x in references})
            independence_keys = sorted({str(x.get("independence_key") or x.get("evidence_key") or x.get("source") or "") for x in references})
            methods = sorted({str(x.get("method") or "UNKNOWN") for x in references})
            timeframes = sorted({str(x.get("timeframe") or "UNKNOWN") for x in references})
            reaction_refs = [x for x in references if x.get("method") == "PRICE_REACTION"]
            htf_refs = [x for x in references if x.get("method") == "HTF_REFERENCE"]
            non_reaction_refs = [x for x in references if x.get("method") != "PRICE_REACTION"]
            prominences = [self._finite(x.get("prominence_atr"), 0.0) for x in reaction_refs]
            method_timeframes: dict[str, set[str]] = {}
            for ref in references:
                method_timeframes.setdefault(str(ref.get("method") or "UNKNOWN"), set()).add(str(ref.get("timeframe") or "UNKNOWN"))
            fib_anchors = {str(x.get("anchor")) for x in references if x.get("method") == "FIBONACCI" and x.get("anchor")}
            ema_timeframes = {str(x.get("timeframe")) for x in references if x.get("method") == "DYNAMIC_EMA"}
            projection_refs = [x for x in references if bool(x.get("is_projection"))]
            non_projection_refs = [x for x in references if not bool(x.get("is_projection"))]
            support_pivots = sum(1 for x in reaction_refs if str(x.get("pivot_kind")) == "LOW")
            resistance_pivots = sum(1 for x in reaction_refs if str(x.get("pivot_kind")) == "HIGH")
            zone: dict[str, Any] = {
                "side": "SUPPORT" if center < current_price else "RESISTANCE" if center > current_price else "AT_PRICE",
                "center": center, "zone_low": zone_low, "zone_high": zone_high,
                "distance_atr": abs(center - current_price) / current_atr,
                "methods": methods, "timeframes": timeframes,
                "sources": sorted({str(x.get("source") or "") for x in references}),
                "references": references, "evidence_keys": evidence_keys,
                "independence_keys": independence_keys,
                "evidence_count": len(evidence_keys),
                "independent_evidence_count": len(independence_keys),
                "method_count": len(methods), "timeframe_count": len(timeframes),
                "reaction_anchor_count": len(reaction_refs),
                "reaction_anchor_prominence_max": max(prominences) if prominences else 0.0,
                "reaction_anchor_prominence_median": float(pd.Series(prominences).median()) if prominences else 0.0,
                "reaction_anchor_support_count": support_pivots,
                "reaction_anchor_resistance_count": resistance_pivots,
                "htf_reference_count": len(htf_refs),
                "non_reaction_confluence_count": len({str(x.get("independence_key")) for x in non_reaction_refs}),
                "multi_timeframe_same_method": any(len(v) >= 2 for v in method_timeframes.values()),
                "multi_anchor_fibonacci_confluence": len(fib_anchors) >= 2,
                "multi_timeframe_ema_confluence": len(ema_timeframes) >= 2,
                "projection_only": bool(projection_refs and not non_projection_refs),
                "contains_projection": bool(projection_refs),
                **history_metrics,
            }
            zone.update(self._entry_role_facts(zone))
            # Role reversal requires evidence of meaningful reactions from both sides.
            zone["role_reversal_observed"] = bool(
                int(zone.get("support_reaction_count", 0)) > 0
                and int(zone.get("resistance_reaction_count", 0)) > 0
            ) or bool(support_pivots > 0 and resistance_pivots > 0)
            zone["reaction_quality"] = self._reaction_quality(zone)
            zone["historical_validated"] = zone["reaction_quality"] in {"ROBUST", "VALIDATED"}
            zone["zone_kind"] = self._zone_kind(zone)
            zone["grade"] = self._grade_zone(zone)
            significance, significance_evidence = self._structural_significance(zone)
            zone["structural_significance"] = significance
            zone["significance_evidence"] = significance_evidence
            zone["significance_is_probability"] = False
            zone["entry_eligible"] = bool(
                zone["grade"] in {"NORMAL", "STRONG", "PRIMARY"}
                and zone["zone_kind"] != "PRICE_DISCOVERY_PROJECTION"
                and bool(zone.get("entry_role_evidence_available"))
                and (
                    zone["historical_validated"]
                    or zone["zone_kind"] == "CONFIRMED_STRUCTURE"
                    or (
                        zone["zone_kind"] == "DYNAMIC_CONFLUENCE"
                        and (
                            zone["multi_timeframe_same_method"]
                            or zone["multi_anchor_fibonacci_confluence"]
                            or zone["method_count"] >= 2
                        )
                    )
                )
            )
            # v23.16: passive admission must be anchored by actual same-role
            # structure, not merely by derived EMA/Fib geometry or a historical
            # reaction count. If opposite-role structural anchors outnumber the
            # current role, the zone is contested and may not be traded with a
            # resting limit. This is a raw structural contract, not a score.
            same_role_anchor_count = int(zone.get("entry_role_anchor_count", 0) or 0)
            opposite_role_anchor_count = int(zone.get("opposite_role_anchor_count", 0) or 0)
            zone["entry_role_structural_anchor_present"] = bool(
                same_role_anchor_count >= 1
            )
            zone["entry_role_anchor_not_opposed"] = bool(
                same_role_anchor_count >= opposite_role_anchor_count
            )
            zone["passive_eligible"] = bool(
                zone["entry_eligible"]
                and bool(zone.get("entry_role_proven"))
                and bool(zone.get("entry_role_structural_anchor_present"))
                and bool(zone.get("entry_role_anchor_not_opposed"))
                and zone["historical_validated"]
                and zone["grade"] in {"PRIMARY", "STRONG"}
            )
            # Target-side S/R has a different contract from entry-side S/R.
            # A trade may be protected by a strong historical support while
            # taking profit into a weaker EMA/Fib resistance.  Therefore even a
            # single, causal weak reference may be a tactical target/checkpoint;
            # only historically validated STRONG/PRIMARY zones become hard
            # obstacles.
            if zone["zone_kind"] == "PRICE_DISCOVERY_PROJECTION":
                target_tier = "PROJECTED"
            elif zone["structural_significance"] == "MAJOR":
                target_tier = "STRATEGIC"
            elif zone["structural_significance"] == "INTERMEDIATE":
                target_tier = "TACTICAL"
            else:
                target_tier = "REFERENCE"
            zone["target_tier"] = target_tier
            zone["target_eligible"] = bool(zone["side"] in {"SUPPORT", "RESISTANCE"})
            # Hard veto semantics are intentionally narrower than historical
            # validation.  VALIDATED/ROBUST can describe the existence of a
            # reaction zone; only MAJOR significance says it is important
            # enough to block a trade before 1R.
            zone["hard_obstacle"] = bool(
                zone["structural_significance"] == "MAJOR"
                and zone["zone_kind"] != "PRICE_DISCOVERY_PROJECTION"
            )
            zone["priority_score"] = self._priority_score(zone)
            zone["priority_score_semantics"] = "HISTORY_FIRST_STRUCTURAL_RANK_ONLY_NOT_WIN_PROBABILITY"
            zones.append(zone)

        grade_rank = {"PRIMARY": 0, "STRONG": 1, "NORMAL": 2, "WEAK": 3}
        zones.sort(key=lambda z: (
            grade_rank.get(str(z.get("grade")), 9),
            0 if z.get("historical_validated") else 1,
            -float(z.get("priority_score", 0.0)),
            float(z.get("distance_atr", 999.0)),
        ))
        supports = sorted(
            [z for z in zones if z["side"] == "SUPPORT" and z.get("target_eligible")],
            key=lambda z: (float(z["distance_atr"]), grade_rank.get(str(z["grade"]), 9), -float(z["priority_score"])),
        )
        resistances = sorted(
            [z for z in zones if z["side"] == "RESISTANCE" and z.get("target_eligible")],
            key=lambda z: (float(z["distance_atr"]), grade_rank.get(str(z["grade"]), 9), -float(z["priority_score"])),
        )
        entry_supports = [z for z in supports if z.get("entry_eligible")]
        entry_resistances = [z for z in resistances if z.get("entry_eligible")]
        target_supports = [z for z in supports if z.get("target_eligible")]
        target_resistances = [z for z in resistances if z.get("target_eligible")]

        # A level below price is not a validated *support* merely because it
        # was historically validated in the opposite role.  Vacuum/location
        # facts must use the role the market has actually demonstrated.
        validated_supports = [
            z for z in supports
            if z.get("historical_validated") and z.get("entry_role_proven")
        ]
        validated_resistances = [
            z for z in resistances
            if z.get("historical_validated") and z.get("entry_role_proven")
        ]
        nearest_hist_support = min((float(z["distance_atr"]) for z in validated_supports), default=None)
        nearest_hist_resistance = min((float(z["distance_atr"]) for z in validated_resistances), default=None)
        vacuum_below = nearest_hist_support is None or nearest_hist_support > self.config.historical_nearby_limit_atr
        vacuum_above = nearest_hist_resistance is None or nearest_hist_resistance > self.config.historical_nearby_limit_atr
        structural_prices = [
            self._finite(ref.get("price"), 0.0)
            for ref in refs
            if ref.get("method") in {"PRICE_REACTION", "HTF_REFERENCE"}
            and self._finite(ref.get("price"), 0.0) > 0
        ]
        price_discovery_above = bool(structural_prices and current_price > max(structural_prices) + current_atr * 0.10)
        price_discovery_below = bool(structural_prices and current_price < min(structural_prices) - current_atr * 0.10)

        def compact(z: Mapping[str, Any]) -> dict[str, Any]:
            return {
                "side": z.get("side"), "center": z.get("center"),
                "zone_low": z.get("zone_low"), "zone_high": z.get("zone_high"),
                "grade": z.get("grade"), "zone_kind": z.get("zone_kind"),
                "historical_validated": z.get("historical_validated"),
                "reaction_quality": z.get("reaction_quality"),
                "entry_role": z.get("entry_role"),
                "entry_role_proven": z.get("entry_role_proven"),
                "entry_role_confirmation_required": z.get("entry_role_confirmation_required"),
                "entry_role_reaction_count": z.get("entry_role_reaction_count"),
                "opposite_role_reaction_count": z.get("opposite_role_reaction_count"),
                "entry_role_anchor_count": z.get("entry_role_anchor_count"),
                "opposite_role_anchor_count": z.get("opposite_role_anchor_count"),
                "entry_role_structural_anchor_present": z.get("entry_role_structural_anchor_present"),
                "entry_role_anchor_not_opposed": z.get("entry_role_anchor_not_opposed"),
                "priority_score": z.get("priority_score"),
                "distance_atr": z.get("distance_atr"), "methods": z.get("methods"),
                "timeframes": z.get("timeframes"), "sources": z.get("sources"),
                "touch_count": z.get("touch_count"),
                "meaningful_reaction_count": z.get("meaningful_reaction_count"),
                "reaction_rate": z.get("reaction_rate"),
                "median_reaction_atr": z.get("median_reaction_atr"),
                "reaction_anchor_count": z.get("reaction_anchor_count"),
                "reaction_anchor_prominence_median": z.get("reaction_anchor_prominence_median"),
                "fresh": z.get("fresh"), "overtested": z.get("overtested"),
                "role_reversal_observed": z.get("role_reversal_observed"),
                "multi_timeframe_same_method": z.get("multi_timeframe_same_method"),
                "multi_anchor_fibonacci_confluence": z.get("multi_anchor_fibonacci_confluence"),
                "multi_timeframe_ema_confluence": z.get("multi_timeframe_ema_confluence"),
                "entry_eligible": z.get("entry_eligible"),
                "passive_eligible": z.get("passive_eligible"),
                "target_eligible": z.get("target_eligible"),
                "target_tier": z.get("target_tier"),
                "hard_obstacle": z.get("hard_obstacle"),
                "structural_significance": z.get("structural_significance"),
                "significance_evidence": z.get("significance_evidence"),
            }

        market_state = {
            "structure_vacuum_above": bool(vacuum_above),
            "structure_vacuum_below": bool(vacuum_below),
            "price_discovery_above": bool(price_discovery_above),
            "price_discovery_below": bool(price_discovery_below),
            "nearest_historical_support_distance_atr": nearest_hist_support,
            "nearest_historical_resistance_distance_atr": nearest_hist_resistance,
            "historical_nearby_limit_atr": self.config.historical_nearby_limit_atr,
        }
        ai_context = {
            "contract": "RAW_SR_EVIDENCE_FOR_AI_REVIEW_V3",
            "engine_version": SR_ENGINE_VERSION,
            "price": current_price, "atr": current_atr,
            "strength_is_probability": False,
            "priority_score_is_probability": False,
            "structural_significance_is_probability": False,
            "market_state": market_state,
            "instructions": [
                "Historical price reactions are the strongest evidence; EMA/Fibonacci/calendar references are confluence, not directional confidence.",
                "Below-price does not automatically mean proven support and above-price does not automatically mean proven resistance; use entry_role_proven / entry_role_confirmation_required.",
                "Same-method multi-timeframe and multi-swing confluence is valid and should not be mechanically collapsed to one signal.",
                "A price-discovery projection is a potential decision/target area, not historically validated support/resistance.",
                "Judge zone quality from the supplied causal OHLCV facts only; do not invent order-book, liquidation, news or positioning data.",
            ],
            "nearest_supports": [compact(z) for z in supports[:self.config.max_zones_per_side_for_ai]],
            "nearest_resistances": [compact(z) for z in resistances[:self.config.max_zones_per_side_for_ai]],
        }
        return {
            "engine_version": SR_ENGINE_VERSION,
            "current_price": current_price, "current_atr": current_atr,
            "zones": zones, "supports": supports, "resistances": resistances,
            "entry_supports": entry_supports, "entry_resistances": entry_resistances,
            "target_supports": target_supports, "target_resistances": target_resistances,
            "market_state": market_state, "ai_context": ai_context,
            "history_bars": {"4H": len(h4), "1D": len(daily), "1W": len(weekly)},
        }


def build_candidate_sr_ai_payload(candidate: Any) -> dict[str, Any]:
    """Extract raw S/R facts for an external AI reviewer without calling AI."""
    events = list(getattr(candidate, "events", []) or [])
    context: dict[str, Any] = {}
    for event in events:
        details = getattr(event, "details", {}) or {}
        if not isinstance(details, Mapping):
            dump = getattr(details, "model_dump", None)
            details = dump() if callable(dump) else {}
        zone = details.get("structure_zone_facts") if isinstance(details, Mapping) else None
        if isinstance(zone, Mapping) and isinstance(zone.get("ai_sr_context"), Mapping):
            context = dict(zone.get("ai_sr_context") or {})
            break
    return {
        "contract": "SR_AI_REVIEW_V2",
        "candidate_id": str(getattr(candidate, "candidate_id", "") or ""),
        "symbol": str(getattr(candidate, "symbol", "") or ""),
        "direction": str(getattr(candidate, "direction", "") or ""),
        "data_as_of": str(getattr(candidate, "data_as_of", "") or ""),
        "sr_context": context,
        "ai_decision_expected": {
            "zone_quality": "PRIMARY|STRONG|NORMAL|REJECT",
            "preferred_entry_mode": "PASSIVE|CONFIRMATION|WAIT",
            "reason": "short explanation grounded only in supplied S/R facts",
        },
        "constraints": [
            "Do not invent order-book, liquidation, news or positioning data.",
            "Do not reinterpret priority_score as a probability.",
            "Treat PRICE_DISCOVERY_PROJECTION as a target/decision area, not historical validation.",
            "Use only supplied causal market facts.",
        ],
    }


__all__ = [
    "SR_ENGINE_VERSION",
    "SupportResistanceConfig",
    "SupportResistanceEngine",
    "build_candidate_sr_ai_payload",
]
