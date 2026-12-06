"""Research-only Swing market-fact audit v2.

Purpose
-------
Export market facts for external human/AI review without allowing the strategy
code to judge its own correctness.

Important contracts
-------------------
- No RecommendationEngine / Planner / Evaluator usage.
- No ``screen_candidates()`` call.
- No candidate/evidence/readiness fields are used.
- No strategy rule is changed.
- Future bars are research-only context and are never fed back into the engine.

Audited fact families
---------------------
- Raw structure events: BOS / MSS / BREAKOUT / LIQUIDITY_SWEEP
- Confirmed H4 pivots known at event time
- Independent support/resistance map for EVERY sampled event
- S/R components: pivots, daily/weekly/Monday references, H4/1D EMA,
  multi-swing Fibonacci levels
- S/R descriptive properties: age, prominence, relative volume, freshness,
  retest count, independent source/category count
- Raw Daily/H4 market-state labels (for external evaluation only)
- Research-only post-event follow-through statistics

The script deliberately does NOT output ``correct`` / ``incorrect`` labels.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cryptokolagent.market_data.local_loader import LocalDataLoader
from cryptokolagent.analysis.indicators.swing_features import atr_series, build_swing_features, normalize_ohlcv
from cryptokolagent.strategies.swing.candidate_screener import SwingScreener

console = Console()
REPORT_FILE = ROOT_DIR / "cache" / "swing_market_fact_audit_v2.json"
SUMMARY_CSV = ROOT_DIR / "cache" / "swing_market_fact_audit_v2_samples.csv"

BASE_EVENT_TYPES = {"BOS", "MSS", "BREAKOUT", "LIQUIDITY_SWEEP"}
FIB_RATIOS = (0.382, 0.500, 0.618, 0.705)


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.floating, np.integer)):
        return _json_safe(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return _json_safe(dump())
        except Exception:
            pass
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return str(value)


def _time(value: Any) -> pd.Timestamp:
    ts = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(ts):
        return pd.Timestamp.min
    return pd.Timestamp(ts).tz_convert(None)


def _frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in ("datetime", "open_time", "close_time"):
        if column in result.columns:
            result[column] = pd.to_datetime(result[column], errors="coerce", utc=True).dt.tz_convert(None)
    return result


def _bar_records(frame: pd.DataFrame, *, columns: Iterable[str]) -> list[dict[str, Any]]:
    selected = [column for column in columns if column in frame.columns]
    return [
        {key: _json_safe(value) for key, value in row.items()}
        for row in frame[selected].to_dict("records")
    ]


def _wilder_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0.0, float("nan"))
    return 100.0 - 100.0 / (1.0 + rs)


def _indicator_series(frame: pd.DataFrame) -> Dict[str, pd.Series]:
    close = pd.to_numeric(frame["close"], errors="coerce").astype(float)
    volume = pd.to_numeric(frame.get("volume", pd.Series(index=frame.index, dtype=float)), errors="coerce")
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()
    rsi14 = _wilder_rsi(close, 14)
    atr14 = atr_series(frame, 14)
    rel_volume = volume / volume.rolling(20).median().replace(0.0, float("nan"))
    return {
        "close": close,
        "volume": volume,
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "rsi14": rsi14,
        "atr14": atr14,
        "relative_volume_20": rel_volume,
    }


def _last_finite(series: pd.Series) -> Optional[float]:
    if series is None or series.empty:
        return None
    value = _finite(series.iloc[-1], float("nan"))
    return value if math.isfinite(value) else None


def _descriptive_indicators(frame: pd.DataFrame) -> Dict[str, Any]:
    """Descriptive observations only; never validate an engine fact."""
    if frame is None or frame.empty:
        return {}
    s = _indicator_series(frame)
    ema20 = s["ema20"]
    return {
        "close": _last_finite(s["close"]),
        "ema20": _last_finite(ema20),
        "ema50": _last_finite(s["ema50"]),
        "ema200": _last_finite(s["ema200"]),
        "ema20_slope_3": (
            _finite(ema20.iloc[-1] - ema20.iloc[-4]) if len(ema20) >= 4 else None
        ),
        "rsi14": _last_finite(s["rsi14"]),
        "atr14": _last_finite(s["atr14"]),
        "relative_volume_20": _last_finite(s["relative_volume_20"]),
    }


def _event_for_id(events: Iterable[Any], event_id: str) -> Optional[Any]:
    for event in events:
        if str(getattr(event, "event_id", "")) == str(event_id):
            return event
    return None


def _event_key(event: Any) -> str:
    value = str(getattr(event, "event_id", "") or "").strip()
    if value:
        return value
    return "|".join(
        [
            str(getattr(event, "event_type", "")),
            str(getattr(event, "direction", "")),
            str(getattr(event, "occurred_at", "")),
            str(getattr(event, "level", "")),
        ]
    )


def _stratified_even_sample(events: list[dict[str, Any]], per_group: int) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in events:
        groups[(str(record["event_type"]), str(record["direction"]))].append(record)

    chosen: list[dict[str, Any]] = []
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda item: _time(item["occurred_at"]))
        n = min(max(int(per_group), 1), len(rows))
        if n == len(rows):
            chosen.extend(rows)
            continue
        if n == 1:
            chosen.append(rows[len(rows) // 2])
            continue
        indices = sorted({round(i * (len(rows) - 1) / (n - 1)) for i in range(n)})
        chosen.extend(rows[index] for index in indices)
    return sorted(chosen, key=lambda item: _time(item["occurred_at"]))


def _slice_around(
    frame: pd.DataFrame,
    event_time: pd.Timestamp,
    before: int,
    after: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    time_col = "close_time" if "close_time" in frame.columns else "datetime"
    times = pd.to_datetime(frame[time_col], errors="coerce", utc=True).dt.tz_convert(None)
    idx_values = frame.index[times <= event_time]
    if len(idx_values) == 0:
        return frame.iloc[0:0].copy(), frame.iloc[0:0].copy()
    pos = frame.index.get_loc(idx_values[-1])
    if isinstance(pos, slice):
        pos = pos.stop - 1
    causal = frame.iloc[max(0, int(pos) - before + 1): int(pos) + 1].copy()
    future = frame.iloc[int(pos) + 1: int(pos) + 1 + after].copy()
    return causal, future


def _known_pivots(pivots: list[dict[str, Any]], event_index: int) -> list[dict[str, Any]]:
    return [
        pivot for pivot in pivots
        if int(pivot.get("confirmed_at_index", -1)) < event_index
    ]


def _pivot_payload(pivots: list[dict[str, Any]], event_index: int, limit: int = 12) -> list[dict[str, Any]]:
    known = _known_pivots(pivots, event_index)
    return [_json_safe(pivot) for pivot in known[-limit:]]


def _pivot_reference(
    *,
    pivot: Mapping[str, Any],
    kind: str,
    frame: pd.DataFrame,
    event_index: int,
    tolerance: float,
    relative_volume: pd.Series,
) -> dict[str, Any]:
    pivot_index = int(pivot.get("index", -1))
    confirmed_index = int(pivot.get("confirmed_at_index", pivot_index))
    price = _finite(pivot.get("price"), 0.0)
    start = max(confirmed_index + 1, 0)
    stop = max(event_index, start)
    retests = 0
    if price > 0 and stop > start:
        for _, row in frame.iloc[start:stop].iterrows():
            low = _finite(row.get("low"), float("nan"))
            high = _finite(row.get("high"), float("nan"))
            if math.isfinite(low) and math.isfinite(high) and (low <= price + tolerance and high >= price - tolerance):
                retests += 1

    rv = None
    if 0 <= pivot_index < len(relative_volume):
        value = _finite(relative_volume.iloc[pivot_index], float("nan"))
        rv = value if math.isfinite(value) else None

    return {
        "price": price,
        "source": f"H4_CONFIRMED_SWING_{kind}",
        "category": "H4_PIVOT",
        "pivot_kind": kind,
        "pivot_index": pivot_index,
        "confirmed_at_index": confirmed_index,
        "age_bars": max(event_index - confirmed_index, 0),
        "prominence_atr": _finite(pivot.get("prominence"), 0.0) / max(_finite(pivot.get("atr"), 0.0), 1e-12),
        "pivot_relative_volume_20": rv,
        "retest_count_since_confirmation": retests,
        "fresh": bool(retests == 0),
        "meta": {
            "pivot_datetime": _json_safe(pivot.get("datetime")),
            "confirmed_at": _json_safe(pivot.get("confirmed_at")),
        },
    }


def _fib_references(
    *,
    known_highs: list[dict[str, Any]],
    known_lows: list[dict[str, Any]],
    current_close: float,
    event_atr: float,
    max_legs: int = 4,
) -> list[dict[str, Any]]:
    """Export multi-swing Fibonacci facts without judging their validity.

    Adjacent confirmed opposite pivots form candidate swing legs.  The audit
    records the anchors and leg size so external review can decide whether the
    anchor selection is sensible.
    """
    points: list[dict[str, Any]] = []
    for p in known_highs[-8:]:
        points.append({"kind": "HIGH", **dict(p)})
    for p in known_lows[-8:]:
        points.append({"kind": "LOW", **dict(p)})
    points.sort(key=lambda p: int(p.get("index", -1)))

    legs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for left, right in zip(points, points[1:]):
        if left.get("kind") == right.get("kind"):
            continue
        if int(right.get("index", -1)) <= int(left.get("index", -1)):
            continue
        legs.append((left, right))
    legs = legs[-max_legs:]

    refs: list[dict[str, Any]] = []
    for leg_no, (a, b) in enumerate(legs, start=1):
        pa = _finite(a.get("price"), 0.0)
        pb = _finite(b.get("price"), 0.0)
        if pa <= 0 or pb <= 0 or pa == pb:
            continue
        high = max(pa, pb)
        low = min(pa, pb)
        leg_size = high - low
        direction = "UP" if pb > pa else "DOWN"
        for ratio in FIB_RATIOS:
            if direction == "UP":
                level = high - leg_size * ratio
            else:
                level = low + leg_size * ratio
            refs.append({
                "price": float(level),
                "source": f"FIB_RETRACE_{ratio:.3f}",
                "category": "FIBONACCI",
                "fib_ratio": ratio,
                "leg_number_recent": leg_no,
                "leg_direction": direction,
                "leg_size_atr": leg_size / max(event_atr, 1e-12),
                "anchor_a": {"kind": a.get("kind"), "price": pa, "index": int(a.get("index", -1))},
                "anchor_b": {"kind": b.get("kind"), "price": pb, "index": int(b.get("index", -1))},
                "distance_from_event_close_atr": abs(level - current_close) / max(event_atr, 1e-12),
            })
    return refs


def _build_sr_map(
    *,
    screener: SwingScreener,
    h4: pd.DataFrame,
    daily: pd.DataFrame,
    highs: list[dict[str, Any]],
    lows: list[dict[str, Any]],
    event_index: int,
    event_time: pd.Timestamp,
    current_close: float,
    event_atr: float,
) -> dict[str, Any]:
    """Create an independent S/R component map for every event sample.

    There is intentionally NO composite strength score.  The output contains
    the ingredients that an external reviewer can assess: confluence breadth,
    pivot prominence, volume, age, freshness and retests.
    """
    tolerance = max(event_atr * 0.20, abs(current_close) * 1e-5)
    known_highs = _known_pivots(highs, event_index)
    known_lows = _known_pivots(lows, event_index)
    h4_ind = _indicator_series(h4)
    rv = h4_ind["relative_volume_20"]

    refs: list[dict[str, Any]] = []
    for p in known_highs[-20:]:
        refs.append(_pivot_reference(
            pivot=p, kind="HIGH", frame=h4, event_index=event_index,
            tolerance=tolerance, relative_volume=rv,
        ))
    for p in known_lows[-20:]:
        refs.append(_pivot_reference(
            pivot=p, kind="LOW", frame=h4, event_index=event_index,
            tolerance=tolerance, relative_volume=rv,
        ))

    for item in screener._daily_reference_levels_as_of(daily, event_time=event_time.isoformat()):
        refs.append({
            "price": _finite(item.get("price"), 0.0),
            "source": str(item.get("source") or "HTF_LEVEL"),
            "category": str(item.get("category") or "HTF_LEVEL"),
        })

    # Dynamic averages are references, not trade signals.
    h4_desc = _descriptive_indicators(h4)
    daily_desc = _descriptive_indicators(daily)
    for tf, desc in (("H4", h4_desc), ("1D", daily_desc)):
        for name in ("ema20", "ema50", "ema200"):
            price = _finite(desc.get(name), 0.0)
            if price > 0:
                refs.append({
                    "price": price,
                    "source": f"{tf}_{name.upper()}",
                    "category": "DYNAMIC_EMA",
                    "timeframe": tf,
                    "distance_from_event_close_atr": abs(price - current_close) / max(event_atr, 1e-12),
                })

    fib_refs = _fib_references(
        known_highs=known_highs,
        known_lows=known_lows,
        current_close=current_close,
        event_atr=event_atr,
    )
    refs.extend(fib_refs)

    clean_refs = [r for r in refs if _finite(r.get("price"), 0.0) > 0]
    clean_refs.sort(key=lambda x: float(x["price"]))

    clusters: list[dict[str, Any]] = []
    for ref in clean_refs:
        price = float(ref["price"])
        matched = None
        for cluster in clusters:
            if abs(price - float(cluster["center"])) <= tolerance:
                matched = cluster
                break
        if matched is None:
            clusters.append({"center": price, "references": [ref], "prices": [price]})
        else:
            matched["references"].append(ref)
            matched["prices"].append(price)
            matched["center"] = float(np.mean(matched["prices"]))

    cluster_payload: list[dict[str, Any]] = []
    for cluster in clusters:
        center = float(cluster["center"])
        references = list(cluster["references"])
        categories = sorted({str(r.get("category")) for r in references})
        sources = sorted({str(r.get("source")) for r in references})
        pivots = [r for r in references if str(r.get("category")) == "H4_PIVOT"]
        ages = [int(r["age_bars"]) for r in pivots if r.get("age_bars") is not None]
        prominences = [_finite(r.get("prominence_atr"), float("nan")) for r in pivots]
        prominences = [x for x in prominences if math.isfinite(x)]
        rvols = [_finite(r.get("pivot_relative_volume_20"), float("nan")) for r in pivots]
        rvols = [x for x in rvols if math.isfinite(x)]
        retests = [int(r.get("retest_count_since_confirmation", 0)) for r in pivots]
        cluster_payload.append({
            "side": "SUPPORT" if center < current_close else "RESISTANCE" if center > current_close else "AT_PRICE",
            "center": center,
            "distance_atr": abs(center - current_close) / max(event_atr, 1e-12),
            "zone_low": min(cluster["prices"]) - tolerance * 0.5,
            "zone_high": max(cluster["prices"]) + tolerance * 0.5,
            "source_count": len(sources),
            "category_count": len(categories),
            "pivot_count": len(pivots),
            "fib_count": sum(1 for r in references if str(r.get("category")) == "FIBONACCI"),
            "ema_count": sum(1 for r in references if str(r.get("category")) == "DYNAMIC_EMA"),
            "fresh_pivot_count": sum(1 for r in pivots if bool(r.get("fresh"))),
            "pivot_age_bars_median": float(np.median(ages)) if ages else None,
            "pivot_prominence_atr_max": max(prominences) if prominences else None,
            "pivot_relative_volume_median": float(np.median(rvols)) if rvols else None,
            "pivot_retest_count_sum": sum(retests) if retests else 0,
            "sources": sources,
            "categories": categories,
            "references": _json_safe(references),
        })

    supports = sorted(
        [x for x in cluster_payload if x["side"] == "SUPPORT"],
        key=lambda x: x["distance_atr"],
    )
    resistances = sorted(
        [x for x in cluster_payload if x["side"] == "RESISTANCE"],
        key=lambda x: x["distance_atr"],
    )

    return {
        "tolerance_atr": 0.20,
        "tolerance_price": tolerance,
        "all_clusters": cluster_payload,
        "nearest_supports": supports[:8],
        "nearest_resistances": resistances[:8],
        "fibonacci_references": _json_safe(fib_refs),
        "contract": {
            "composite_strength_score_emitted": False,
            "correctness_judged": False,
            "candidate_logic_used": False,
        },
    }


def _followthrough(
    *,
    direction: str,
    event_close: float,
    atr: float,
    future: pd.DataFrame,
) -> dict[str, Any]:
    sign = 1.0 if str(direction).upper() == "LONG" else -1.0 if str(direction).upper() == "SHORT" else 0.0
    result: dict[str, Any] = {}
    if sign == 0 or event_close <= 0 or atr <= 0 or future.empty:
        return result
    for horizon in (1, 3, 6, 12):
        subset = future.iloc[:horizon]
        if len(subset) < horizon:
            continue
        close_n = _finite(subset.iloc[-1].get("close"), event_close)
        if sign > 0:
            mfe = (pd.to_numeric(subset["high"], errors="coerce").max() - event_close) / atr
            mae = (event_close - pd.to_numeric(subset["low"], errors="coerce").min()) / atr
        else:
            mfe = (event_close - pd.to_numeric(subset["low"], errors="coerce").min()) / atr
            mae = (pd.to_numeric(subset["high"], errors="coerce").max() - event_close) / atr
        result[f"close_directional_r_{horizon}bars"] = sign * (close_n - event_close) / atr
        result[f"mfe_r_{horizon}bars"] = _finite(mfe, 0.0)
        result[f"mae_r_{horizon}bars"] = _finite(mae, 0.0)
    return result


def _quantiles(values: Iterable[Any]) -> dict[str, Optional[float]]:
    clean = []
    for value in values:
        number = _finite(value, float("nan"))
        if math.isfinite(number):
            clean.append(number)
    if not clean:
        return {"min": None, "p25": None, "median": None, "p75": None, "max": None}
    q = np.quantile(clean, [0, 0.25, 0.5, 0.75, 1])
    return {
        "min": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
        "p75": float(q[3]), "max": float(q[4]),
    }


def _research_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_type[str(record["event_type"])].append(record)

    event_metric_summary: dict[str, Any] = {}
    event_followthrough: dict[str, Any] = {}
    for event_type, rows in sorted(by_type.items()):
        metric_keys = sorted({
            key for row in rows for key in (row.get("event") or {}).get("metrics", {}).keys()
            if isinstance((row.get("event") or {}).get("metrics", {}).get(key), (int, float))
        })
        event_metric_summary[event_type] = {
            key: _quantiles((row["event"]["metrics"].get(key) for row in rows))
            for key in metric_keys
        }
        ft: dict[str, Any] = {"records": len(rows)}
        for horizon in (1, 3, 6, 12):
            key = f"close_directional_r_{horizon}bars"
            vals = [
                _finite((row.get("research_only_followthrough") or {}).get(key), float("nan"))
                for row in rows
            ]
            vals = [x for x in vals if math.isfinite(x)]
            ft[f"{horizon}bars"] = {
                "count": len(vals),
                "positive_rate": float(np.mean([x > 0 for x in vals])) if vals else None,
                "median_directional_r": float(np.median(vals)) if vals else None,
                "mean_directional_r": float(np.mean(vals)) if vals else None,
            }
        event_followthrough[event_type] = ft

    state_summary: dict[str, Any] = {}
    for state_name in ("raw_h4", "raw_daily"):
        horizons = {}
        for horizon in (1, 3, 6, 12):
            values: list[float] = []
            for row in records:
                state = (row.get("market_state") or {}).get(state_name) or {}
                direction = str(state.get("direction") or "NEUTRAL").upper()
                sign = 1.0 if direction == "LONG" else -1.0 if direction == "SHORT" else 0.0
                if sign == 0:
                    continue
                causal = row.get("causal_before_event_4h") or []
                future = row.get("research_after_event_4h") or []
                atr = _finite((row.get("descriptive_indicators") or {}).get("h4", {}).get("atr14"), 0.0)
                if not causal or len(future) < horizon or atr <= 0:
                    continue
                close0 = _finite(causal[-1].get("close"), 0.0)
                close_n = _finite(future[horizon - 1].get("close"), close0)
                values.append(sign * (close_n - close0) / atr)
            horizons[f"{horizon}bars"] = {
                "count": len(values),
                "positive_rate": float(np.mean([x > 0 for x in values])) if values else None,
                "median_directional_r": float(np.median(values)) if values else None,
            }
        state_summary[state_name] = horizons

    cluster_counts = [len((row.get("support_resistance_map") or {}).get("all_clusters") or []) for row in records]
    return {
        "event_metric_quantiles": event_metric_summary,
        "event_direction_followthrough": event_followthrough,
        "market_state_direction_followthrough": state_summary,
        "sr_map_coverage": {
            "records": len(records),
            "records_with_map": sum(int(count > 0) for count in cluster_counts),
            "cluster_count_median": float(np.median(cluster_counts)) if cluster_counts else None,
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Swing market facts without changing strategy behavior.")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--market-type", default="PERPETUAL")
    parser.add_argument("--discovery-step-hours", type=int, default=24)
    parser.add_argument("--snapshot-bars", type=int, default=400)
    parser.add_argument("--samples-per-event-direction", type=int, default=8)
    parser.add_argument("--bars-before", type=int, default=24)
    parser.add_argument("--bars-after", type=int, default=12)
    parser.add_argument("--report", default=str(REPORT_FILE))
    parser.add_argument("--summary-csv", default=str(SUMMARY_CSV))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.discovery_step_hours <= 0 or args.discovery_step_hours % 4 != 0:
        raise SystemExit("--discovery-step-hours 必须是正的 4 小时整数倍")
    if args.samples_per_event_direction <= 0:
        raise SystemExit("--samples-per-event-direction 必须大于 0")

    start = _time(args.start)
    end = _time(args.end)
    if start == pd.Timestamp.min or end == pd.Timestamp.min or end <= start:
        raise SystemExit("无效的 --start / --end")

    loader = LocalDataLoader(symbol=args.symbol, market_type=str(args.market_type).upper())
    full_h4 = _frame(loader.load_timeframe("4h"))
    full_daily = _frame(loader.load_timeframe("1d"))
    if full_h4.empty or full_daily.empty:
        raise SystemExit("历史数据为空")

    time_col = "close_time" if "close_time" in full_h4.columns else "datetime"
    decision_series = full_h4.loc[
        (full_h4[time_col] >= start) & (full_h4[time_col] <= end), time_col,
    ].reset_index(drop=True)
    step_bars = max(args.discovery_step_hours // 4, 1)
    discovery_times = list(decision_series.iloc[::step_bars])
    if not discovery_times:
        raise SystemExit("指定区间内没有可审计的 4H bar")

    screener = SwingScreener()
    discovered: dict[str, dict[str, Any]] = {}

    console.print(
        f"[bold]Market Fact Audit v2 discovery[/bold] | {args.symbol} | "
        f"{start.isoformat()} -> {end.isoformat()} | step={args.discovery_step_hours}h"
    )

    with Progress(
        SpinnerColumn(), TextColumn("{task.description}"), BarColumn(),
        MofNCompleteColumn(), TimeElapsedColumn(), console=console,
    ) as progress:
        task = progress.add_task("发现结构事件", total=len(discovery_times))
        for decision_time in discovery_times:
            snapshots = loader.get_snapshot(
                _time(decision_time),
                window_bars=max(args.snapshot_bars, 100),
                timeframes=("4h", "1d"),
            )
            h4 = normalize_ohlcv(snapshots.get("4h"), screener.MIN_H4_BARS)
            if h4 is not None and not h4.empty:
                highs, lows = screener._pivots(h4)
                atr = atr_series(h4, screener.feature_config.atr_period)
                events = screener._detect_base_events(
                    frame=h4, swing_highs=highs, swing_lows=lows, atr=atr, symbol=args.symbol,
                )
                for event in events:
                    event_type = str(getattr(event, "event_type", "")).upper()
                    occurred_at = _time(getattr(event, "occurred_at", ""))
                    if event_type not in BASE_EVENT_TYPES or not (start <= occurred_at <= end):
                        continue
                    key = _event_key(event)
                    if key not in discovered:
                        discovered[key] = {
                            "event_id": str(getattr(event, "event_id", key)),
                            "event_type": event_type,
                            "direction": str(getattr(event, "direction", "")),
                            "occurred_at": occurred_at.isoformat(),
                            "level": _finite(getattr(event, "level", 0.0), 0.0),
                        }
            progress.advance(task)
            progress.update(task, description=f"发现结构事件 | unique={len(discovered)}")

    discovered_rows = sorted(discovered.values(), key=lambda item: _time(item["occurred_at"]))
    sampled = _stratified_even_sample(discovered_rows, args.samples_per_event_direction)

    records: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    columns = ("datetime", "open_time", "close_time", "open", "high", "low", "close", "volume")

    with Progress(
        SpinnerColumn(), TextColumn("{task.description}"), BarColumn(),
        MofNCompleteColumn(), TimeElapsedColumn(), console=console,
    ) as progress:
        task = progress.add_task("精确复核样本", total=len(sampled))
        for sample in sampled:
            event_time = _time(sample["occurred_at"])
            snapshots = loader.get_snapshot(
                event_time,
                window_bars=max(args.snapshot_bars, 260),
                timeframes=("4h", "1d"),
            )
            h4 = normalize_ohlcv(snapshots.get("4h"), screener.MIN_H4_BARS)
            daily = normalize_ohlcv(snapshots.get("1d"), screener.MIN_DAILY_BARS)
            if h4 is None or daily is None:
                progress.advance(task)
                continue

            # IMPORTANT: raw facts only. No screen_candidates() call here.
            highs, lows = screener._pivots(h4)
            atr_series_h4 = atr_series(h4, screener.feature_config.atr_period)
            raw_events = screener._detect_base_events(
                frame=h4, swing_highs=highs, swing_lows=lows,
                atr=atr_series_h4, symbol=args.symbol,
            )
            event = _event_for_id(raw_events, sample["event_id"])
            if event is None:
                for maybe in raw_events:
                    if (
                        str(getattr(maybe, "event_type", "")).upper() == sample["event_type"]
                        and str(getattr(maybe, "direction", "")).upper() == str(sample["direction"]).upper()
                        and abs((_time(getattr(maybe, "occurred_at", "")) - event_time).total_seconds()) < 1.0
                    ):
                        event = maybe
                        break
            if event is None:
                progress.advance(task)
                continue

            feature_bundle = build_swing_features(daily_df=daily, h4_df=h4, config=screener.feature_config)
            h4_features = feature_bundle.get("h4", {}) if isinstance(feature_bundle, Mapping) else {}
            daily_features = feature_bundle.get("daily", {}) if isinstance(feature_bundle, Mapping) else {}
            raw_h4_state = h4_features.get("market_state", {}) if isinstance(h4_features, Mapping) else {}
            raw_daily_state = daily_features.get("market_state", {}) if isinstance(daily_features, Mapping) else {}
            adapted_h4 = screener._market_state_snapshot(raw_h4_state, timeframe="4H", as_of=event_time.isoformat())
            adapted_daily = screener._market_state_snapshot(raw_daily_state, timeframe="1D", as_of=event_time.isoformat())

            details = dict(getattr(event, "details", {}) or {})
            event_index = int(details.get("bar_index", len(h4) - 1))
            event_index = min(max(event_index, 0), len(h4) - 1)
            event_close = _finite(h4.iloc[event_index].get("close"), 0.0)
            event_atr = _finite(getattr(event, "metrics", {}).get("atr"), 0.0)
            if event_atr <= 0:
                event_atr = _finite(atr_series_h4.iloc[event_index], 0.0)

            sr_map = _build_sr_map(
                screener=screener, h4=h4, daily=daily,
                highs=highs, lows=lows, event_index=event_index,
                event_time=event_time, current_close=event_close,
                event_atr=max(event_atr, 1e-12),
            )

            causal_window, future_window = _slice_around(
                full_h4, event_time, before=max(args.bars_before, 1), after=max(args.bars_after, 0),
            )
            daily_causal, daily_future = _slice_around(full_daily, event_time, before=10, after=3)
            followthrough = _followthrough(
                direction=str(getattr(event, "direction", "")),
                event_close=event_close,
                atr=max(event_atr, 1e-12),
                future=future_window,
            )

            record = {
                "event": _json_safe(event),
                "event_id": str(getattr(event, "event_id", "")),
                "event_type": str(getattr(event, "event_type", "")),
                "direction": str(getattr(event, "direction", "")),
                "occurred_at": event_time.isoformat(),
                "confirmed_h4_pivots": {
                    "highs": _pivot_payload(highs, event_index),
                    "lows": _pivot_payload(lows, event_index),
                },
                "support_resistance_map": _json_safe(sr_map),
                "descriptive_indicators": {
                    "h4": _json_safe(_descriptive_indicators(h4)),
                    "daily": _json_safe(_descriptive_indicators(daily)),
                },
                "market_state": {
                    "raw_h4": _json_safe(raw_h4_state),
                    "raw_daily": _json_safe(raw_daily_state),
                    "adapted_h4": _json_safe(adapted_h4),
                    "adapted_daily": _json_safe(adapted_daily),
                },
                "research_only_followthrough": _json_safe(followthrough),
                "causal_before_event_4h": _bar_records(causal_window, columns=columns),
                "research_after_event_4h": _bar_records(future_window, columns=columns),
                "causal_before_event_1d": _bar_records(daily_causal, columns=columns),
                "research_after_event_1d": _bar_records(daily_future, columns=columns),
                "audit_contract": {
                    "engine_correctness_judged_by_script": False,
                    "candidate_logic_used": False,
                    "evidence_scorer_used": False,
                    "future_bars_used_by_engine": False,
                    "future_bars_present_for_human_review_only": True,
                    "strategy_modified": False,
                },
            }
            records.append(record)

            metrics = dict(getattr(event, "metrics", {}) or {})
            nearest_support = (sr_map.get("nearest_supports") or [None])[0]
            nearest_resistance = (sr_map.get("nearest_resistances") or [None])[0]
            summary_rows.append({
                "event_id": record["event_id"],
                "occurred_at": record["occurred_at"],
                "event_type": record["event_type"],
                "direction": record["direction"],
                "level": _finite(getattr(event, "level", 0.0), 0.0),
                "invalidation_level": _finite(getattr(event, "invalidation_level", 0.0), 0.0),
                "break_distance_atr": metrics.get("break_distance_atr"),
                "displacement_atr": metrics.get("displacement_atr"),
                "body_ratio": metrics.get("body_ratio"),
                "close_penetration_score": metrics.get("close_penetration_score"),
                "sweep_penetration_atr": metrics.get("sweep_penetration_atr"),
                "rejection_score": metrics.get("rejection_score"),
                "raw_h4_direction": (raw_h4_state or {}).get("direction") if isinstance(raw_h4_state, Mapping) else None,
                "raw_daily_direction": (raw_daily_state or {}).get("direction") if isinstance(raw_daily_state, Mapping) else None,
                "nearest_support_distance_atr": (nearest_support or {}).get("distance_atr"),
                "nearest_support_source_count": (nearest_support or {}).get("source_count"),
                "nearest_resistance_distance_atr": (nearest_resistance or {}).get("distance_atr"),
                "nearest_resistance_source_count": (nearest_resistance or {}).get("source_count"),
                "follow_6bars_r": followthrough.get("close_directional_r_6bars"),
                "follow_12bars_r": followthrough.get("close_directional_r_12bars"),
            })
            progress.advance(task)
            progress.update(task, description=f"精确复核样本 | exported={len(records)}")

    discovery_counts = Counter((row["event_type"], row["direction"]) for row in discovered_rows)

    source_file = Path(inspect.getsourcefile(SwingScreener) or "")
    source_hash = None
    if source_file.exists():
        source_hash = hashlib.sha256(source_file.read_bytes()).hexdigest()

    report = {
        "version": "swing-market-fact-audit-v2-independent-sr",
        "strategy_modified": False,
        "script_judges_fact_correctness": False,
        "candidate_logic_used": False,
        "evidence_scorer_used": False,
        "symbol": args.symbol,
        "market_type": str(args.market_type).upper(),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "discovery_step_hours": args.discovery_step_hours,
        "fact_extractor": {
            "screener_source_file": str(source_file),
            "screener_source_sha256": source_hash,
            "swing_left": getattr(screener.feature_config, "swing_left", None),
            "swing_right": getattr(screener.feature_config, "swing_right", None),
            "min_swing_prominence_atr": getattr(screener.feature_config, "min_swing_prominence_atr", None),
        },
        "discovered_event_count": len(discovered_rows),
        "discovered_counts": {
            f"{event_type}|{direction}": count
            for (event_type, direction), count in sorted(discovery_counts.items())
        },
        "sampled_event_count": len(records),
        "sampling": {
            "method": "EVENLY_SPACED_BY_EVENT_TYPE_AND_DIRECTION",
            "samples_per_event_direction": args.samples_per_event_direction,
        },
        "review_contract": {
            "causal_before_event": "May be used to judge whether the engine fact was inferable at event time.",
            "research_after_event": "Future context for human/AI review only; never an engine input.",
            "correctness": "Must be judged externally from raw market data / documented definitions, not by this script.",
            "sr_map": "Contains descriptive components only; no composite correctness/strength verdict.",
        },
        "research_only_summary": _json_safe(_research_summary(records)),
        "records": records,
    }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(_json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = Path(args.summary_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

    table = Table(title="Swing Market Fact Audit v2")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Discovered events", str(len(discovered_rows)))
    table.add_row("Exported samples", str(len(records)))
    table.add_row("Candidate logic used", "NO")
    table.add_row("Evidence scorer used", "NO")
    for key, count in sorted(discovery_counts.items()):
        table.add_row(f"{key[0]} | {key[1]}", str(count))
    console.print(table)
    console.print(f"JSON: [cyan]{report_path}[/cyan]")
    console.print(f"CSV : [cyan]{csv_path}[/cyan]")
    console.print("[yellow]注意：v2 不判定任何市场事实是否正确；S/R 只导出组成项；future bars 仅供事后人工审查。[/yellow]")


if __name__ == "__main__":
    main()
