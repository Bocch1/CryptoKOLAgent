"""Audit 1H/4H candle completeness before running the Swing execution replay.

Matching 1H aggregation to an incomplete 4H reference is not proof of a
complete market hour. Do not relabel partial bars or invent missing candles.
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

_HOUR = pd.Timedelta(hours=1)
_FOUR_HOURS = pd.Timedelta(hours=4)
_EPSILON = pd.Timedelta(milliseconds=1)


def _utc_naive(value: Any) -> pd.Timestamp:
    parsed = pd.Timestamp(value)
    return parsed.tz_localize("UTC").tz_localize(None) if parsed.tzinfo is None else parsed.tz_convert("UTC").tz_localize(None)


def _close_issue(row: pd.Series) -> str:
    opened = _utc_naive(row["datetime"])
    closed = _utc_naive(row["close_time"])
    if abs(opened - opened.floor("1h")) > _EPSILON:
        return "OPEN_TIME_NOT_ON_HOURLY_GRID"
    if not (_HOUR - 2 * _EPSILON <= closed - opened <= _HOUR + _EPSILON):
        return "CLOSE_TIME_NOT_FULL_1H"
    return ""


def _matching_4h(hourly: pd.DataFrame, higher: pd.DataFrame, opened: pd.Timestamp) -> tuple[bool, str]:
    origin = opened.floor("4h")
    sample = hourly.loc[(hourly["datetime"] >= origin) & (hourly["datetime"] < origin + _FOUR_HOURS)]
    expected = [origin + n * _HOUR for n in range(4)]
    if len(sample) != 4 or list(sample["datetime"]) != expected:
        return False, "4H 区间缺少四根按整点排列的 1H K 线"
    matching = higher.loc[higher["datetime"] == origin]
    if len(matching) != 1:
        return False, "找不到同开盘时刻的唯一 4H K 线"
    if "volume" not in sample.columns or "volume" not in matching.columns:
        return False, "缺少成交量，无法使用完整 OHLCV 交叉校验"
    ref = matching.iloc[0]
    # A 4H close_time copied from a truncated 1H feed is not an independent
    # completeness witness, even when the OHLCV aggregation matches exactly.
    expected_parent_close = origin + _FOUR_HOURS - _EPSILON
    if "close_time" not in ref or abs(_utc_naive(ref["close_time"]) - expected_parent_close) > _EPSILON:
        return False, (
            "对应 4H K 线也没有完整收盘: "
            f"actual={ref.get('close_time')}, expected={expected_parent_close}"
        )
    # In particular, a zero-volume, flat-priced, prematurely closed BTC bar
    # cannot be certified by summing another cache derived from the same feed.
    suspect = sample.loc[sample["datetime"] == opened]
    if len(suspect) == 1:
        b = suspect.iloc[0]
        if (float(b["volume"]) == 0.0 and
                len({float(b[col]) for col in ("open", "high", "low", "close")}) == 1):
            return False, "提前收盘且零成交量、OHLC 恒定；可能为未完成/占位 K 线，禁止重标"
    comparisons = {
        "open": (float(sample.iloc[0]["open"]), float(ref["open"])),
        "high": (float(sample["high"].max()), float(ref["high"])),
        "low": (float(sample["low"].min()), float(ref["low"])),
        "close": (float(sample.iloc[-1]["close"]), float(ref["close"])),
        "volume": (float(sample["volume"].sum()), float(ref["volume"])),
    }
    for field, (actual, expected_value) in comparisons.items():
        if not (math.isfinite(actual) and math.isfinite(expected_value)
                and math.isclose(actual, expected_value, rel_tol=1e-6, abs_tol=1e-5)):
            return False, f"4H OHLCV 不吻合: {field} 1H聚合={actual}, 4H原始={expected_value}"
    return True, "四根 1H 的开盘、最高、最低、收盘、成交量均与对应 4H 一致"


def audit_and_repair_execution_clock(
    hourly: pd.DataFrame,
    higher: pd.DataFrame,
    *,
    start: Any | None = None,
    end: Any | None = None,
    strict: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return corrected copy and diagnostics; never modify the on-disk CSV.

    If cross-timeframe OHLCV doesn't reconcile, strict mode fails BEFORE the
    backtest starts; the 1H candle is *not* fabricated from a 4H candle.
    """
    if hourly.empty:
        return hourly.copy(), {"repaired": 0, "unresolved": 0, "details": []}
    result = hourly.copy()
    if not result["datetime"].is_monotonic_increasing or result["datetime"].duplicated().any():
        raise ValueError("1H 缓存的开盘时间未排序或重复，不允许自动修复")
    if not higher["datetime"].is_monotonic_increasing or higher["datetime"].duplicated().any():
        raise ValueError("4H 缓存的开盘时间未排序或重复，不能作为独立校验依据")
    lower = _utc_naive(start) if start is not None else None
    upper = _utc_naive(end) if end is not None else None
    modified: list[dict[str, str]] = []
    unresolved: list[dict[str, str]] = []
    # A missing open_time produces no malformed row to check. It MUST be
    # detected separately; a good-looking close_time cannot hide an absent bar.
    prior: pd.Timestamp | None = None
    for value in result["datetime"]:
        opened = _utc_naive(value)
        if prior is not None and opened - prior != _HOUR:
            # Report only gaps intersecting the audited time range.
            if (lower is None or opened >= lower) and (upper is None or prior <= upper):
                unresolved.append({
                    "open_time": (prior + _HOUR).isoformat(),
                    "original_close_time": "",
                    "issue": "MISSING_OR_NONHOURLY_1H_OPEN",
                    "reason": (
                        f"相邻1H开盘={prior.isoformat()} -> {opened.isoformat()}；"
                        f"预期下一根={(prior + _HOUR).isoformat()}，不能以空缺期间无成交代替"
                    ),
                })
        prior = opened
    # 4H candles have their own time coverage. Matching OHLCV is not enough
    # when both caches originated from one partial source.
    if "close_time" not in higher.columns:
        raise ValueError("4H 行情缺少 close_time，不能独立确认 4H 时段完整")
    previous_4h: pd.Timestamp | None = None
    for _, parent in higher.iterrows():
        opened = _utc_naive(parent["datetime"])
        if previous_4h is not None and opened - previous_4h != _FOUR_HOURS:
            if (lower is None or opened >= lower) and (upper is None or previous_4h <= upper):
                unresolved.append({
                    "open_time": (previous_4h + _FOUR_HOURS).isoformat(),
                    "original_close_time": "",
                    "issue": "MISSING_OR_NON4HOURLY_4H_OPEN",
                    "reason": f"相邻4H开盘={previous_4h.isoformat()} -> {opened.isoformat()}",
                })
        previous_4h = opened
        if abs(opened - opened.floor("4h")) > _EPSILON:
            if (lower is None or opened + _FOUR_HOURS >= lower) and (upper is None or opened <= upper):
                unresolved.append({
                    "open_time": opened.isoformat(),
                    "original_close_time": _utc_naive(parent["close_time"]).isoformat(),
                    "issue": "4H_OPEN_OFF_GRID", "reason": "4H 开盘时间不在 UTC 四小时边界",
                })
        if lower is not None and opened + _FOUR_HOURS < lower:
            continue
        if upper is not None and opened > upper:
            continue
        expected_close = opened + _FOUR_HOURS - _EPSILON
        actual_close = _utc_naive(parent["close_time"])
        if abs(actual_close - expected_close) > _EPSILON:
            unresolved.append({
                "open_time": opened.isoformat(),
                "original_close_time": actual_close.isoformat(),
                "issue": "INCOMPLETE_4H_CLOSE",
                "reason": f"4H预期收盘={expected_close.isoformat()}，实际提前/延迟收盘",
            })
    for index, row in result.iterrows():
        open_time = _utc_naive(row["datetime"])
        if lower is not None and open_time < lower:
            continue
        if upper is not None and open_time > upper:
            continue
        issue = _close_issue(row)
        if not issue:
            continue
        detail = {"open_time": open_time.isoformat(), "original_close_time": _utc_naive(row["close_time"]).isoformat(), "issue": issue}
        if issue == "OPEN_TIME_NOT_ON_HOURLY_GRID":
            detail["reason"] = "非整点开盘的 K 线不能重标为标准 1H"
            unresolved.append(detail)
            continue
        reconciled, reason = _matching_4h(result, higher, open_time)
        if not reconciled:
            detail["reason"] = reason
            unresolved.append(detail)
            continue
        fixed_close = open_time + _HOUR - _EPSILON
        result.at[index, "close_time"] = fixed_close
        detail["fixed_close_time"] = fixed_close.isoformat()
        detail["reason"] = reason
        modified.append(detail)
    report = {"repaired": len(modified), "unresolved": len(unresolved), "repaired_details": modified, "unresolved_details": unresolved}
    if strict and unresolved:
        # Include a few separate classes of violations so missing 1H and
        # partial 4H cannot be overlooked behind a first malformed timestamp.
        examples: dict[str, dict[str, str]] = {}
        for item in unresolved:
            examples.setdefault(item["issue"], item)
        raise ValueError(
            "本地 1H/4H 时段完整性检查未通过；"
            f"异常数={len(unresolved)}，分类示例={list(examples.values())[:4]}。"
            "已停止回测，未更改原始 CSV；不能用 4H 合成或空值代替缺失 1H。"
        )
    return result, report
