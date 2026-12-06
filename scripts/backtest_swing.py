# scripts/backtest_swing.py

"""Swing unified-architecture historical backtest.

唯一合法链路：

Historical Market Data
    ↓
RecommendationEngine
    ↓
RecommendationResult
    ↓
ACTIONABLE TradePlan
    ↓
SwingTradeEvaluator
    ↓
Execution Result

v23.44: --sr_mode dual_luxalgo 选择独立的非商业研究策略路径：
两套 LuxAlgo 原生 OB/Breaker -> 挂单计划 -> 独立单仓 1H 固定 RR 撮合。
该路径绕开旧 RecommendationEngine 的确认/TP1/TP2 管理，
但复用官方 Binance USD-M 来源核验及执行行情时钟检查。
它尚未取代实时 RecommendationEngine，也不改变 intraday/spot。

以下约束仅适用于既有 structure_first / legacy 路径：

- 直接 import SwingScreener；
- 直接 import SwingEvidenceScorer；
- 直接 import SwingTradePlanner；
- 调用 build_swing_plan()；
- 自己判断 RR；
- 自己判断 Evidence threshold；
- 自己把 WATCH 升级为 ACTIONABLE；
- 从旧 market_context 重建计划；
- 使用旧 TradePlan cache；
- 使用 LLM plan cache；
- 根据回测结果改变推荐算法。

RecommendationEngine 是唯一 Recommendation Authority。

回测器只负责：

1. 构造历史决策时刻；
2. 截取当时已经关闭的数据；
3. 调用 RecommendationEngine；
4. 统计 NO_TRADE / WATCH / ACTIONABLE；
5. 对 ACTIONABLE TradePlan 做未来撮合；
6. 记录 MFE / MAE / PnL / R；
7. 输出 Candidate / Recommendation / Execution diagnostics。

时间语义：

4H Candle:
    datetime   = candle open time
    close_time = candle close time

decision_time:
    使用 4H close_time。

Snapshot:
    close_time <= decision_time

Execution:
    execution close_time > decision_time

执行 DataFrame 会将：
    datetime = close_time

传给 SwingTradeEvaluator。

因此 Recommendation 永远不会使用 decision_time
之后才关闭的 Candle。
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import pandas as pd
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table


ROOT_DIR = (
    Path(
        __file__
    )
    .resolve()
    .parent
    .parent
)

if str(
    ROOT_DIR
) not in sys.path:
    sys.path.insert(
        0,
        str(
            ROOT_DIR
        ),
    )


from agent.schemas import (
    MarketSnapshot,
    RecommendationRequest,
    RecommendationResult,
    SwingCandidate,
    TradePlan,
)
from config.settings import settings
from cryptokolagent.market_data.local_loader import LocalDataLoader
from cryptokolagent.market_data.market_manager import MarketDataManager
from cryptokolagent.market_data.providers.binance_public_legacy import BinancePublicProvider
from cryptokolagent.strategies.swing.execution_evaluator import (
    SwingTradeEvaluator,
)
from scripts.swing_execution_audit import replay_execution
from scripts.execution_clock_guard import audit_and_repair_execution_clock
from engine.recommendation_engine import (
    RECOMMENDATION_ENGINE_VERSION,
    RecommendationEngine,
)
from scripts.swing_backtest_observability import (
    CandidateFunnelRegistry,
    attach_observability,
    timed_recommend,
)
from scripts.swing_sr_failure_autopsy import (
    AUTOPSY_VERSION,
    build_sr_failure_autopsy,
    summarize_sr_failure_autopsies,
)
from scripts.swing_entry_timing_contrast import (
    ENTRY_TIMING_CONTRAST_VERSION,
    build_entry_timing_contrast,
)
from scripts.swing_entry_timing_resimulation import (
    ENTRY_TIMING_RESIM_VERSION,
    build_entry_timing_resimulation,
)


console = Console()


REPORT_FILE = (
    ROOT_DIR
    / "cache"
    / "swing_backtest_report.json"
)

AUTOPSY_REPORT_FILE = (
    ROOT_DIR
    / "cache"
    / "swing_sr_failure_autopsy.json"
)

ENTRY_TIMING_REPORT_FILE = (
    ROOT_DIR
    / "cache"
    / "swing_entry_timing_contrast.json"
)

ENTRY_TIMING_RESIM_REPORT_FILE = (
    ROOT_DIR
    / "cache"
    / "swing_entry_timing_resimulation.json"
)


# ---------------------------------------------------------------------------
# Historical data bootstrap
# ---------------------------------------------------------------------------


def _ensure_backtest_history(
    *,
    symbol: str,
    market_type: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    snapshot_bars: int,
    max_wait_bars: int,
    max_hold_bars: int,
    data_provider: str,
) -> None:
    """Ensure 4H/1H cache coverage without changing trading logic.

    ``auto`` and ``binance`` both use Binance public OHLCV only for missing
    prefix/suffix ranges. ``local`` performs no network access and preserves the
    previous fail-fast behavior when files are absent.
    """

    provider_mode = str(data_provider or "auto").lower().strip()
    if provider_mode == "local":
        return
    if provider_mode not in {"auto", "binance"}:
        raise ValueError(f"unsupported data provider: {data_provider}")

    signal_tf = pd.Timedelta(hours=4)
    warmup_bars = max(1, int(snapshot_bars))
    history_start = start - signal_tf * warmup_bars

    # start/end define recommendation decision times. Give executions enough
    # future bars to resolve plans created near the final decision boundary.
    resolution_bars = max(1, int(max_wait_bars) + int(max_hold_bars) + 1)
    history_end = end + signal_tf * resolution_bars

    provider = BinancePublicProvider(market_type)
    manager = MarketDataManager(provider=provider)
    result = manager.ensure_history_range(
        symbol,
        ("4h", "1h"),
        start=history_start,
        end=history_end,
        refresh=True,
        market_type=market_type,
    )

    duration = {
        "4h": pd.Timedelta(hours=4),
        "1h": pd.Timedelta(hours=1),
    }
    failures: list[str] = []
    for timeframe in ("4h", "1h"):
        frame = result.frames.get(timeframe)
        if frame is None or frame.empty:
            failures.append(f"{timeframe}: no data")
            continue

        first_close = pd.Timestamp(frame.iloc[0]["close_time"])
        last_close = pd.Timestamp(frame.iloc[-1]["close_time"])
        # A symbol can legitimately list after the requested start; do not
        # fabricate pre-listing candles. Coverage is mandatory through the
        # requested decision end, while the first available candle is reported
        # only for diagnostics.
        if last_close < end:
            failures.append(
                f"{timeframe}: data ends at {last_close}, before {end}"
            )

    if failures:
        warning_text = "; ".join(result.snapshot.warnings or [])
        suffix = f" | provider warnings: {warning_text}" if warning_text else ""
        raise RuntimeError(
            "historical market-data coverage incomplete for "
            f"{symbol} {market_type}: "
            + "; ".join(failures)
            + suffix
        )

    console.print(
        "[dim]Data cache ready | "
        f"{symbol} {market_type} | "
        f"{history_start} -> {history_end} | provider={provider_mode}[/dim]"
    )


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _finite(
    value: Any,
    default: float = 0.0,
) -> float:
    try:
        number = float(
            value
        )
    except (
        TypeError,
        ValueError,
        OverflowError,
    ):
        return float(
            default
        )

    return (
        number
        if math.isfinite(
            number
        )
        else float(
            default
        )
    )


def _time(
    value: Any,
) -> pd.Timestamp:
    """统一为 UTC-naive Timestamp。"""

    parsed = pd.to_datetime(
        value,
        errors="coerce",
        utc=True,
    )

    if pd.isna(
        parsed
    ):
        raise ValueError(
            f"无效时间: {value!r}"
        )

    return (
        pd.Timestamp(
            parsed
        )
        .tz_convert(
            None
        )
    )


def _iso(
    value: Any,
) -> str:
    return _time(
        value
    ).isoformat()


def _dedupe(
    values: Iterable[str],
) -> list[str]:
    result: list[str] = []

    for value in values:
        text = str(
            value
        ).strip()

        if (
            text
            and text not in result
        ):
            result.append(
                text
            )

    return result


# v23.52: native 1D BTC prewarm must be independent of the execution range.
# This is the v23.48 comparison's deliberate research start, not a new signal.
NATIVE_BTC_DAILY_HISTORY_START = pd.Timestamp("2020-01-01")


def _native_btc_daily_snapshot(
    daily: pd.DataFrame,
    *,
    decision_time: pd.Timestamp,
    snapshot_bars: int,
    first_snapshot: bool,
) -> pd.DataFrame:
    """Provide causal native 1D input from the verified local PERPETUAL cache.

    First decision: entire 2020-01-01..decision_time history for reproducible
    original native zone IDs. Later decisions: only a bounded overlap, since
    NativeDailyZoneTape has already ingested the earlier closed bars.
    Every returned close_time must be <= decision_time; NEVER expose future OHLC.
    """
    if daily is None or daily.empty or "datetime" not in daily or "close_time" not in daily:
        raise RuntimeError("NATIVE_1D_LOCAL_DAILY_CACHE_MISSING")
    decision = _time(decision_time)
    close_times = daily["close_time"]
    # _frame has normalized and sorted all candle time columns on loading.
    end = int(close_times.searchsorted(decision, side="right"))
    if end <= 0:
        raise RuntimeError(f"NATIVE_1D_NO_CLOSED_DAILY_CANDLES: decision={decision}")

    if first_snapshot:
        begin = int(daily["datetime"].searchsorted(
            NATIVE_BTC_DAILY_HISTORY_START, side="left"))
        if (begin >= end or
                pd.Timestamp(daily.iloc[begin]["datetime"]) != NATIVE_BTC_DAILY_HISTORY_START):
            available = daily.iloc[0]["datetime"]
            raise RuntimeError(
                "NATIVE_1D_BTC_2020_PREWARM_REQUIRED: "
                f"本地 PERPETUAL 1D 缓存缺少 2020-01-01 起点，"
                f"cache_first={available}, decision={decision}; 禁止下载或使用未来数据"
            )
    else:
        begin = max(0, end - max(int(snapshot_bars), 1))

    out = daily.iloc[begin:end].copy(deep=False)
    if first_snapshot:
        gaps = out["close_time"].diff().iloc[1:]
        if not ((gaps - pd.Timedelta(days=1)).abs()
                <= pd.Timedelta(milliseconds=2)).all():
            first_gap = gaps.loc[(gaps - pd.Timedelta(days=1)).abs()
                                 > pd.Timedelta(milliseconds=2)].index[0]
            raise RuntimeError(
                f"NATIVE_1D_HISTORY_GAP: 预热日线不连续，row={first_gap}"
            )
    if out.empty or bool((out["close_time"] > decision).any()):
        raise RuntimeError("NATIVE_1D_FUTURE_CANDLE_OR_EMPTY_SNAPSHOT")
    return out


def _swing_diagnostic_count(name: str, value: Any) -> int:
    """Protect counter aggregation against diagnostic error-message strings."""
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(
            f"Swing Screener diagnostic {name}={value!r}; "
            "原生 1D 数据尚未正确预热或发生输入错误，停止回测"
        ) from exc
    if isinstance(value, str) or count < 0 or count != value:
        raise RuntimeError(
            f"Swing Screener diagnostic {name}={value!r} "
            "不是合法非负整数计数；停止回测"
        )
    return count


def _frame(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """统一历史 OHLCV 时间语义。"""

    if (
        frame is None
        or frame.empty
    ):
        raise ValueError(
            "行情数据为空"
        )

    result = (
        frame.copy()
    )

    required = {
        "datetime",
        "open",
        "high",
        "low",
        "close",
    }

    missing = sorted(
        required
        - set(
            result.columns
        )
    )

    if missing:
        raise ValueError(
            "行情数据缺少字段: "
            + ", ".join(
                missing
            )
        )

    result[
        "datetime"
    ] = pd.to_datetime(
        result[
            "datetime"
        ],
        errors="coerce",
        utc=True,
    ).dt.tz_convert(
        None
    )

    if (
        "close_time"
        in result.columns
    ):
        result[
            "close_time"
        ] = pd.to_datetime(
            result[
                "close_time"
            ],
            errors="coerce",
            utc=True,
        ).dt.tz_convert(
            None
        )

    else:
        raise ValueError(
            "历史回测要求数据包含 close_time；"
            "禁止退回仅按 datetime/open_time "
            "判断 Candle 是否已关闭"
        )

    for column in (
        "open",
        "high",
        "low",
        "close",
    ):
        result[
            column
        ] = pd.to_numeric(
            result[
                column
            ],
            errors="coerce",
        )

    result = (
        result.dropna(
            subset=[
                "datetime",
                "close_time",
                "open",
                "high",
                "low",
                "close",
            ]
        )
        .sort_values(
            "datetime",
            kind="stable",
        )
        .drop_duplicates(
            subset=[
                "datetime"
            ],
            keep="last",
        )
        .reset_index(
            drop=True
        )
    )

    if result.empty:
        raise ValueError(
            "行情数据清洗后为空"
        )

    invalid = (
        (
            result[
                "open"
            ]
            <= 0
        )
        | (
            result[
                "high"
            ]
            <= 0
        )
        | (
            result[
                "low"
            ]
            <= 0
        )
        | (
            result[
                "close"
            ]
            <= 0
        )
        | (
            result[
                "high"
            ]
            < result[
                "low"
            ]
        )
        | (
            result[
                "high"
            ]
            < result[
                [
                    "open",
                    "close",
                ]
            ].max(
                axis=1
            )
        )
        | (
            result[
                "low"
            ]
            > result[
                [
                    "open",
                    "close",
                ]
            ].min(
                axis=1
            )
        )
        | (
            result[
                "close_time"
            ]
            <= result[
                "datetime"
            ]
        )
    )

    if bool(
        invalid.any()
    ):
        raise ValueError(
            "行情数据存在无效 OHLC "
            "或 close_time <= datetime"
        )

    return result


# ---------------------------------------------------------------------------
# Historical execution window
# ---------------------------------------------------------------------------


def _execution_future(
    execution_frame: pd.DataFrame,
    *,
    decision_time: pd.Timestamp,
    max_bars: int,
) -> pd.DataFrame:
    """生成严格位于 decision_time 之后的执行 Candle。

    原始行情：
        datetime   = open time
        close_time = close time

    Evaluator 接收到的：
        datetime = close_time

    这样：
        decision_time = 04:00

    第一根合法 1H execution Candle：
        open  = 04:00
        close = 05:00

    会以：
        datetime = 05:00

    进入 Evaluator。

    因此不需要人为跳过第一根未来执行 Candle。
    """

    future = (
        execution_frame.loc[
            execution_frame[
                "close_time"
            ]
            > decision_time
        ]
        .head(
            max(
                int(
                    max_bars
                ),
                1,
            )
        )
        .copy()
        .reset_index(
            drop=True
        )
    )

    if future.empty:
        return future

    future[
        "source_open_time"
    ] = future[
        "datetime"
    ]

    future[
        "datetime"
    ] = future[
        "close_time"
    ]

    return future


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def _candidate_payload(
    candidate: SwingCandidate,
) -> Dict[str, Any]:
    evidence = (
        candidate.evidence
    )

    return {
        "candidate_id": (
            candidate
            .candidate_id
        ),
        "symbol": (
            candidate.symbol
        ),
        "direction": (
            candidate.direction
        ),
        "stage": (
            candidate.stage
        ),
        "created_at": (
            candidate.created_at
        ),
        "updated_at": (
            candidate.updated_at
        ),
        "expires_at": (
            candidate.expires_at
        ),
        "anchor_level": (
            candidate.anchor_level
        ),
        "invalidation_level": (
            candidate
            .invalidation_level
        ),
        "reason_codes": list(
            candidate
            .reason_codes
        ),
        "strategy_version": (
            candidate
            .strategy_version
        ),
        "event_types": [
            event.event_type
            for event
            in candidate.events
        ],
        "event_ids": [
            event.event_id
            for event
            in candidate.events
        ],
        "evidence_score": (
            evidence.total_score
            if evidence
            is not None
            else None
        ),
        "evidence_confidence": (
            evidence.confidence
            if evidence
            is not None
            else None
        ),
        "evidence_components": (
            dict(
                evidence.components
            )
            if evidence
            is not None
            else {}
        ),
        "evidence_flags": (
            list(
                evidence.evidence
            )
            if evidence
            is not None
            else []
        ),
        "evidence_warnings": (
            list(
                evidence.warnings
            )
            if evidence
            is not None
            else []
        ),
    }


def _update_candidate_registry(
    registry: Dict[
        str,
        Dict[
            str,
            Any,
        ]
    ],
    *,
    result: RecommendationResult,
    decision_time: pd.Timestamp,
) -> None:
    candidate = (
        result.candidate
    )

    if not isinstance(
        candidate,
        SwingCandidate,
    ):
        return

    candidate_id = (
        candidate.candidate_id
    )

    timestamp = (
        decision_time.isoformat()
    )

    payload = (
        _candidate_payload(
            candidate
        )
    )

    existing = (
        registry.get(
            candidate_id
        )
    )

    if existing is None:
        registry[
            candidate_id
        ] = {
            "candidate_id": (
                candidate_id
            ),
            "first_seen": (
                timestamp
            ),
            "last_seen": (
                timestamp
            ),
            "recommendation_state_counts": {
                result.state: 1,
            },
            "latest": (
                payload
            ),
        }

        return

    existing[
        "last_seen"
    ] = timestamp

    states = (
        existing.setdefault(
            "recommendation_state_counts",
            {},
        )
    )

    states[
        result.state
    ] = int(
        states.get(
            result.state,
            0,
        )
    ) + 1

    existing[
        "latest"
    ] = payload


def _order_diagnostics(
    plan: TradePlan,
    future: pd.DataFrame,
    *,
    wait_execution_bars: int,
) -> Dict[str, Any]:
    """记录挂单等待阶段的触碰与踏空信息。

    只做 diagnostics，
    不改变订单结果。
    """

    entry = _finite(
        plan.plan.entry_target,
        0.0,
    )

    stop = _finite(
        plan.plan.stop_loss,
        0.0,
    )

    action = str(
        plan.plan.action
    ).upper()

    if (
        entry <= 0
        or stop <= 0
        or future.empty
    ):
        return {}

    wait = (
        future.head(
            max(
                int(
                    wait_execution_bars
                ),
                1,
            )
        )
    )

    if wait.empty:
        return {}

    risk = abs(
        entry
        - stop
    )

    if risk <= 0:
        return {}

    if action == "LONG":
        best_touch = _finite(
            wait[
                "low"
            ].min()
        )

        best_favorable = max(
            _finite(
                wait[
                    "high"
                ].max()
            )
            - entry,
            0.0,
        )

        missed = max(
            best_touch
            - entry,
            0.0,
        )

    else:
        best_touch = _finite(
            wait[
                "high"
            ].max()
        )

        best_favorable = max(
            entry
            - _finite(
                wait[
                    "low"
                ].min()
            ),
            0.0,
        )

        missed = max(
            entry
            - best_touch,
            0.0,
        )

    return {
        "planned_entry": round(
            entry,
            8,
        ),
        "initial_risk_distance": round(
            risk,
            8,
        ),
        "wait_window_best_touch_price": round(
            best_touch,
            8,
        ),
        "wait_window_missed_points": round(
            missed,
            8,
        ),
        "wait_window_missed_r": round(
            missed
            / risk,
            6,
        ),
        "wait_window_best_favorable_points": round(
            best_favorable,
            8,
        ),
        "wait_window_best_favorable_r": round(
            best_favorable
            / risk,
            6,
        ),
    }


# ---------------------------------------------------------------------------
# Truth-first S/R snapshot extraction for diagnostics
# ---------------------------------------------------------------------------


def _candidate_sr_entry_snapshot(candidate: Any) -> Dict[str, Any]:
    """Extract the exact selected entry-zone facts already carried by Candidate.

    This is diagnostic transport only. It does not recompute or re-score the
    setup and it never feeds back into RecommendationEngine. Raw reference
    evidence (including pivot timestamps when available) is preserved so the
    stop-out autopsy can compare the traded zone with the actual historical
    structure that produced it.
    """
    for event in list(getattr(candidate, "events", None) or []):
        details = getattr(event, "details", None) or {}
        if not isinstance(details, Mapping):
            continue
        facts = details.get("structure_zone_facts")
        if not isinstance(facts, Mapping):
            continue
        ai_context = facts.get("ai_sr_context") or {}
        selected = (ai_context.get("selected_entry_zone") or {}) if isinstance(ai_context, Mapping) else {}
        return {
            "trade_direction": facts.get("trade_direction"),
            "zone_low": facts.get("zone_low"),
            "zone_high": facts.get("zone_high"),
            "zone_center": facts.get("entry_zone_center"),
            "entry_zone_side": facts.get("entry_zone_side"),
            "entry_role": facts.get("entry_zone_role"),
            "entry_role_proven": facts.get("entry_zone_role_proven"),
            "entry_role_confirmation_required": facts.get("entry_zone_role_confirmation_required"),
            "entry_role_reaction_count": facts.get("entry_zone_role_reaction_count"),
            "opposite_role_reaction_count": facts.get("entry_zone_opposite_role_reaction_count"),
            "entry_role_anchor_count": facts.get("entry_zone_role_anchor_count"),
            "opposite_role_anchor_count": facts.get("entry_zone_opposite_role_anchor_count"),
            "passive_eligible": facts.get("passive_eligible"),
            "engine_touch_count": facts.get("entry_zone_touch_count"),
            "engine_reaction_count": facts.get("entry_zone_reaction_count"),
            "engine_median_reaction_atr": facts.get("entry_zone_median_reaction_atr"),
            "engine_sources": list(facts.get("entry_zone_sources") or []),
            "engine_methods": list(facts.get("entry_zone_methods") or []),
            "engine_timeframes": list(facts.get("entry_zone_timeframes") or []),
            "raw_reference_evidence": list(selected.get("evidence") or []) if isinstance(selected, Mapping) else [],
        }
    return {}


# ---------------------------------------------------------------------------
# Execution result classification
# ---------------------------------------------------------------------------


COMPLETED_TRADE_STATUSES = {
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


def _is_completed_trade(
    record: Mapping[
        str,
        Any,
    ],
) -> bool:
    return str(
        record.get(
            "status",
            "",
        )
    ).upper() in (
        COMPLETED_TRADE_STATUSES
    )


def _is_filled_attempt(
    record: Mapping[
        str,
        Any,
    ],
) -> bool:
    return bool(
        record.get(
            "fill_time"
        )
    )


# ---------------------------------------------------------------------------
# Report summary
# ---------------------------------------------------------------------------


def _summary(
    *,
    execution_records: List[
        Dict[
            str,
            Any,
        ]
    ],
    scanned_decisions: int,
    data_skips: int,
    recommendation_state_counts: Counter,
    recommendation_reason_counts: Counter,
    selected_stage_counts: Counter,
    candidate_registry: Dict[
        str,
        Dict[
            str,
            Any,
        ]
    ],
    unique_actionable_candidates: set[str],
    execution_attempts: int,
    execution_blocked_active_position: int,
    duplicate_candidate_execution_skips: int,
    execution_status_counts: Counter,
    snapshot_diagnostics: Counter,
    execution_timeframe: str,
) -> Dict[str, Any]:
    completed = [
        record
        for record
        in execution_records
        if _is_completed_trade(
            record
        )
    ]

    filled_attempts = [
        record
        for record
        in execution_records
        if _is_filled_attempt(
            record
        )
    ]

    wins = [
        record
        for record
        in completed
        if _finite(
            record.get(
                "r_multiple"
            )
        )
        > 0
    ]

    losses = [
        record
        for record
        in completed
        if _finite(
            record.get(
                "r_multiple"
            )
        )
        < 0
    ]

    flat = [
        record
        for record
        in completed
        if abs(
            _finite(
                record.get(
                    "r_multiple"
                )
            )
        )
        <= 1e-12
    ]

    gross_profit = sum(
        max(
            _finite(
                record.get(
                    "pnl_usd"
                )
            ),
            0.0,
        )
        for record
        in completed
    )

    gross_loss = abs(
        sum(
            min(
                _finite(
                    record.get(
                        "pnl_usd"
                    )
                ),
                0.0,
            )
            for record
            in completed
        )
    )

    gross_profit_r = sum(
        max(
            _finite(record.get("r_multiple")),
            0.0,
        )
        for record in completed
    )
    gross_loss_r = abs(
        sum(
            min(
                _finite(record.get("r_multiple")),
                0.0,
            )
            for record in completed
        )
    )

    unique_stages = Counter()

    for item in (
        candidate_registry.values()
    ):
        latest = (
            item.get(
                "latest"
            )
            or {}
        )

        stage = (
            latest.get(
                "stage"
            )
        )

        if stage:
            unique_stages[
                str(
                    stage
                )
            ] += 1

    return {
        "scanned_decisions": (
            scanned_decisions
        ),
        "data_skips": (
            data_skips
        ),
        "recommendation_state_counts": dict(
            recommendation_state_counts
        ),
        "recommendation_reason_counts": dict(
            recommendation_reason_counts
        ),
        "selected_candidate_stage_counts": dict(
            selected_stage_counts
        ),
        "unique_candidate_count": len(
            candidate_registry
        ),
        "unique_candidate_latest_stage_counts": dict(
            unique_stages
        ),
        "unique_actionable_candidate_count": len(
            unique_actionable_candidates
        ),
        "execution_attempt_count": (
            execution_attempts
        ),
        "execution_blocked_active_position": (
            execution_blocked_active_position
        ),
        "duplicate_candidate_execution_skips": (
            duplicate_candidate_execution_skips
        ),
        "execution_status_counts": dict(
            execution_status_counts
        ),
        "snapshot_candidate_diagnostics_aggregate": dict(
            snapshot_diagnostics
        ),
        "execution_timeframe": (
            execution_timeframe
        ),
        "filled_attempt_count": len(
            filled_attempts
        ),
        "completed_trade_count": len(
            completed
        ),
        "win_count": len(
            wins
        ),
        "loss_count": len(
            losses
        ),
        "flat_count": len(
            flat
        ),
        "win_rate_pct": round(
            len(
                wins
            )
            / max(
                len(
                    completed
                ),
                1,
            )
            * 100.0,
            4,
        ),
        # Backward-compatible alias: historical `profit_factor` used USD PnL.
        "profit_factor": (
            round(gross_profit / gross_loss, 6)
            if gross_loss > 0
            else None
        ),
        "profit_factor_usd": (
            round(gross_profit / gross_loss, 6)
            if gross_loss > 0
            else None
        ),
        "profit_factor_r": (
            round(gross_profit_r / gross_loss_r, 6)
            if gross_loss_r > 0
            else (None if gross_profit_r <= 0 else float("inf"))
        ),
        "gross_profit_r": round(gross_profit_r, 8),
        "gross_loss_r": round(gross_loss_r, 8),
        "total_r": round(
            sum(
                _finite(
                    record.get(
                        "r_multiple"
                    )
                )
                for record
                in completed
            ),
            8,
        ),
        "total_pnl_usd": round(
            sum(
                _finite(
                    record.get(
                        "pnl_usd"
                    )
                )
                for record
                in completed
            ),
            2,
        ),
        "average_r": (
            round(
                sum(
                    _finite(
                        record.get(
                            "r_multiple"
                        )
                    )
                    for record
                    in completed
                )
                / len(
                    completed
                ),
                8,
            )
            if completed
            else None
        ),
        "average_mfe_r": (
            round(
                sum(
                    _finite(
                        record.get(
                            "mfe_r"
                        )
                    )
                    for record
                    in completed
                )
                / len(
                    completed
                ),
                8,
            )
            if completed
            else None
        ),
        "average_mae_r": (
            round(
                sum(
                    _finite(
                        record.get(
                            "mae_r"
                        )
                    )
                    for record
                    in completed
                )
                / len(
                    completed
                ),
                8,
            )
            if completed
            else None
        ),
    }


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------


def _print_summary(
    summary: Mapping[
        str,
        Any,
    ],
) -> None:
    table = Table(
        title=(
            "4H Swing Unified Architecture Backtest"
        ),
        show_header=True,
    )

    table.add_column(
        "指标"
    )

    table.add_column(
        "数值"
    )

    state_counts = (
        summary.get(
            "recommendation_state_counts"
        )
        or {}
    )

    table.add_row(
        "扫描决策时刻",
        str(
            summary.get(
                "scanned_decisions",
                0,
            )
        ),
    )

    table.add_row(
        "NO_TRADE",
        str(
            state_counts.get(
                "NO_TRADE",
                0,
            )
        ),
    )

    table.add_row(
        "WATCH",
        str(
            state_counts.get(
                "WATCH",
                0,
            )
        ),
    )

    table.add_row(
        "ACTIONABLE",
        str(
            state_counts.get(
                "ACTIONABLE",
                0,
            )
        ),
    )

    table.add_row(
        "Unique Candidates",
        str(
            summary.get(
                "unique_candidate_count",
                0,
            )
        ),
    )

    table.add_row(
        "Unique Actionable Candidates",
        str(
            summary.get(
                "unique_actionable_candidate_count",
                0,
            )
        ),
    )

    table.add_row(
        "实际执行尝试",
        str(
            summary.get(
                "execution_attempt_count",
                0,
            )
        ),
    )

    table.add_row(
        "活跃仓位/挂单阻止执行",
        str(
            summary.get(
                "execution_blocked_active_position",
                0,
            )
        ),
    )

    table.add_row(
        "重复 Candidate 执行跳过",
        str(
            summary.get(
                "duplicate_candidate_execution_skips",
                0,
            )
        ),
    )

    table.add_row(
        "执行周期",
        str(
            summary.get(
                "execution_timeframe",
                "",
            )
        ),
    )

    table.add_row(
        "成交尝试",
        str(
            summary.get(
                "filled_attempt_count",
                0,
            )
        ),
    )

    table.add_row(
        "完成交易",
        str(
            summary.get(
                "completed_trade_count",
                0,
            )
        ),
    )

    table.add_row(
        "盈利 / 亏损 / 平",
        (
            f"{summary.get('win_count', 0)}"
            " / "
            f"{summary.get('loss_count', 0)}"
            " / "
            f"{summary.get('flat_count', 0)}"
        ),
    )

    table.add_row(
        "胜率",
        (
            f"{_finite(summary.get('win_rate_pct')):.2f}%"
        ),
    )

    profit_factor_r = summary.get("profit_factor_r")
    profit_factor_usd = summary.get("profit_factor_usd")

    table.add_row(
        "Profit Factor (net R)",
        (
            "INF"
            if profit_factor_r == float("inf")
            else (f"{float(profit_factor_r):.3f}" if profit_factor_r is not None else "N/A")
        ),
    )
    table.add_row(
        "Profit Factor ($, after sizing/costs)",
        (
            f"{float(profit_factor_usd):.3f}"
            if profit_factor_usd is not None
            else "N/A"
        ),
    )

    table.add_row(
        "累计净 R（已结算）",
        (
            f"{_finite(summary.get('total_r')):+.3f}R"
        ),
    )

    table.add_row(
        "累计 PnL",
        (
            f"${_finite(summary.get('total_pnl_usd')):+,.2f}"
        ),
    )

    console.print(
        table
    )


def _print_observability(observability: Mapping[str, Any]) -> None:
    """Print only active S/R-path engineering observability.

    v23.13 intentionally removes legacy playbook/regime/confluence diagnostic
    tables from the primary backtest output.  Those abstractions are not used
    as evidence that a human-style S/R judgement is correct.
    """
    funnel = observability.get("funnel") or {}
    sequential = observability.get("sequential_funnel") or {}
    blockers = observability.get("primary_blocker_counts") or {}
    timing = observability.get("timing") or {}

    table = Table(title="Active S/R Decision Funnel", show_header=True)
    table.add_column("Stage")
    table.add_column("Unique Candidates", justify="right")
    for key, source in (
        ("internal_unique_candidates", funnel),
        ("setup_ready", sequential),
        ("price_action_confirmed", {"price_action_confirmed": funnel.get("ever_price_action_confirmed", 0)}),
        ("passive_limit_ready", {"passive_limit_ready": funnel.get("ever_passive_limit_ready", 0)}),
        ("evidence_sufficient", sequential),
        ("rr_pass", {"rr_pass": funnel.get("ever_rr_pass", 0)}),
        ("actionable", {"actionable": funnel.get("ever_actionable", 0)}),
    ):
        table.add_row(key, str(source.get(key, 0)))
    console.print(table)

    policy_counts = observability.get("entry_policy_unique_candidate_distribution") or {}
    if policy_counts:
        policy_table = Table(title="Entry Policy Mix", show_header=True)
        policy_table.add_column("Entry Policy")
        policy_table.add_column("Unique Candidates", justify="right")
        for key, value in sorted(policy_counts.items(), key=lambda item: (-int(item[1]), str(item[0]))):
            policy_table.add_row(str(key), str(value))
        console.print(policy_table)

    sr_native = observability.get("sr_native_confirmation") or {}
    if sr_native:
        sr_table = Table(title="S/R Interaction Observability", show_header=True)
        sr_table.add_column("Metric")
        sr_table.add_column("Value", justify="right")
        for key in ("candidates", "touch_seen", "confirmation_seen", "passive_ready", "actionable"):
            sr_table.add_row(key, str(sr_native.get(key, 0)))
        sr_table.add_row(
            "confirmation types",
            str(sr_native.get("confirmation_type_unique_candidates") or {}),
        )
        console.print(sr_table)

    blocker_table = Table(title="Primary Blockers", show_header=True)
    blocker_table.add_column("Blocker")
    blocker_table.add_column("Unique Candidates", justify="right")
    for key, value in sorted(blockers.items(), key=lambda item: (-int(item[1]), str(item[0]))):
        blocker_table.add_row(str(key), str(value))
    console.print(blocker_table)

    timing_table = Table(title="Backtest Profiling", show_header=True)
    timing_table.add_column("Component")
    timing_table.add_column("Calls", justify="right")
    timing_table.add_column("Total s", justify="right")
    timing_table.add_column("Mean ms", justify="right")
    for key, value in sorted(
        timing.items(),
        key=lambda item: -float((item[1] or {}).get("total_seconds") or 0.0),
    ):
        timing_table.add_row(
            str(key),
            str((value or {}).get("count", 0)),
            str((value or {}).get("total_seconds", 0.0)),
            str((value or {}).get("mean_ms")),
        )
    console.print(timing_table)


# ---------------------------------------------------------------------------
# Official execution segmentation
# ---------------------------------------------------------------------------


def _entry_policy_from_mode(value: Any) -> str:
    mode = str(value or "").upper().strip()
    if mode in {"PASSIVE_LIMIT", "SR_PASSIVE_LIMIT"}:
        return "PASSIVE_LIMIT"
    if mode == "SR_CONFIRMED_RETEST_LIMIT":
        return "CONFIRMED_RETEST_LIMIT"
    if mode == "MOMENTUM_BREAKOUT":
        return "MOMENTUM"
    if mode:
        return "CONFIRMATION"
    return "UNKNOWN"


def _group_execution_performance(
    records: List[Dict[str, Any]],
    field: str,
) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for item in records:
        if field == "entry_policy":
            key = _entry_policy_from_mode(item.get("entry_mode"))
        else:
            key = str(item.get(field) or "UNKNOWN")
        groups.setdefault(key, []).append(item)
    return {
        key: _execution_policy_summary(values)
        for key, values in sorted(groups.items())
    }


def _execution_year(item: Mapping[str, Any]) -> str:
    raw = str(item.get("decision_time") or item.get("fill_time") or item.get("exit_time") or "")
    try:
        parsed = pd.to_datetime(raw, errors="coerce", utc=True)
    except Exception:
        parsed = pd.NaT
    if pd.isna(parsed):
        return "UNKNOWN"
    return str(pd.Timestamp(parsed).year)


def _group_execution_performance_key(
    records: List[Dict[str, Any]],
    key_fn: Any,
) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for item in records:
        try:
            key = str(key_fn(item) or "UNKNOWN")
        except Exception:
            key = "UNKNOWN"
        groups.setdefault(key, []).append(item)
    return {
        key: _execution_policy_summary(values)
        for key, values in sorted(groups.items())
    }


def _print_group_execution_performance(
    title: str,
    grouped: Mapping[str, Mapping[str, Any]],
) -> None:
    table = Table(title=title, show_header=True)
    table.add_column("Group")
    table.add_column("Attempts", justify="right")
    table.add_column("Filled", justify="right")
    table.add_column("Completed", justify="right")
    table.add_column("W/L", justify="right")
    table.add_column("Win %", justify="right")
    table.add_column("PF(R)", justify="right")
    table.add_column("Net R", justify="right")
    table.add_column("Avg R", justify="right")
    table.add_column("Avg Win", justify="right")
    table.add_column("Avg Loss", justify="right")
    for name, summary in grouped.items():
        pf = summary.get("profit_factor_r")
        pf_text = (
            "INF" if pf == float("inf")
            else (f"{float(pf):.3f}" if pf is not None else "N/A")
        )
        table.add_row(
            str(name),
            str(summary.get("evaluated_candidates", 0)),
            str(summary.get("filled", 0)),
            str(summary.get("completed", 0)),
            f"{summary.get('wins', 0)}/{summary.get('losses', 0)}",
            f"{_finite(summary.get('win_rate_pct')):.1f}",
            pf_text,
            f"{_finite(summary.get('total_r')):+.3f}",
            (f"{float(summary['average_r']):+.3f}" if summary.get("average_r") is not None else "N/A"),
            (f"{float(summary['average_win_r']):+.3f}" if summary.get("average_win_r") is not None else "N/A"),
            (f"{float(summary['average_loss_r']):+.3f}" if summary.get("average_loss_r") is not None else "N/A"),
        )
    console.print(table)



def _selection_admission_audit(records: List[Dict[str, Any]]) -> Dict[str, int]:
    """Verify structural admission invariants across active entry contracts.

    v23.21 keeps the v23.16 structural-anchor admission unchanged, but the
    executable entry mode is now SR_CONFIRMED_RETEST_LIMIT.  The audit must
    therefore verify the same structural contract on both legacy PASSIVE_LIMIT
    records and the new confirmed-retest records.
    """
    out = {
        "completed_confirmation_trades": 0,
        "completed_passive_trades": 0,
        "completed_confirmed_retest_trades": 0,
        "structural_same_role_anchor_absent": 0,
        "structural_opposite_anchors_dominate": 0,
        "structural_anchor_contract_pass": 0,
    }
    for item in records:
        if not _is_completed_trade(item):
            continue
        mode = str(item.get("entry_mode") or "").upper()
        if mode == "SR_NATIVE_CONFIRMATION":
            out["completed_confirmation_trades"] += 1
            continue
        if mode == "PASSIVE_LIMIT":
            out["completed_passive_trades"] += 1
        elif mode == "SR_CONFIRMED_RETEST_LIMIT":
            out["completed_confirmed_retest_trades"] += 1
        else:
            continue

        snap = item.get("sr_entry_zone_snapshot") or {}
        same = int(snap.get("entry_role_anchor_count") or 0)
        opposite = int(snap.get("opposite_role_anchor_count") or 0)
        if same < 1:
            out["structural_same_role_anchor_absent"] += 1
        if opposite > same:
            out["structural_opposite_anchors_dominate"] += 1
        if same >= 1 and same >= opposite:
            out["structural_anchor_contract_pass"] += 1
    return out

def _print_selection_admission_audit(audit: Mapping[str, Any]) -> None:
    table = Table(title="v23.21 Structural Admission / Entry Contract Audit", show_header=True)
    table.add_column("Invariant")
    table.add_column("Count", justify="right")
    table.add_row("completed legacy confirmation trades", str(audit.get("completed_confirmation_trades", 0)))
    table.add_row("completed legacy passive trades", str(audit.get("completed_passive_trades", 0)))
    table.add_row("completed confirmed-retest trades", str(audit.get("completed_confirmed_retest_trades", 0)))
    table.add_row("same-role structural anchor absent", str(audit.get("structural_same_role_anchor_absent", 0)))
    table.add_row("opposite anchors dominate", str(audit.get("structural_opposite_anchors_dominate", 0)))
    table.add_row("structural anchor contract pass", str(audit.get("structural_anchor_contract_pass", 0)))
    console.print(table)

def _confirmed_retest_execution_audit(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize the official v23.21 confirmed-retest execution state machine."""
    rows = [
        item for item in records
        if str(item.get("entry_mode") or "").upper() == "SR_CONFIRMED_RETEST_LIMIT"
    ]
    completed = [item for item in rows if _is_completed_trade(item)]
    wins = sum(_finite(item.get("r_multiple")) > 1e-12 for item in completed)
    losses = sum(_finite(item.get("r_multiple")) < -1e-12 for item in completed)
    return {
        "attempts": len(rows),
        "filled": sum(bool(item.get("fill_time")) for item in rows),
        "completed": len(completed),
        "wins": wins,
        "losses": losses,
        "timing_rejected": sum(str(item.get("status") or "").upper() == "TIMING_REJECTED" for item in rows),
        "confirmed_retest_unfilled": sum(
            str(item.get("status") or "").upper() == "CONFIRMED_RETEST_UNFILLED"
            for item in rows
        ),
        "expired_before_touch": sum(
            str(item.get("status") or "").upper() == "EXPIRED_UNFILLED"
            for item in rows
        ),
        "confirmation_types": dict(Counter(
            str(item.get("confirmation_type") or "NONE")
            for item in rows
        )),
        "filled_confirmation_types": dict(Counter(
            str(item.get("confirmation_type") or "NONE")
            for item in rows
            if item.get("fill_time")
        )),
        "same_bar_ambiguous_fills": sum(
            bool(item.get("same_bar_ambiguous"))
            for item in rows
            if item.get("fill_time")
        ),
        "status_counts": dict(Counter(
            str(item.get("status") or "UNKNOWN").upper()
            for item in rows
        )),
    }


def _print_confirmed_retest_execution_audit(audit: Mapping[str, Any]) -> None:
    if not int(audit.get("attempts", 0) or 0):
        return
    table = Table(title="v23.21 Confirmed-Retest Active Execution Audit", show_header=True)
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for label, key in (
        ("conditional setup attempts", "attempts"),
        ("filled", "filled"),
        ("completed", "completed"),
        ("W/L", None),
        ("timing rejected", "timing_rejected"),
        ("confirmed but no 1H retest", "confirmed_retest_unfilled"),
        ("expired before first touch", "expired_before_touch"),
        ("same-bar ambiguous fills", "same_bar_ambiguous_fills"),
    ):
        if key is None:
            value = f"{audit.get('wins', 0)}/{audit.get('losses', 0)}"
        else:
            value = str(audit.get(key, 0))
        table.add_row(label, value)
    table.add_row("confirmation types", str(audit.get("confirmation_types") or {}))
    table.add_row("filled confirmation types", str(audit.get("filled_confirmation_types") or {}))
    console.print(table)


def _losing_exit_status_summary(
    records: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for item in records:
        if not _is_completed_trade(item):
            continue
        realized = _finite(item.get("r_multiple"))
        if realized >= 0:
            continue
        status = str(item.get("status") or "UNKNOWN").upper()
        groups.setdefault(status, []).append(item)
    result: Dict[str, Dict[str, Any]] = {}
    for status, values in sorted(groups.items()):
        rs = [_finite(item.get("r_multiple")) for item in values]
        result[status] = {
            "count": len(values),
            "total_r": round(sum(rs), 8),
            "average_r": round(sum(rs) / len(rs), 8) if rs else None,
            "same_bar_ambiguous": sum(bool(item.get("same_bar_ambiguous")) for item in values),
        }
    return result


def _print_losing_exit_status_summary(
    grouped: Mapping[str, Mapping[str, Any]],
) -> None:
    table = Table(title="Official Losing Trades by Exit Status", show_header=True)
    table.add_column("Exit Status")
    table.add_column("Losses", justify="right")
    table.add_column("Net R", justify="right")
    table.add_column("Avg R", justify="right")
    table.add_column("Same-bar", justify="right")
    for status, row in grouped.items():
        table.add_row(
            str(status),
            str(row.get("count", 0)),
            f"{_finite(row.get('total_r')):+.3f}",
            f"{_finite(row.get('average_r')):+.3f}",
            str(row.get("same_bar_ambiguous", 0)),
        )
    console.print(table)


def _print_sr_failure_autopsy(
    summary: Mapping[str, Any],
    rows: List[Mapping[str, Any]],
) -> None:
    """Print raw price-path facts for initial stop-outs."""
    table = Table(
        title="S/R Stop-Out Autopsy — Raw Price Paths",
        show_header=True,
    )
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("stop_out_count", str(summary.get("stop_out_count", 0)))
    table.add_row("same_bar_stop_count", str(summary.get("same_bar_stop_count", 0)))
    table.add_row("non_same_bar_stop_count", str(summary.get("non_same_bar_stop_count", 0)))
    table.add_row("pre_stop_mfe_buckets", str(summary.get("pre_stop_mfe_buckets") or {}))
    table.add_row(
        "non-same-bar pre_stop_mfe_buckets",
        str(summary.get("non_same_bar_pre_stop_mfe_buckets") or {}),
    )
    table.add_row(
        "entry role proven / confirmation-required",
        f"{summary.get('entry_role_proven_count', 0)} / "
        f"{summary.get('entry_role_confirmation_required_count', 0)}",
    )
    table.add_row(
        "active entry while role unproven",
        str(summary.get("passive_limit_while_entry_role_unproven_count", 0)),
    )
    table.add_row(
        "prior trade-role zone touches (4H lookback)",
        str(summary.get("trade_role_prior_touch_episode_distribution") or {}),
    )
    table.add_row(
        "multi-visit: last reaction weaker than first",
        f"{summary.get('last_trade_role_reaction_weaker_than_first_count', 0)} / "
        f"{summary.get('comparable_multi_visit_reaction_count', 0)}",
    )
    table.add_row(
        "stop-bar close vs zone",
        str(summary.get("stop_bar_close_state_distribution") or {}),
    )
    table.add_row(
        "stop-bar closed back inside/full reclaim",
        str(summary.get("stop_bar_closed_back_inside_or_better", 0)),
    )
    table.add_row(
        "full zone reclaim after stop <= 3h / 6h / 12h / 24h",
        " / ".join(str(summary.get(key, 0)) for key in (
            "post_stop_full_reclaim_within_3h",
            "post_stop_full_reclaim_within_6h",
            "post_stop_full_reclaim_within_12h",
            "post_stop_full_reclaim_within_24h",
        )),
    )
    table.add_row(
        "reached +1R after stop within 24h",
        str(summary.get("post_stop_reached_plus_1r_within_24h", 0)),
    )
    table.add_row(
        "no full zone reclaim within 24h (complete windows)",
        f"{summary.get('post_stop_no_full_reclaim_within_24h', 0)} / "
        f"{summary.get('post_stop_complete_24h_windows', 0)}",
    )
    table.add_row(
        ">=3 consecutive closes through adverse side",
        str(summary.get("post_stop_three_plus_consecutive_adverse_zone_closes", 0)),
    )
    table.add_row(
        "observed path cohorts (descriptive only)",
        str(summary.get("observed_price_path_counts") or {}),
    )
    console.print(table)

    if not rows:
        return

    detail = Table(
        title="STOPPED_OUT Trade-by-Trade S/R Path Facts",
        show_header=True,
    )
    detail.add_column("Candidate")
    detail.add_column("Side")
    detail.add_column("Entry role")
    detail.add_column("MFE", justify="right")
    detail.add_column("Prior role touches", justify="right")
    detail.add_column("Prior reaction first→last", justify="right")
    detail.add_column("Pre-decision toward", justify="right")
    detail.add_column("Pre-fill toward", justify="right")
    detail.add_column("Stop close")
    detail.add_column("Reclaim h", justify="right")
    detail.add_column("Post +1R", justify="right")
    detail.add_column("Adverse closes", justify="right")

    for row in rows:
        cid = str(row.get("candidate_id") or "")
        short_id = cid[-18:] if len(cid) > 18 else cid
        history = row.get("predecision_history") or {}
        first = history.get("first_trade_role_reaction_r")
        last = history.get("last_trade_role_reaction_r")
        reactions = (
            f"{float(first):.2f}→{float(last):.2f}R"
            if first is not None and last is not None
            else "-"
        )
        pre = row.get("predecision_approach") or {}
        pre_bars = int(pre.get("bars") or 0)
        pre_toward = int(pre.get("toward_zone_steps") or 0)
        fill = row.get("prefill_approach") or {}
        fill_bars = int(fill.get("bars") or 0)
        fill_toward = int(fill.get("toward_zone_steps") or 0)
        post = row.get("post_stop") or {}
        reclaim = post.get("first_full_zone_reclaim_hours")
        stop_bar = row.get("stop_bar") or {}
        snapshot = row.get("sr_entry_zone_snapshot") or {}
        if snapshot.get("entry_role_proven"):
            role_text = "PROVEN"
        elif snapshot.get("entry_role_confirmation_required"):
            role_text = "CONFIRM"
        else:
            role_text = "-"
        detail.add_row(
            short_id,
            str(row.get("direction") or ""),
            role_text,
            f"{_finite(row.get('pre_stop_mfe_r')):.2f}R",
            str(history.get("trade_role_touch_episodes", 0)),
            reactions,
            f"{pre_toward}/{max(pre_bars - 1, 0)}",
            f"{fill_toward}/{max(fill_bars - 1, 0)}",
            str(stop_bar.get("close_state_vs_zone") or "-"),
            f"{float(reclaim):.1f}" if reclaim is not None else "-",
            "Y" if post.get("reached_plus_1r_after_stop") else "N",
            str(post.get("max_consecutive_adverse_zone_closes", 0)),
        )
    console.print(detail)


# ---------------------------------------------------------------------------
# Shadow execution policy lab
# ---------------------------------------------------------------------------


def _execution_policy_summary(
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    completed = [
        item
        for item in records
        if str(item.get("status", "")).upper()
        in COMPLETED_TRADE_STATUSES
    ]
    filled = [
        item
        for item in records
        if bool(item.get("fill_time"))
    ]
    wins = [
        item for item in completed
        if _finite(item.get("r_multiple")) > 0
    ]
    losses = [
        item for item in completed
        if _finite(item.get("r_multiple")) < 0
    ]
    positives = sum(
        max(_finite(item.get("r_multiple")), 0.0)
        for item in completed
    )
    negatives = abs(sum(
        min(_finite(item.get("r_multiple")), 0.0)
        for item in completed
    ))
    total_r = sum(
        _finite(item.get("r_multiple"))
        for item in completed
    )
    tp1_reached = [item for item in records if bool(item.get("tp1_reached"))]
    tp2_reached = [item for item in records if bool(item.get("tp2_reached"))]
    return {
        "evaluated_candidates": len(records),
        "filled": len(filled),
        "completed": len(completed),
        "tp1_reached": len(tp1_reached),
        "tp2_reached": len(tp2_reached),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(
            len(wins) / max(len(completed), 1) * 100.0,
            4,
        ),
        "profit_factor_r": (
            round(positives / negatives, 6)
            if negatives > 0
            else (None if positives <= 0 else float("inf"))
        ),
        "total_r": round(total_r, 8),
        "average_r": (
            round(total_r / len(completed), 8)
            if completed else None
        ),
        "average_win_r": (
            round(
                sum(_finite(item.get("r_multiple")) for item in wins)
                / len(wins),
                8,
            )
            if wins else None
        ),
        "average_loss_r": (
            round(
                sum(_finite(item.get("r_multiple")) for item in losses)
                / len(losses),
                8,
            )
            if losses else None
        ),
        "status_counts": dict(Counter(
            str(item.get("status", "UNKNOWN")).upper()
            for item in records
        )),
    }


def _print_entry_timing_contrast(contrast: Mapping[str, Any]) -> None:
    summary = dict(contrast.get("summary") or {})
    version = str(contrast.get("version") or "v23.17.1")
    table = Table(title=f"{version} Entry Timing Contrast Lab — Research Only")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("input execution records", str(summary.get("input_execution_record_count", 0)))
    table.add_row("eligible official filled trades", str(summary.get("eligible_trade_count", 0)))
    table.add_row("skipped execution records", str(summary.get("skipped_record_count", 0)))
    table.add_row("execution time match column", str(summary.get("execution_time_match_column") or "-"))
    table.add_row("skip reasons", str(summary.get("skip_reason_counts") or {}))
    table.add_row("baseline winners / losses", f"{summary.get('baseline_winners', 0)} / {summary.get('baseline_losses', 0)}")
    table.add_row("fill-close state by outcome", str(summary.get("fill_close_state_by_outcome") or {}))
    table.add_row("same-bar ambiguous by outcome", str(summary.get("same_bar_ambiguous_by_outcome") or {}))
    console.print(table)

    gate_table = Table(title="Timing Trigger Proxies — Original Outcome Association Only")
    gate_table.add_column("Gate")
    gate_table.add_column("Pass")
    gate_table.add_column("W/L")
    gate_table.add_column("Assoc. WR")
    gate_table.add_column("Winner kept")
    gate_table.add_column("Loser kept")
    gate_table.add_column("Orig. R")
    labels = {
        "gate_close_not_adverse": "touch close not adverse",
        "gate_full_defend": "touch close full defend",
        "gate_close_not_adverse_next_hold": "not adverse + next hold",
        "gate_full_defend_next_hold": "full defend + next hold",
        "gate_defend_or_fast_reclaim": "defend/hold OR fast reclaim",
        "gate_sweep_full_defend": "sweep + full defend",
    }
    for key, label in labels.items():
        row = dict((summary.get("gates") or {}).get(key) or {})
        wr = row.get("original_outcome_win_rate_pct")
        winner_keep = row.get("winner_retention_pct")
        loser_keep = row.get("loser_retention_pct")
        gate_table.add_row(
            label,
            str(row.get("pass_count", 0)),
            f"{row.get('wins', 0)}/{row.get('losses', 0)}",
            "-" if wr is None else f"{float(wr):.1f}%",
            "-" if winner_keep is None else f"{float(winner_keep):.1f}%",
            "-" if loser_keep is None else f"{float(loser_keep):.1f}%",
            f"{float(row.get('original_outcome_total_r', 0.0)):+.3f}R",
        )
    console.print(gate_table)
    console.print(
        "[dim]Research-only: these rows reuse original outcomes to measure timing discrimination; "
        "they are not later-entry PnL simulations.[/dim]"
    )


def _print_entry_timing_resimulation(resim: Mapping[str, Any]) -> None:
    summary = dict(resim.get("summary") or {})
    version = str(resim.get("version") or "v23.18")

    baseline = Table(title=f"{version} Executable Entry Timing Resimulation — Research Only")
    baseline.add_column("Metric")
    baseline.add_column("Value", justify="right")
    baseline.add_row("eligible official filled", str(summary.get("eligible_official_filled_count", 0)))
    baseline.add_row("baseline completed", str(summary.get("baseline_completed", 0)))
    baseline.add_row(
        "baseline W/L",
        f"{summary.get('baseline_winners', 0)}/{summary.get('baseline_losses', 0)}",
    )
    baseline.add_row(
        "baseline WR",
        "-" if summary.get("baseline_win_rate_pct") is None
        else f"{float(summary.get('baseline_win_rate_pct')):.1f}%",
    )
    baseline.add_row("baseline Total R", f"{float(summary.get('baseline_total_r', 0.0)):+.3f}R")
    baseline.add_row("base skips", str(summary.get("base_skip_reason_counts") or {}))
    console.print(baseline)

    table = Table(title="Causal timing resimulation (confirmed retest LIMIT vs delayed MARKET chase)")
    table.add_column("Policy")
    table.add_column("Triggered", justify="right")
    table.add_column("RR pass", justify="right")
    table.add_column("Completed", justify="right")
    table.add_column("W/L", justify="right")
    table.add_column("WR", justify="right")
    table.add_column("PF(R)", justify="right")
    table.add_column("Net R", justify="right")
    table.add_column("Avg R", justify="right")

    labels = {
        "CONFIRMED_RETEST_1H": "confirm -> original LIMIT retest (1H)",
        "CONFIRMED_RETEST_4H": "confirm -> original LIMIT retest (4H)",
        "FULL_DEFEND_NEXT_OPEN": "1H full defend -> next open",
        "ADAPTIVE_DEFEND_OR_FAST_RECLAIM": "1H defend OR 2H fast reclaim",
        "FULL_DEFEND_NEXT_HOLD": "2H full defend + next hold",
        "DEFEND_OR_FAST_RECLAIM": "2H defend/hold OR fast reclaim",
    }
    for key, row_raw in (resim.get("policies") or {}).items():
        row = dict(row_raw or {})
        wr = row.get("win_rate_pct")
        pf = row.get("profit_factor_r")
        avg_r = row.get("average_r")
        entry_pass = row.get("retest_filled") if str(key).startswith("CONFIRMED_RETEST_") else row.get("rr_passed", 0)
        table.add_row(
            labels.get(str(key), str(key)),
            str(row.get("timing_triggered", 0)),
            str(entry_pass or 0),
            str(row.get("completed", 0)),
            f"{row.get('wins', 0)}/{row.get('losses', 0)}",
            "-" if wr is None else f"{float(wr):.1f}%",
            "-" if pf is None else f"{float(pf):.3f}",
            f"{float(row.get('total_r', 0.0)):+.3f}R",
            "-" if avg_r is None else f"{float(avg_r):+.3f}R",
        )
    console.print(table)

    for key, row_raw in (resim.get("policies") or {}).items():
        row = dict(row_raw or {})
        console.print(
            f"[dim]{labels.get(str(key), str(key))}: "
            f"admission={row.get('admission_counts') or {}}; "
            f"triggers={row.get('trigger_type_counts') or {}}; "
            f"offsets={row.get('trigger_bar_offset_counts') or {}}; "
            f"median_entry_slip={row.get('median_entry_slippage_original_r')}; "
            f"retest_fill_offsets={row.get('retest_fill_bar_offset_counts') or {}}; "
            f"models={row.get('execution_model_counts') or {}}; "
            f"by_year={row.get('by_year') or {}}[/dim]"
        )
    console.print(
        "[dim]Research-only executable counterfactual: confirmed-retest policies activate the original LIMIT "
        "only after 1H defend/fast-reclaim evidence and wait up to 1H or one 4H window for a causal retest. "
        "Legacy chase policies remain as controls. Original structural stop/targets are preserved; chase RR is "
        "rechecked while retest LIMIT keeps original entry geometry. RecommendationEngine market facts are not "
        "rebuilt at the later trigger time.[/dim]"
    )


def _print_execution_policy_lab(
    policy_lab: Mapping[str, Mapping[str, Any]],
) -> None:
    table = Table(
        title="Shadow TP1 Partial-Exit Policy Lab (Execution Only)",
        show_header=True,
    )
    table.add_column("Policy")
    table.add_column("Filled", justify="right")
    table.add_column("Completed", justify="right")
    table.add_column("TP1 Hit", justify="right")
    table.add_column("TP2 Hit", justify="right")
    table.add_column("W/L", justify="right")
    table.add_column("Win %", justify="right")
    table.add_column("PF(R)", justify="right")
    table.add_column("Net R", justify="right")
    table.add_column("Avg Win R", justify="right")
    table.add_column("Avg Loss R", justify="right")
    for name, summary in policy_lab.items():
        pf = summary.get("profit_factor_r")
        pf_text = (
            "INF" if pf == float("inf")
            else (f"{float(pf):.3f}" if pf is not None else "N/A")
        )
        table.add_row(
            name,
            str(summary.get("filled", 0)),
            str(summary.get("completed", 0)),
            str(summary.get("tp1_reached", 0)),
            str(summary.get("tp2_reached", 0)),
            f"{summary.get('wins', 0)}/{summary.get('losses', 0)}",
            f"{_finite(summary.get('win_rate_pct')):.1f}",
            pf_text,
            f"{_finite(summary.get('total_r')):+.3f}",
            (
                f"{float(summary['average_win_r']):+.3f}"
                if summary.get("average_win_r") is not None
                else "N/A"
            ),
            (
                f"{float(summary['average_loss_r']):+.3f}"
                if summary.get("average_loss_r") is not None
                else "N/A"
            ),
        )
    console.print(table)


# ---------------------------------------------------------------------------
# Main backtest
# ---------------------------------------------------------------------------


def run_backtest() -> None:
    parser = (
        argparse.ArgumentParser(
            description=(
                "Swing unified RecommendationEngine "
                "historical backtest"
            )
        )
    )

    parser.add_argument(
        "--symbol",
        default=getattr(
            settings,
            "DEFAULT_SYMBOL",
            "BTCUSDT",
        ),
        help=(
            "交易标的，例如 BTCUSDT / ETHUSDT"
        ),
    )

    parser.add_argument(
        "--market_type",
        choices=[
            "SPOT",
            "PERPETUAL",
        ],
        default="PERPETUAL",
        help=(
            "市场类型"
        ),
    )

    parser.add_argument(
        "--data_provider",
        choices=[
            "auto",
            "local",
            "binance",
        ],
        default="auto",
        help=(
            "历史行情来源。auto 默认优先复用本地缓存，并通过 Binance 公共接口"
            "只补缺失区间；local 禁止联网；binance 使用同样的增量缓存机制。"
        ),
    )

    parser.add_argument(
        "--sr_mode",
        choices=["price_action", "structure_first", "legacy", "native_1d_sr_passive_limit"],
        default="price_action",
        help="Swing 策略模式：structure_first/legacy 为原 RecommendationEngine。",
    )

    # v23.44: two native LuxAlgo algorithms, fixed RR passive orders, portfolio
    # net-cost research execution. Does not mutate old structure_first mode.

    parser.add_argument(
        "--start",
        default=(
            "2021-01-01 00:00:00"
        ),
        help=(
            "Recommendation decision_time 起点"
        ),
    )

    parser.add_argument(
        "--end",
        default=(
            "2025-12-31 23:59:59"
        ),
        help=(
            "Recommendation decision_time 终点"
        ),
    )

    parser.add_argument(
        "--step_hours",
        type=int,
        default=4,
        help=(
            "Recommendation 扫描步长；"
            "必须为4的正整数倍"
        ),
    )

    parser.add_argument(
        "--equity",
        type=float,
        default=10000.0,
        help=(
            "账户权益 USD"
        ),
    )

    parser.add_argument(
        "--snapshot_bars",
        type=int,
        default=120,
        help=(
            "每个 timeframe 提供给 "
            "RecommendationEngine 的历史窗口。"
            "默认120，与 MarketDataManager 当前默认一致。"
        ),
    )

    parser.add_argument(
        "--max_wait_bars",
        type=int,
        default=6,
        help=(
            "TradePlan 最长等待 Entry 的 "
            "4H signal bars 数"
        ),
    )

    parser.add_argument(
        "--max_hold_bars",
        type=int,
        default=36,
        help=(
            "成交后最长持有的 "
            "4H signal bars 数"
        ),
    )

    parser.add_argument(
        "--tp1_ratio",
        type=float,
        default=0.0,
        help=(
            "固定 1R 保护触发位的减仓比例；默认0.00（不强制减仓，仍收紧保护止损）"
        ),
    )

    parser.add_argument(
        "--tp2_ratio",
        type=float,
        default=0.35,
        help=(
            "第一结构目标减仓比例；默认0.35"
        ),
    )

    parser.add_argument(
        "--entry_protection_buffer_r",
        type=float,
        default=0.10,
        help=(
            "达到固定1R保护触发位后，止损相对成本价保留的缓冲；"
            "默认0.10R，即 LONG 在入场价下方0.10R、SHORT 对称处理"
        ),
    )

    parser.add_argument(
        "--target_trail_buffer_r",
        type=float,
        default=0.10,
        help=(
            "进入下一目标阶段后，止损相对上一目标保留的缓冲；默认0.10R"
        ),
    )

    parser.add_argument(
        "--policy_lab_tp1_ratios",
        default="0.00,0.10,0.20,0.25,0.35",
        help=(
            "Shadow exit-policy lab 的 1R 管理止盈比例，逗号分隔；"
            "0.00 表示 1R 不减仓但仍执行现有 1R 后保护性收紧；"
            "不会改变 Recommendation 或正式单仓执行结果"
        ),
    )

    args = (
        parser.parse_args()
    )

    if (
        args.step_hours <= 0
        or args.step_hours
        % 4
        != 0
    ):
        parser.error(
            "--step_hours 必须为正数且为4的整数倍"
        )

    if args.equity <= 0:
        parser.error(
            "--equity 必须大于0"
        )

    if (
        args.snapshot_bars
        <= 0
    ):
        parser.error(
            "--snapshot_bars 必须大于0"
        )

    if (
        args.max_wait_bars
        <= 0
    ):
        parser.error(
            "--max_wait_bars 必须大于0"
        )

    if (
        args.max_hold_bars
        <= 0
    ):
        parser.error(
            "--max_hold_bars 必须大于0"
        )

    start = _time(
        args.start
    )

    end = _time(
        args.end
    )

    if end <= start:
        parser.error(
            "--end 必须晚于 --start"
        )

    market_type = str(
        args.market_type
    ).upper()

    console.print(
        "[bold magenta]"
        "启动 Swing Unified Architecture Backtest | "
        f"{args.symbol} | "
        f"{market_type} | "
        f"{start} -> {end}"
        "[/bold magenta]"
    )

    # --------------------------------------------------------------
    # Data
    # --------------------------------------------------------------

    # v23.36: a PERPETUAL backtest must not silently read an untyped Kaggle
    # cache or a partially installed historical migration. Require the
    # isolated Binance UM 1h/4h/1d cache + provenance before any trading scan.
    if (market_type == "PERPETUAL" and
            str(args.symbol).replace("/", "").replace("_", "").upper() == "BTCUSDT"):
        from cryptokolagent.market_data.incremental_store import IncrementalMarketDataStore
        if str(args.data_provider).lower() != "local":
            raise RuntimeError(
                "BTCUSDT PERPETUAL 历史回测已切换 Binance Data Vision 官方归档；"
                "请先执行 v23.36 数据迁移，随后使用 --data_provider local，"
                "避免 REST 与官方月度归档混合。"
            )
        data_store = IncrementalMarketDataStore()
        btc_symbol = str(args.symbol).replace("/", "").replace("_", "").upper()
        source_manifest = data_store.cache_dir / f"{btc_symbol}_PERPETUAL_source_manifest.json"
        try:
            provenance = json.loads(source_manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                "PERPETUAL 历史回测需要已验证的 Binance USD-M 专用缓存；"
                "先运行 scripts/migrate_binance_um_klines_v23_36.py --install，"
                f"缺少/无效来源清单: {source_manifest}"
            ) from exc
        if (provenance.get("source") != "BINANCE_DATA_VISION_FUTURES_UM_KLINES_1H"
                or provenance.get("market_type") != "PERPETUAL"
                or provenance.get("symbol") != btc_symbol):
            raise RuntimeError(f"PERPETUAL 缓存来源不是 Binance USD-M: {source_manifest}")
        for tf in ("1h", "4h", "1d"):
            canonical = data_store.cache_path(args.symbol, tf, "PERPETUAL")
            if not canonical.is_file():
                raise RuntimeError(f"已声明 Binance UM 数据，但缺少必要周期 {tf}: {canonical}")
        history_first = pd.Timestamp(provenance["first_open_utc"])
        history_last = pd.Timestamp(provenance["last_close_utc"])
        warmup_start = start - pd.Timedelta(hours=4 * int(args.snapshot_bars))
        resolution_end = (end if args.sr_mode == 'price_action' else
                          end + pd.Timedelta(hours=4 * (
                              int(args.max_wait_bars) + int(args.max_hold_bars) + 1)))
        if history_first > warmup_start or history_last < resolution_end:
            raise RuntimeError(
                "Binance UM 合约历史范围不足以完成回测预热/订单结算："
                f"现有={history_first} -> {history_last}, "
                f"至少需要={warmup_start} -> {resolution_end}；"
                "请扩大官方月度归档迁移区间"
            )

    _ensure_backtest_history(
        symbol=args.symbol,
        market_type=market_type,
        start=start,
        end=end,
        snapshot_bars=args.snapshot_bars,
        max_wait_bars=args.max_wait_bars,
        max_hold_bars=args.max_hold_bars,
        data_provider=args.data_provider,
    )

    loader = (
        LocalDataLoader(
            symbol=(
                args.symbol
            ),
            market_type=(
                market_type
            ),
        )
    )

    df_4h = _frame(
        loader.load_timeframe(
            "4h"
        )
    )

    try:
        df_execution = _frame(
            loader.load_timeframe(
                "1h"
            )
        )

        execution_timeframe = (
            "1h"
        )

        bars_per_signal = 4

    except FileNotFoundError:
        df_execution = (
            df_4h.copy()
        )

        execution_timeframe = (
            "4h_fallback"
        )

        bars_per_signal = 1

    # v23.36: verify the actual loader output against the canonical Binance UM
    # cache. Some older loader implementations independently glob rawdata files;
    # a valid manifest alone cannot prove the loader selected the new source.
    if (market_type == "PERPETUAL" and
            str(args.symbol).replace("/", "").replace("_", "").upper() == "BTCUSDT"):
        if execution_timeframe != "1h":
            raise RuntimeError("BTCUSDT PERPETUAL 禁止 4h_fallback：必须加载官方 1H 执行数据")
        for tf, loaded in (("1h", df_execution), ("4h", df_4h)):
            reference = data_store.load_cached(args.symbol, tf, "PERPETUAL")
            if len(loaded) != len(reference) or reference.empty:
                raise RuntimeError(
                    f"{tf} loader 与 Binance UM 专用缓存行数不同："
                    f"loader={len(loaded)}, canonical={len(reference)}；"
                    "请检查 data.loader 是否仍读取 Kaggle 文件"
                )
            fields = ("datetime", "close_time", "open", "high", "low", "close", "volume")
            for field in fields:
                if field in ("datetime", "close_time"):
                    valid = pd.to_datetime(loaded[field], utc=True).equals(
                        pd.to_datetime(reference[field], utc=True))
                else:
                    left = pd.to_numeric(loaded[field], errors="coerce").to_numpy(dtype=float)
                    right = pd.to_numeric(reference[field], errors="coerce").to_numpy(dtype=float)
                    valid = bool(pd.notna(left).all() and pd.notna(right).all() and
                                 ((abs(left - right) <= 1e-7 + 1e-10 * abs(right))).all())
                if not valid:
                    raise RuntimeError(
                        f"{tf} loader 字段 {field} 与官方合约缓存不一致；"
                        "禁止用可能来自 Kaggle/现货的数据进行 PERPETUAL 回测"
                    )

    # v23.52: use the same verified Binance UM local cache for ALL native 1D
    # snapshots. The ordinary loader's 120-day window is insufficient for
    # Pure LONG's initial 2020-01-01 event tape. Do not mix 1D providers.
    native_btc_daily: Optional[pd.DataFrame] = None
    if (market_type == "PERPETUAL" and
            str(args.symbol).replace("/", "").replace("_", "").upper() == "BTCUSDT"):
        native_btc_daily = _frame(
            data_store.load_cached(args.symbol, "1d", "PERPETUAL")
        )

    clock_report: dict[str, Any] = {
        "repaired": 0, "unresolved": 0,
        "repaired_details": [], "unresolved_details": [],
        "semantics": "4H_OHLCV_VERIFIED_CLOSE_TIME_METADATA_ONLY",
    }
    # Local 1H close_time metadata may contain off-grid timestamps. Repair
    # metadata ONLY when four complete on-grid 1H OHLCV candles independently
    # match their cached 4H parent. The local CSV and all prices stay unchanged.
    # Reject unverified anomalies before spending ~40 min on recommendation scan.
    if execution_timeframe == "1h":
        try:
            df_execution, clock_report = audit_and_repair_execution_clock(
                df_execution,
                df_4h,
                start=start - pd.Timedelta(hours=4),
                end=end + pd.Timedelta(hours=4 * (
                    args.max_wait_bars + args.max_hold_bars + 1
                )),
                strict=True,
            )
        except ValueError as exc:
            raise RuntimeError(f"本地执行行情时间/OHLCV完整性检查失败: {exc}") from exc
        if clock_report["repaired"]:
            print(
                "本地执行K线时间元数据已在内存中核验修正: "
                f"{clock_report['repaired']} 根；原 CSV 未更改。"
            )
            for entry in clock_report["repaired_details"][:8]:
                print(
                    f"  {entry['open_time']} close_time "
                    f"{entry['original_close_time']} -> {entry['fixed_close_time']}"
                )

    # BTC Swing v23: ACTIVE, fully from cached 1D/4H/1H bars; no archived trades.
    if args.sr_mode == "price_action":
        if market_type != "PERPETUAL" or str(args.symbol).replace("/", "").replace("_", "").upper() != "BTCUSDT":
            parser.error("BTC_PRICE_ACTION_V23 requires BTCUSDT PERPETUAL")
        if str(args.data_provider).lower() != "local" or native_btc_daily is None:
            parser.error("BTC_PRICE_ACTION_V23 requires verified offline BTC 1D cache")
        if execution_timeframe != "1h":
            parser.error("BTC_PRICE_ACTION_V23 requires 1H execution candles")
        from scripts.price_action_replay import run_frames
        run_frames(native_btc_daily, df_4h, df_execution, start=start, end=end,
                   equity=args.equity, out="cache/btc_price_action_v23_report.json")
        return

    # v23.54: independent native 1D S/R passive limit method within Swing.
    # No BOS/MSS/Candidate Evidence gate, no synthetic TP, no internet.
    if args.sr_mode == "native_1d_sr_passive_limit":
        if market_type != "PERPETUAL" or str(args.symbol).replace("/", "").upper() != "BTCUSDT":
            parser.error("native_1d_sr_passive_limit currently supports verified BTCUSDT PERPETUAL only")
        if str(args.data_provider).lower() != "local" or native_btc_daily is None:
            parser.error("native_1d_sr_passive_limit requires verified local 1D cache")
        if execution_timeframe != "1h":
            parser.error("native_1d_sr_passive_limit requires verified 1H execution candles")
        from scripts.run_native_1d_sr_passive_limit import run_frames
        run_frames(native_btc_daily, df_execution, start=start, end=end,
                   equity=args.equity, out="cache/native_1d_sr_passive_limit_report.json")
        return

    # v23.44: native dual LuxAlgo is intentionally a separate strategy path.
    # Do NOT run the obsolete structure-first RecommendationEngine in this mode:
    # it has its own evidence gates and non-fixed-RR take-profit management.
    # Binance UM source/loader matching and 1H execution-clock preflight above
    # are still required. This is a research backtest, not live advice.

    # --------------------------------------------------------------
    # Decision times
    #
    # 关键变化：
    #
    # 不再使用 4H datetime/open_time 作为 decision_time。
    #
    # 使用真正的：
    #
    #     4H close_time
    #
    # --------------------------------------------------------------

    decision_series = (
        df_4h.loc[
            (
                df_4h[
                    "close_time"
                ]
                >= start
            )
            & (
                df_4h[
                    "close_time"
                ]
                <= end
            ),
            "close_time",
        ]
        .reset_index(
            drop=True
        )
    )

    step_bars = max(
        args.step_hours
        // 4,
        1,
    )

    decision_times = list(
        decision_series.iloc[
            ::step_bars
        ]
    )

    if not decision_times:
        console.print(
            "[bold red]"
            "指定时间范围内没有可用的 "
            "4H close_time。"
            "[/bold red]"
        )

        return

    if not (0.0 <= args.tp1_ratio <= 1.0):
        parser.error("--tp1_ratio 必须在 0 到 1 之间")

    if not (0.0 <= args.tp2_ratio <= 1.0):
        parser.error("--tp2_ratio 必须在 0 到 1 之间")

    if args.tp1_ratio + args.tp2_ratio > 1.0 + 1e-12:
        parser.error("--tp1_ratio + --tp2_ratio 不能大于 1")

    if not (0.0 <= args.entry_protection_buffer_r <= 0.50):
        parser.error("--entry_protection_buffer_r 必须在 0 到 0.50 之间")

    if not (0.0 <= args.target_trail_buffer_r <= 0.50):
        parser.error("--target_trail_buffer_r 必须在 0 到 0.50 之间")

    policy_lab_tp1_ratios: list[float] = []
    for raw_ratio in str(args.policy_lab_tp1_ratios).split(","):
        raw_ratio = raw_ratio.strip()
        if not raw_ratio:
            continue
        try:
            ratio = float(raw_ratio)
        except ValueError:
            parser.error(
                f"无效 --policy_lab_tp1_ratios 值: {raw_ratio!r}"
            )
        if not 0.0 <= ratio <= 1.0:
            parser.error(
                "--policy_lab_tp1_ratios 中所有值必须在 0 到 1 之间"
            )
        if ratio + args.tp2_ratio > 1.0 + 1e-12:
            parser.error(
                "Shadow policy 的 TP1 + TP2 比例不能大于 1"
            )
        if ratio not in policy_lab_tp1_ratios:
            policy_lab_tp1_ratios.append(ratio)

    if not policy_lab_tp1_ratios:
        parser.error("--policy_lab_tp1_ratios 不能为空")

    # --------------------------------------------------------------
    # Only RecommendationEngine owns strategy path
    # --------------------------------------------------------------

    recommendation_engine = (
        RecommendationEngine()
    )
    # Keep the same RecommendationEngine, Evaluator, data and risk configuration
    # for causal side-by-side tests; only swap S/R region construction.
    sr = recommendation_engine.swing_screener.sr_engine
    sr.config = replace(sr.config, construction_mode=args.sr_mode.upper())

    candidate_funnel = CandidateFunnelRegistry(
        evidence_threshold=getattr(
            recommendation_engine,
            "minimum_swing_evidence_score",
            None,
        )
    )
    attach_observability(
        recommendation_engine,
        candidate_funnel,
    )

    evaluator = (
        SwingTradeEvaluator(
            max_wait_bars=(
                args.max_wait_bars
            ),
            max_hold_bars=(
                args.max_hold_bars
            ),
            tp1_ratio=(
                args.tp1_ratio
            ),
            tp2_ratio=(
                args.tp2_ratio
            ),
            entry_protection_buffer_r=(
                args.entry_protection_buffer_r
            ),
            target_trail_buffer_r=(
                args.target_trail_buffer_r
            ),
        )
    )

    policy_lab_evaluators = {
        ratio: SwingTradeEvaluator(
            max_wait_bars=args.max_wait_bars,
            max_hold_bars=args.max_hold_bars,
            tp1_ratio=ratio,
            tp2_ratio=args.tp2_ratio,
            entry_protection_buffer_r=args.entry_protection_buffer_r,
            target_trail_buffer_r=args.target_trail_buffer_r,
        )
        for ratio in policy_lab_tp1_ratios
    }

    policy_lab_candidate_ids: set[str] = set()
    policy_lab_records: Dict[str, List[Dict[str, Any]]] = {
        f"tp1_{ratio:.2f}": []
        for ratio in policy_lab_tp1_ratios
    }

    # --------------------------------------------------------------
    # Diagnostics containers
    # --------------------------------------------------------------

    recommendation_state_counts: Counter = (
        Counter()
    )

    recommendation_reason_counts: Counter = (
        Counter()
    )

    selected_stage_counts: Counter = (
        Counter()
    )

    snapshot_diagnostics: Counter = (
        Counter()
    )

    execution_status_counts: Counter = (
        Counter()
    )

    candidate_registry: Dict[
        str,
        Dict[
            str,
            Any,
        ],
    ] = {}

    execution_records: List[
        Dict[
            str,
            Any,
        ]
    ] = []

    unique_actionable_candidates: set[
        str
    ] = set()

    attempted_candidate_ids: set[
        str
    ] = set()

    data_skips = 0

    # First *successful* native daily snapshot must bootstrap the whole tape.
    native_daily_initialized = False

    execution_attempts = 0

    execution_blocked_active_position = 0

    duplicate_candidate_execution_skips = 0

    # 一个 symbol 当前只允许一个 pending/active trade。
    #
    # 注意：
    # 这个 lock 只阻止执行，
    # 不阻止 RecommendationEngine 继续扫描市场。
    #
    # 因此不会污染 Recommendation statistics。
    execution_lock_until = (
        pd.Timestamp.min
    )

    # --------------------------------------------------------------
    # Main historical loop
    # --------------------------------------------------------------

    with Progress(
        SpinnerColumn(),
        TextColumn(
            "[progress.description]"
            "{task.description}"
        ),
        BarColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(
            (
                "RecommendationEngine "
                "历史扫描..."
            ),
            total=len(
                decision_times
            ),
        )

        for raw_decision_time in (
            decision_times
        ):
            decision_time = (
                _time(
                    raw_decision_time
                )
            )

            # ------------------------------------------------------
            # Historical snapshot
            # ------------------------------------------------------

            snapshot_started = time.perf_counter()

            try:
                snapshots = (
                    loader.get_snapshot(
                        decision_time,
                        window_bars=(
                            args.snapshot_bars
                        ),
                        timeframes=(
                            "4h",
                            "1d",
                        ),
                    )
                )
                if native_btc_daily is not None:
                    # Only closed 1D candles as of this 4H decision. The first
                    # snapshot uses full 2020+ history, then the existing 1D
                    # append-only tape retains it across subsequent decisions.
                    snapshots["1d"] = _native_btc_daily_snapshot(
                        native_btc_daily,
                        decision_time=decision_time,
                        snapshot_bars=args.snapshot_bars,
                        first_snapshot=not native_daily_initialized,
                    )
                candidate_funnel.add_timing(
                    "snapshot_build",
                    time.perf_counter()
                    - snapshot_started,
                )

            except (
                FileNotFoundError,
                ValueError,
            ) as exc:
                data_skips += 1

                if data_skips <= 3:
                    console.print(
                        "[yellow]"
                        f"{decision_time} "
                        f"历史数据不可用: {exc}"
                        "[/yellow]"
                    )

                progress.advance(
                    task
                )

                continue

            # ------------------------------------------------------
            # RecommendationEngine
            #
            # 不用 broad try/except。
            #
            # ImportError / TypeError /
            # AttributeError / Schema error
            # 必须直接暴露。
            # ------------------------------------------------------

            request = (
                RecommendationRequest(
                    symbol=(
                        args.symbol
                    ),
                    strategy_style=(
                        "SWING"
                    ),
                    market_type=(
                        market_type
                    ),
                    as_of=(
                        decision_time
                        .isoformat()
                    ),
                    account_equity=(
                        args.equity
                    ),
                    refresh_data=False,
                )
            )

            market_snapshot = (
                MarketSnapshot(
                    symbol=(
                        request.symbol
                    ),
                    as_of=(
                        decision_time
                        .isoformat()
                    ),
                    data_status=(
                        "READY"
                    ),
                )
            )

            recommendation = timed_recommend(
                recommendation_engine,
                candidate_funnel,
                request,
                snapshots,
                snapshot=(
                    market_snapshot
                ),
            )

            if native_btc_daily is not None and not native_daily_initialized:
                # Do not switch to a 120-bar sliding window unless the real
                # RecommendationEngine -> Screener call consumed the initial
                # full history. Otherwise each later snapshot is misleading.
                native_tape = recommendation_engine.swing_screener.native_1d_tape
                first_closed = native_tape.first_close
                if (first_closed is None or
                        first_closed.date() != NATIVE_BTC_DAILY_HISTORY_START.date()):
                    raise RuntimeError(
                        "NATIVE_1D_PREWARM_NOT_CONSUMED: "
                        "RecommendationEngine 未把完整 1D 预热数据传入 Screener"
                    )
                native_daily_initialized = True

            # ------------------------------------------------------
            # Recommendation diagnostics
            # ------------------------------------------------------

            recommendation_state_counts[
                recommendation.state
            ] += 1

            for reason in (
                recommendation
                .reason_codes
            ):
                recommendation_reason_counts[
                    str(
                        reason
                    )
                ] += 1

            candidate = (
                recommendation
                .candidate
            )

            if isinstance(
                candidate,
                SwingCandidate,
            ):
                selected_stage_counts[
                    candidate.stage
                ] += 1

                _update_candidate_registry(
                    candidate_registry,
                    result=(
                        recommendation
                    ),
                    decision_time=(
                        decision_time
                    ),
                )

            # ------------------------------------------------------
            # Candidate Engine internal diagnostics
            #
            # 这些是 snapshot aggregate，
            # 同一个 Candidate 可能在多个 decision snapshot 中出现。
            #
            # 因此它不能当成 unique-event funnel。
            # unique Candidate 由 candidate_registry 统计。
            # ------------------------------------------------------

            for (
                name,
                value,
            ) in (
                recommendation_engine
                .swing_screener
                .last_diagnostics
                .items()
            ):
                snapshot_diagnostics[str(name)] += _swing_diagnostic_count(
                    str(name), value,
                )

            # ------------------------------------------------------
            # Only ACTIONABLE can reach execution
            # ------------------------------------------------------

            if (
                recommendation.state
                != "ACTIONABLE"
            ):
                progress.advance(
                    task
                )

                continue

            if not isinstance(
                candidate,
                SwingCandidate,
            ):
                raise RuntimeError(
                    "ACTIONABLE Recommendation "
                    "缺少 SwingCandidate"
                )

            plan = (
                recommendation.plan
            )

            if not isinstance(
                plan,
                TradePlan,
            ):
                raise RuntimeError(
                    "ACTIONABLE Recommendation "
                    "缺少 TradePlan"
                )

            if (
                plan.candidate_id
                != candidate
                .candidate_id
            ):
                raise RuntimeError(
                    "Recommendation Candidate "
                    "与 TradePlan candidate_id "
                    "不一致"
                )

            candidate_id = (
                candidate
                .candidate_id
            )

            unique_actionable_candidates.add(
                candidate_id
            )

            # ------------------------------------------------------
            # Shadow execution policy lab
            #
            # Evaluate each unique ACTIONABLE candidate once under the exact
            # same plan/future bars, but with different TP1 partial-exit
            # fractions. This lane is research-only: it does not acquire the
            # single-position lock and cannot affect Recommendation statistics
            # or the official execution path below.
            # ------------------------------------------------------

            if candidate_id not in policy_lab_candidate_ids:
                policy_lab_candidate_ids.add(candidate_id)

                lab_max_execution_bars = (
                    (args.max_wait_bars + args.max_hold_bars)
                    * bars_per_signal
                    + SwingTradeEvaluator.EXECUTION_BUFFER_BARS
                )
                lab_future = _execution_future(
                    df_execution,
                    decision_time=decision_time,
                    max_bars=lab_max_execution_bars,
                )
                lab_future.attrs["bars_per_signal_bar"] = bars_per_signal
                lab_future.attrs["execution_timeframe"] = execution_timeframe

                if not lab_future.empty:
                    for ratio, lab_evaluator in policy_lab_evaluators.items():
                        lab_result = lab_evaluator.evaluate(
                            plan,
                            lab_future,
                        )
                        lab_entry = _finite(plan.plan.entry_target)
                        lab_stop = _finite(plan.plan.stop_loss)
                        lab_targets = list(plan.plan.take_profit_targets)
                        lab_risk = abs(lab_entry - lab_stop)
                        lab_tp1_r = (
                            abs(_finite(lab_targets[0]) - lab_entry) / lab_risk
                            if lab_targets and lab_risk > 0 else None
                        )
                        lab_tp2_r = (
                            abs(_finite(lab_targets[1]) - lab_entry) / lab_risk
                            if len(lab_targets) > 1 and lab_risk > 0 else None
                        )
                        lab_mfe_r = _finite(lab_result.get("mfe_r"))
                        policy_lab_records[
                            f"tp1_{ratio:.2f}"
                        ].append({
                            "candidate_id": candidate_id,
                            "decision_time": decision_time.isoformat(),
                            "tp1_ratio": ratio,
                            "tp2_ratio": args.tp2_ratio,
                            "entry_mode": plan.plan.entry_mode,
                            "tp1_r": lab_tp1_r,
                            "tp2_r": lab_tp2_r,
                            "tp1_reached": (lab_tp1_r is not None and lab_mfe_r + 1e-9 >= lab_tp1_r),
                            "tp2_reached": (lab_tp2_r is not None and lab_mfe_r + 1e-9 >= lab_tp2_r),
                            "evidence_score": (
                                candidate.evidence.total_score
                                if candidate.evidence is not None
                                else None
                            ),
                            "targets": list(plan.plan.take_profit_targets),
                            **lab_result,
                        })

            # ------------------------------------------------------
            # Execution policy is downstream of recommendation.
            #
            # 即使当前已有挂单/持仓，
            # Recommendation 仍然已经被统计。
            #
            # ------------------------------------------------------

            if (
                decision_time
                <= execution_lock_until
            ):
                execution_blocked_active_position += 1

                progress.advance(
                    task
                )

                continue

            # 同一 Candidate 只允许一个执行尝试。
            #
            # Candidate persistence 不应导致每4小时重复下同一订单。
            if (
                candidate_id
                in attempted_candidate_ids
            ):
                duplicate_candidate_execution_skips += 1

                progress.advance(
                    task
                )

                continue

            attempted_candidate_ids.add(
                candidate_id
            )

            # ------------------------------------------------------
            # Future execution data
            # ------------------------------------------------------

            max_execution_bars = (
                (
                    args.max_wait_bars
                    + args.max_hold_bars
                )
                * bars_per_signal
                + SwingTradeEvaluator
                .EXECUTION_BUFFER_BARS
            )

            future = (
                _execution_future(
                    df_execution,
                    decision_time=(
                        decision_time
                    ),
                    max_bars=(
                        max_execution_bars
                    ),
                )
            )

            future.attrs[
                "bars_per_signal_bar"
            ] = (
                bars_per_signal
            )

            future.attrs[
                "execution_timeframe"
            ] = (
                execution_timeframe
            )

            if future.empty:
                execution_status_counts[
                    "NO_FUTURE_DATA"
                ] += 1

                execution_records.append(
                    {
                        "decision_time": (
                            decision_time
                            .isoformat()
                        ),
                        "candidate_id": (
                            candidate_id
                        ),
                        "candidate_stage": (
                            candidate.stage
                        ),
                        "action": (
                            recommendation.action
                        ),
                        "recommendation_state": (
                            recommendation.state
                        ),
                        "status": (
                            "NO_FUTURE_DATA"
                        ),
                        "reason_codes": list(
                            recommendation
                            .reason_codes
                        ),
                        "message": (
                            "decision_time 之后没有执行数据"
                        ),
                    }
                )

                progress.advance(
                    task
                )

                continue

            # ------------------------------------------------------
            # Evaluator
            # ------------------------------------------------------

            execution_attempts += 1

            evaluator_started = time.perf_counter()
            execution_result = (
                evaluator.evaluate(
                    plan,
                    future,
                )
            )
            candidate_funnel.add_timing(
                "evaluator_execution",
                time.perf_counter()
                - evaluator_started,
            )

            status = str(
                execution_result.get(
                    "status",
                    "UNKNOWN",
                )
            ).upper()

            execution_status_counts[
                status
            ] += 1

            # RecommendationEngine 输出的 TradePlan
            # 如果 Evaluator 判定 INVALID_PLAN，
            # 这是代码契约错误，不能吞掉。
            if status == "INVALID_PLAN":
                raise RuntimeError(
                    "RecommendationEngine 生成了 "
                    "Evaluator 无法接受的 TradePlan: "
                    f"{execution_result.get('message')}"
                )

            if status == "INVALID_DATA":
                raise RuntimeError(
                    "Swing Evaluator 收到无效执行数据: "
                    f"candidate_id={candidate_id}, "
                    f"decision_time={decision_time.isoformat()}, "
                    f"timeframe={execution_timeframe}; "
                    f"{execution_result.get('message')}"
                )

            # Independently replay every waiting/holding execution candle.
            # A mismatch in prices, quantities, risk, events, or final net R
            # is a fatal backtest integrity failure, not a strategy loss.
            try:
                execution_audit = replay_execution(
                    plan,
                    future,
                    execution_result,
                    wait_execution_bars=(
                        args.max_wait_bars * bars_per_signal
                    ),
                    strict_quantity=True,
                )
            except (AssertionError, ValueError) as exc:
                raise RuntimeError(
                    f"BTC Swing execution audit failed: {candidate_id}: {exc}"
                ) from exc

            # ------------------------------------------------------
            # Full execution record
            # ------------------------------------------------------

            evidence = (
                candidate.evidence
            )

            risk_metrics = (
                plan.risk_metrics
            )

            sr_entry_zone_snapshot = _candidate_sr_entry_snapshot(candidate)

            record: Dict[
                str,
                Any,
            ] = {
                "decision_time": (
                    decision_time
                    .isoformat()
                ),
                "recommendation_state": (
                    recommendation.state
                ),
                "recommendation_action": (
                    recommendation.action
                ),
                "recommendation_reason_codes": list(
                    recommendation
                    .reason_codes
                ),
                "candidate_id": (
                    candidate_id
                ),
                "candidate_stage": (
                    candidate.stage
                ),
                "candidate_created_at": (
                    candidate.created_at
                ),
                "candidate_updated_at": (
                    candidate.updated_at
                ),
                "anchor_level": (
                    candidate.anchor_level
                ),
                "structural_invalidation": (
                    candidate
                    .invalidation_level
                ),
                "candidate_event_types": [
                    event.event_type
                    for event
                    in candidate.events
                ],
                "candidate_event_ids": [
                    event.event_id
                    for event
                    in candidate.events
                ],
                "sr_entry_zone_snapshot": (
                    sr_entry_zone_snapshot
                ),
                "evidence_score": (
                    evidence.total_score
                    if evidence
                    is not None
                    else None
                ),
                "evidence_confidence": (
                    evidence.confidence
                    if evidence
                    is not None
                    else None
                ),
                "evidence_components": (
                    dict(
                        evidence.components
                    )
                    if evidence
                    is not None
                    else {}
                ),
                "plan_version": (
                    plan.strategy_version
                ),
                "entry_mode": (
                    plan.plan.entry_mode
                ),
                "order_type": (
                    plan.plan.order_type
                ),
                "entry_zone": list(
                    plan.plan.entry_zone
                ),
                "entry_target": (
                    plan.plan.entry_target
                ),
                "stop_loss": (
                    plan.plan.stop_loss
                ),
                "take_profit_targets": list(
                    plan.plan
                    .take_profit_targets
                ),
                "gross_rr": (
                    plan.metrics.gross_rr
                ),
                "net_rr": (
                    plan.metrics.net_rr
                ),
                "target_space_score": (
                    plan.metrics
                    .target_space_score
                ),
                "estimated_cost_usd": (
                    plan.metrics
                    .estimated_cost_usd
                ),
                "risk_budget_usd": (
                    risk_metrics
                    .risk_budget_usd
                    if risk_metrics
                    is not None
                    else None
                ),
                "position_quantity": (
                    risk_metrics
                    .position_quantity
                    if risk_metrics
                    is not None
                    else None
                ),
                "notional_usd": (
                    risk_metrics
                    .notional_usd
                    if risk_metrics
                    is not None
                    else None
                ),
                "selected_leverage": (
                    risk_metrics
                    .selected_leverage
                    if risk_metrics
                    is not None
                    else None
                ),
                "execution_timeframe": (
                    execution_timeframe
                ),
                **execution_result,
                "execution_audit": execution_audit,
            }

            record.update(
                _order_diagnostics(
                    plan,
                    future,
                    wait_execution_bars=(
                        args.max_wait_bars
                        * bars_per_signal
                    ),
                )
            )

            execution_records.append(
                record
            )

            # ------------------------------------------------------
            # Single-position execution lock
            #
            # 这只是执行层约束。
            # 不影响随后 RecommendationEngine 的市场扫描。
            # ------------------------------------------------------

            exit_time_raw = (
                execution_result.get(
                    "exit_time"
                )
            )

            fill_time_raw = (
                execution_result.get(
                    "fill_time"
                )
            )

            if exit_time_raw:
                execution_lock_until = max(
                    execution_lock_until,
                    _time(
                        exit_time_raw
                    ),
                )

            elif (
                status
                == "EXPIRED_UNFILLED"
                and str(getattr(plan.plan, "entry_mode", "") or "").upper()
                != "SR_CONFIRMED_RETEST_LIMIT"
            ):
                # Legacy resting LIMIT orders reserve the single-order lane
                # while pending.  v23.21 confirmed-retest setups are only
                # conditional observations until confirmation, so an unfilled
                # setup must not reserve the lane for the whole pre-touch wait.
                execution_lock_until = max(
                    execution_lock_until,
                    (
                        decision_time
                        + pd.Timedelta(
                            hours=(
                                4
                                * args
                                .max_wait_bars
                            )
                        )
                    ),
                )

            elif (
                status
                == "DATA_TRUNCATED"
            ):
                # 如果已经成交但数据尾部不足，
                # 在最后可用执行 Bar 前不能开启第二笔交易。
                if fill_time_raw:
                    execution_lock_until = max(
                        execution_lock_until,
                        _time(
                            future.iloc[
                                -1
                            ][
                                "datetime"
                            ]
                        ),
                    )

            progress.advance(
                task
            )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    summary = _summary(
        execution_records=(
            execution_records
        ),
        scanned_decisions=len(
            decision_times
        ),
        data_skips=(
            data_skips
        ),
        recommendation_state_counts=(
            recommendation_state_counts
        ),
        recommendation_reason_counts=(
            recommendation_reason_counts
        ),
        selected_stage_counts=(
            selected_stage_counts
        ),
        candidate_registry=(
            candidate_registry
        ),
        unique_actionable_candidates=(
            unique_actionable_candidates
        ),
        execution_attempts=(
            execution_attempts
        ),
        execution_blocked_active_position=(
            execution_blocked_active_position
        ),
        duplicate_candidate_execution_skips=(
            duplicate_candidate_execution_skips
        ),
        execution_status_counts=(
            execution_status_counts
        ),
        snapshot_diagnostics=(
            snapshot_diagnostics
        ),
        execution_timeframe=(
            execution_timeframe
        ),
    )

    observability = (
        candidate_funnel.to_dict()
    )

    execution_policy_lab = {
        policy: _execution_policy_summary(records)
        for policy, records in policy_lab_records.items()
    }
    execution_by_entry_policy = _group_execution_performance(
        execution_records,
        "entry_policy",
    )
    execution_by_year = _group_execution_performance_key(
        execution_records,
        lambda item: _execution_year(item),
    )
    # Executions retain an ordered event ledger and distinguish gross,
    # estimated fees, net R, and the actual final exit.  Never infer the
    # trade outcome from a structural target's *planned* RR.
    completed_exit_records = [
        item for item in execution_records if _is_completed_trade(item)
    ]
    summary["settled_exit_reason_counts"] = dict(Counter(
        str(item.get("exit_reason") or "UNCLASSIFIED")
        for item in completed_exit_records
    ))
    summary["settled_net_outcome_counts"] = dict(Counter(
        str(item.get("net_outcome") or "UNKNOWN")
        for item in completed_exit_records
    ))
    summary["structural_tp1_touched_count"] = sum(
        bool(item.get("structural_tp1_hit")) for item in completed_exit_records
    )
    summary["structural_tp2_touched_count"] = sum(
        bool(item.get("structural_tp2_hit")) for item in completed_exit_records
    )
    summary["completed_gross_r"] = round(sum(
        _finite(item.get("gross_r_multiple")) for item in completed_exit_records
    ), 8)
    summary["completed_estimated_cost_r"] = round(sum(
        _finite(item.get("cost_r_multiple")) for item in completed_exit_records
    ), 8)
    summary["completed_net_r"] = round(sum(
        _finite(item.get("net_r_multiple")) for item in completed_exit_records
    ), 8)
    summary["execution_audit_version"] = "swing-execution-audit-v23.33"
    summary["audited_execution_attempts"] = sum(
        bool(item.get("execution_audit", {}).get("passed"))
        for item in execution_records
    )
    summary["audited_execution_bars"] = sum(
        int(item.get("execution_audit", {}).get("bars_audited", 0))
        for item in execution_records
    )
    summary["inferred_quantity_completed"] = sum(
        item.get("position_quantity_source") != "RISK_METRICS_POSITION_QUANTITY"
        for item in completed_exit_records
    )
    summary["realized_r_semantics"] = "NET_EXECUTED_WEIGHTED_R_AFTER_ESTIMATED_COSTS"
    summary["plan_risk_reward_ratio_semantics"] = "STRUCTURAL_TARGET_SPACE_ONLY_NOT_REALIZED_RETURN"

    losing_exit_statuses = _losing_exit_status_summary(execution_records)
    selection_admission_audit = _selection_admission_audit(execution_records)
    confirmed_retest_execution_audit = _confirmed_retest_execution_audit(execution_records)

    sr_failure_autopsies = []
    for execution_record in execution_records:
        autopsy = build_sr_failure_autopsy(
            execution_record,
            df_4h,
            df_execution,
        )
        if autopsy is not None:
            sr_failure_autopsies.append(autopsy)
    sr_failure_summary = summarize_sr_failure_autopsies(sr_failure_autopsies)

    active_confirmed_retest = any(
        str(item.get("entry_mode") or "").upper() == "SR_CONFIRMED_RETEST_LIMIT"
        for item in execution_records
    )
    active_passive_limit = any(
        str(item.get("entry_mode") or "").upper() == "SR_PASSIVE_LIMIT"
        for item in execution_records
    )
    if active_confirmed_retest or active_passive_limit:
        entry_timing_contrast = {
            "version": "legacy-entry-timing-contrast-disabled-v23.32",
            "summary": {
                "disabled_reason": (
                    "OFFICIAL_ENTRY_MODEL_ACTIVE; legacy shadow timing "
                    "association is not the official execution baseline"
                )
            },
            "records": [],
        }
        entry_timing_resimulation = {
            "version": "legacy-entry-timing-resimulation-disabled-v23.32",
            "summary": {
                "disabled_reason": (
                    "OFFICIAL_ENTRY_MODEL_ACTIVE; "
                    "v23.18-v23.20 counterfactuals are historical research controls"
                )
            },
            "policies": {},
            "records": {},
        }
    else:
        entry_timing_contrast = build_entry_timing_contrast(
            execution_records,
            df_execution,
        )

        entry_timing_resimulation = build_entry_timing_resimulation(
            execution_records,
            df_execution,
            evaluator=evaluator,
            bars_per_signal=bars_per_signal,
            execution_timeframe=execution_timeframe,
            max_future_bars=(
                (args.max_wait_bars + args.max_hold_bars)
                * bars_per_signal
                + SwingTradeEvaluator.EXECUTION_BUFFER_BARS
            ),
            minimum_net_rr=float(
                getattr(settings, "SWING_MIN_RISK_REWARD_RATIO", 2.0)
            ),
        )

    summary[
        "unique_candidate_planner_funnel"
    ] = observability.get(
        "funnel",
        {},
    )
    summary[
        "unique_candidate_primary_blockers"
    ] = observability.get(
        "primary_blocker_counts",
        {},
    )
    summary[
        "evidence_qualified_sequential_funnel"
    ] = observability.get(
        "sequential_funnel",
        {},
    )

    _print_summary(
        summary
    )
    _print_observability(
        observability
    )
    _print_group_execution_performance(
        "Official Execution Performance by Entry Policy",
        execution_by_entry_policy,
    )
    _print_group_execution_performance(
        "Official Execution Performance by Year",
        execution_by_year,
    )
    _print_selection_admission_audit(selection_admission_audit)
    _print_confirmed_retest_execution_audit(confirmed_retest_execution_audit)
    _print_losing_exit_status_summary(losing_exit_statuses)
    _print_sr_failure_autopsy(
        sr_failure_summary,
        sr_failure_autopsies,
    )
    if active_confirmed_retest or active_passive_limit:
        console.print(
            "[dim]v23.32: legacy timing labs disabled; official execution "
            "uses the entry_mode stored in each plan.[/dim]"
        )
    else:
        _print_entry_timing_contrast(entry_timing_contrast)
        _print_entry_timing_resimulation(entry_timing_resimulation)
    _print_execution_policy_lab(
        execution_policy_lab
    )

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    summary["execution_clock_metadata_repairs"] = clock_report["repaired"]
    report = {
        "execution_clock_audit": clock_report,
        "architecture": {
            "recommendation_authority": (
                "RecommendationEngine"
            ),
            "recommendation_engine_version": (
                RECOMMENDATION_ENGINE_VERSION
            ),
            "direct_screener_call": False,
            "direct_scorer_call": False,
            "direct_planner_call": False,
            "legacy_plan_cache": False,
            "llm_plan_generation": False,
            "evaluator_role": (
                "EXECUTION_SIMULATION_ONLY"
            ),
        },
        "parameters": {
            "sr_construction_mode": args.sr_mode.upper(),
            "symbol": (
                args.symbol
            ),
            "market_type": (
                market_type
            ),
            "start": (
                start.isoformat()
            ),
            "end": (
                end.isoformat()
            ),
            "step_hours": (
                args.step_hours
            ),
            "snapshot_bars": (
                args.snapshot_bars
            ),
            "account_equity": (
                args.equity
            ),
            "max_wait_signal_bars": (
                args.max_wait_bars
            ),
            "max_hold_signal_bars": (
                args.max_hold_bars
            ),
            "signal_timeframe": (
                "4h"
            ),
            "execution_timeframe": (
                execution_timeframe
            ),
            "bars_per_signal_bar": (
                bars_per_signal
            ),
            "decision_time_semantics": (
                "4H_CANDLE_CLOSE_TIME"
            ),
            "snapshot_boundary": (
                "candle.close_time <= decision_time"
            ),
            "execution_boundary": (
                "execution_candle.close_time > decision_time"
            ),
            "execution_datetime_semantics": (
                "EXECUTION_CANDLE_CLOSE_TIME"
            ),
            "decision_bar_is_execution_bar": False,
            "tp1_ratio": (
                args.tp1_ratio
            ),
            "tp2_ratio": (
                args.tp2_ratio
            ),
            "entry_protection_buffer_r": (
                args.entry_protection_buffer_r
            ),
            "target_trail_buffer_r": (
                args.target_trail_buffer_r
            ),
            "policy_lab_tp1_ratios": (
                policy_lab_tp1_ratios
            ),
            "same_bar_policy": (
                "CONSERVATIVE_STOP_FIRST"
            ),
        },
        "summary": (
            summary
        ),
        "candidate_registry": list(
            candidate_registry
            .values()
        ),
        "observability": (
            observability
        ),
        "execution_by_entry_policy": execution_by_entry_policy,
        "execution_by_year": execution_by_year,
        "selection_admission_audit": selection_admission_audit,
        "confirmed_retest_execution_audit": confirmed_retest_execution_audit,
        "losing_exit_statuses": losing_exit_statuses,
        "sr_failure_autopsy": {
            "version": AUTOPSY_VERSION,
            "summary": sr_failure_summary,
            "records": sr_failure_autopsies,
        },
        "entry_timing_contrast": entry_timing_contrast,
        "entry_timing_resimulation": entry_timing_resimulation,
        "execution_policy_lab": (
            execution_policy_lab
        ),
        "execution_policy_lab_records": (
            policy_lab_records
        ),
        "execution_records": (
            execution_records
        ),
    }

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    AUTOPSY_REPORT_FILE.write_text(
        json.dumps(
            {
                "version": AUTOPSY_VERSION,
                "summary": sr_failure_summary,
                "records": sr_failure_autopsies,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    ENTRY_TIMING_REPORT_FILE.write_text(
        json.dumps(
            entry_timing_contrast,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    ENTRY_TIMING_RESIM_REPORT_FILE.write_text(
        json.dumps(
            entry_timing_resimulation,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    temporary = (
        REPORT_FILE
        .with_suffix(
            REPORT_FILE.suffix
            + ".tmp"
        )
    )

    temporary.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    temporary.replace(
        REPORT_FILE
    )

    console.print(
        "[green]"
        f"Swing 回测报告已保存: {REPORT_FILE}"
        "[/green]"
    )
    console.print(
        "[green]"
        f"S/R stop-out autopsy 已保存: {AUTOPSY_REPORT_FILE}"
        "[/green]"
    )
    console.print(
        "[green]"
        f"Entry timing contrast 已保存: {ENTRY_TIMING_REPORT_FILE}"
        "[/green]"
    )


if __name__ == "__main__":
    run_backtest()