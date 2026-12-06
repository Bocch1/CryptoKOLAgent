# scripts/diagnose_swing.py

"""Swing unified-architecture diagnostic observer.

唯一合法诊断链路：

Historical Market Data
    ↓
RecommendationEngine
    ↓
RecommendationResult
    ↓
Diagnostic Observation

本脚本只观察 RecommendationEngine 已经产生的结果。

严格禁止：

- 直接 import SwingScreener；
- 直接 import SwingEvidenceScorer；
- 直接 import SwingTradePlanner；
- 直接 import SwingTradeEvaluator；
- 调用 build_swing_plan()；
- 重建旧 deterministic_trade_setup；
- 从旧 plan cache 读取交易计划；
- 自己计算 RR；
- 自己决定 WATCH / ACTIONABLE / NO_TRADE；
- 自己重新执行历史交易；
- 根据诊断结果修改 Recommendation。

本脚本回答的问题：

1. RecommendationEngine 实际产生了多少：
       NO_TRADE
       WATCH
       ACTIONABLE

2. WATCH 主要卡在哪里：
       WAITING_RETEST
       WAITING_RECLAIM
       INSUFFICIENT_EVIDENCE
       NO_VALID_TARGET
       INSUFFICIENT_TARGET_SPACE
       RISK_BLOCKED
       ...

3. Candidate 生命周期是否真实存在：
       DETECTED
       DEVELOPING
       CONFIRMED

4. 哪些 Playbook 实际产生 Candidate：
       TREND_CONTINUATION
       BREAKOUT_ACCEPTANCE
       MSS_REVERSAL
       LIQUIDITY_RECLAIM

5. Evidence Score 分布如何。

6. CONFIRMED Candidate 是否能构造 Plan。

7. ACTIONABLE 是否满足统一架构不变量。

8. 同一个 Candidate 是否跨多个 4H decision snapshot 持续存在。

9. Diagnose 与 Backtest 的 Recommendation 统计是否一致。

重要：

本脚本不会重新模拟交易结果。

Execution / PnL / MFE / MAE 必须来自：

    scripts/backtest_swing.py

如果存在 swing_backtest_report.json，
本脚本只读取该报告进行一致性比较，
不会重新调用 Evaluator。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import pandas as pd
from rich.console import Console
from rich.table import Table


ROOT_DIR = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT_DIR),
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
from engine.recommendation_engine import (
    RECOMMENDATION_ENGINE_VERSION,
    RecommendationEngine,
)
from scripts.swing_backtest_observability import (
    CandidateFunnelRegistry,
    attach_observability,
    timed_recommend,
)


console = Console()


REPORT_FILE = (
    ROOT_DIR
    / "cache"
    / "swing_diagnosis_report.json"
)

BACKTEST_REPORT_FILE = (
    ROOT_DIR
    / "cache"
    / "swing_backtest_report.json"
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _finite(
    value: Any,
    default: float = 0.0,
) -> float:
    try:
        number = float(value)
    except (
        TypeError,
        ValueError,
        OverflowError,
    ):
        return float(default)

    if not math.isfinite(number):
        return float(default)

    return number


def _time(
    value: Any,
) -> pd.Timestamp:
    parsed = pd.to_datetime(
        value,
        errors="coerce",
        utc=True,
    )

    if pd.isna(parsed):
        raise ValueError(
            f"无效时间: {value!r}"
        )

    return (
        pd.Timestamp(parsed)
        .tz_convert(None)
    )


def _dedupe(
    values: Iterable[str],
) -> list[str]:
    result: list[str] = []

    for value in values:
        text = str(value).strip()

        if (
            text
            and text not in result
        ):
            result.append(text)

    return result


def _mean(
    values: Iterable[float],
) -> Optional[float]:
    clean = [
        _finite(
            value,
            float("nan"),
        )
        for value in values
    ]

    clean = [
        value
        for value in clean
        if math.isfinite(value)
    ]

    if not clean:
        return None

    return sum(clean) / len(clean)


def _percentile(
    values: list[float],
    percentile: float,
) -> Optional[float]:
    clean = sorted(
        value
        for value in values
        if math.isfinite(value)
    )

    if not clean:
        return None

    percentile = min(
        max(
            float(percentile),
            0.0,
        ),
        1.0,
    )

    if len(clean) == 1:
        return clean[0]

    position = (
        percentile
        * (
            len(clean)
            - 1
        )
    )

    lower = int(
        math.floor(position)
    )

    upper = int(
        math.ceil(position)
    )

    if lower == upper:
        return clean[lower]

    weight = (
        position
        - lower
    )

    return (
        clean[lower]
        * (
            1.0
            - weight
        )
        + clean[upper]
        * weight
    )


# ---------------------------------------------------------------------------
# Historical frame normalization
# ---------------------------------------------------------------------------


def _frame(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    if (
        frame is None
        or frame.empty
    ):
        raise ValueError(
            "行情数据为空"
        )

    result = frame.copy()

    required = {
        "datetime",
        "close_time",
        "open",
        "high",
        "low",
        "close",
    }

    missing = sorted(
        required
        - set(result.columns)
    )

    if missing:
        raise ValueError(
            "Swing diagnosis 要求以下字段: "
            + ", ".join(missing)
        )

    result[
        "datetime"
    ] = pd.to_datetime(
        result["datetime"],
        errors="coerce",
        utc=True,
    ).dt.tz_convert(None)

    result[
        "close_time"
    ] = pd.to_datetime(
        result["close_time"],
        errors="coerce",
        utc=True,
    ).dt.tz_convert(None)

    for column in (
        "open",
        "high",
        "low",
        "close",
    ):
        result[column] = pd.to_numeric(
            result[column],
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
            subset=["datetime"],
            keep="last",
        )
        .reset_index(drop=True)
    )

    if result.empty:
        raise ValueError(
            "行情清洗后为空"
        )

    invalid = (
        (
            result["open"]
            <= 0
        )
        | (
            result["high"]
            <= 0
        )
        | (
            result["low"]
            <= 0
        )
        | (
            result["close"]
            <= 0
        )
        | (
            result["high"]
            < result["low"]
        )
        | (
            result["high"]
            < result[
                [
                    "open",
                    "close",
                ]
            ].max(axis=1)
        )
        | (
            result["low"]
            > result[
                [
                    "open",
                    "close",
                ]
            ].min(axis=1)
        )
        | (
            result["close_time"]
            <= result["datetime"]
        )
    )

    if bool(invalid.any()):
        raise ValueError(
            "行情包含无效 OHLC "
            "或 close_time <= datetime"
        )

    return result


# ---------------------------------------------------------------------------
# Recommendation inspection
# ---------------------------------------------------------------------------


def _candidate_payload(
    candidate: SwingCandidate,
) -> Dict[str, Any]:
    evidence = candidate.evidence

    market_state: Dict[
        str,
        Any,
    ] = {}

    for (
        timeframe,
        state,
    ) in candidate.market_state.items():
        market_state[
            timeframe
        ] = state.model_dump()

    return {
        "candidate_id": (
            candidate.candidate_id
        ),
        "symbol": (
            candidate.symbol
        ),
        "direction": (
            candidate.direction
        ),
        "playbook": (
            candidate.playbook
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
            candidate.invalidation_level
        ),
        "reason_codes": list(
            candidate.reason_codes
        ),
        "strategy_version": (
            candidate.strategy_version
        ),
        "data_as_of": (
            candidate.data_as_of
        ),
        "event_count": len(
            candidate.events
        ),
        "events": [
            {
                "event_id": (
                    event.event_id
                ),
                "event_type": (
                    event.event_type
                ),
                "direction": (
                    event.direction
                ),
                "occurred_at": (
                    event.occurred_at
                ),
                "level": (
                    event.level
                ),
                "anchor_time": (
                    event.anchor_time
                ),
                "anchor_level": (
                    event.anchor_level
                ),
                "invalidation_level": (
                    event.invalidation_level
                ),
                "metrics": dict(
                    event.metrics
                ),
            }
            for event
            in candidate.events
        ],
        "market_state": (
            market_state
        ),
        "evidence": (
            {
                "total_score": (
                    evidence.total_score
                ),
                "confidence": (
                    evidence.confidence
                ),
                "components": dict(
                    evidence.components
                ),
                "evidence": list(
                    evidence.evidence
                ),
                "warnings": list(
                    evidence.warnings
                ),
                "scored_at": (
                    evidence.scored_at
                ),
                "scorer_version": (
                    evidence.scorer_version
                ),
            }
            if evidence
            is not None
            else None
        ),
    }


def _plan_payload(
    plan: TradePlan,
) -> Dict[str, Any]:
    return {
        "candidate_id": (
            plan.candidate_id
        ),
        "timestamp": (
            plan.timestamp
        ),
        "strategy_version": (
            plan.strategy_version
        ),
        "data_as_of": (
            plan.data_as_of
        ),
        "action": (
            plan.plan.action
        ),
        "order_type": (
            plan.plan.order_type
        ),
        "entry_mode": (
            plan.plan.entry_mode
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
            plan.plan.take_profit_targets
        ),
        "risk_reward_ratio": (
            plan.plan.risk_reward_ratio
        ),
        "invalidation_condition": (
            plan.plan.invalidation_condition
        ),
        "market_type": (
            plan.plan.market_type
        ),
        "margin_mode": (
            plan.plan.margin_mode
        ),
        "leverage": (
            plan.plan.leverage
        ),
        "execution_source": (
            plan.plan.execution_source
        ),
        "metrics": (
            plan.metrics.model_dump()
        ),
        "risk_metrics": (
            plan.risk_metrics.model_dump()
            if plan.risk_metrics
            is not None
            else None
        ),
    }


def _recommendation_row(
    decision_time: pd.Timestamp,
    result: RecommendationResult,
) -> Dict[str, Any]:
    candidate = (
        result.candidate
        if isinstance(
            result.candidate,
            SwingCandidate,
        )
        else None
    )

    evidence = (
        candidate.evidence
        if candidate
        is not None
        else None
    )

    plan = (
        result.plan
        if isinstance(
            result.plan,
            TradePlan,
        )
        else None
    )

    return {
        "decision_time": (
            decision_time.isoformat()
        ),
        "state": (
            result.state
        ),
        "action": (
            result.action
        ),
        "reason_codes": list(
            result.reason_codes
        ),
        "message": (
            result.message
        ),
        "candidate_id": (
            candidate.candidate_id
            if candidate
            is not None
            else None
        ),
        "candidate_stage": (
            candidate.stage
            if candidate
            is not None
            else None
        ),
        "playbook": (
            candidate.playbook
            if candidate
            is not None
            else None
        ),
        "direction": (
            candidate.direction
            if candidate
            is not None
            else None
        ),
        "candidate_created_at": (
            candidate.created_at
            if candidate
            is not None
            else None
        ),
        "candidate_updated_at": (
            candidate.updated_at
            if candidate
            is not None
            else None
        ),
        "event_types": (
            [
                event.event_type
                for event
                in candidate.events
            ]
            if candidate
            is not None
            else []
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
        "has_plan": (
            plan is not None
        ),
        "entry_mode": (
            plan.plan.entry_mode
            if plan
            is not None
            else None
        ),
        "gross_rr": (
            plan.metrics.gross_rr
            if plan
            is not None
            else None
        ),
        "net_rr": (
            plan.metrics.net_rr
            if plan
            is not None
            else None
        ),
        "target_space_score": (
            plan.metrics.target_space_score
            if plan
            is not None
            else None
        ),
    }


# ---------------------------------------------------------------------------
# Architectural invariant checks
# ---------------------------------------------------------------------------


def _validate_recommendation(
    result: RecommendationResult,
    *,
    minimum_evidence_score: float,
) -> list[str]:
    """只验证架构不变量，不重新产生业务决策。"""

    violations: list[str] = []

    candidate = (
        result.candidate
        if isinstance(
            result.candidate,
            SwingCandidate,
        )
        else None
    )

    plan = (
        result.plan
        if isinstance(
            result.plan,
            TradePlan,
        )
        else None
    )

    if result.state == "NO_TRADE":
        if result.action != "WAIT":
            violations.append(
                "NO_TRADE_ACTION_NOT_WAIT"
            )

        if plan is not None:
            violations.append(
                "NO_TRADE_HAS_PLAN"
            )

    elif result.state == "WATCH":
        if candidate is None:
            violations.append(
                "WATCH_MISSING_CANDIDATE"
            )

        else:
            if (
                result.action
                != candidate.direction
            ):
                violations.append(
                    "WATCH_ACTION_DIRECTION_MISMATCH"
                )

            if candidate.stage in {
                "INVALIDATED",
                "EXPIRED",
            }:
                violations.append(
                    "WATCH_HAS_TERMINAL_CANDIDATE"
                )

        if (
            plan is not None
            and candidate is not None
            and plan.candidate_id
            != candidate.candidate_id
        ):
            violations.append(
                "WATCH_PLAN_CANDIDATE_MISMATCH"
            )

    elif result.state == "ACTIONABLE":
        if candidate is None:
            violations.append(
                "ACTIONABLE_MISSING_CANDIDATE"
            )

        if plan is None:
            violations.append(
                "ACTIONABLE_MISSING_PLAN"
            )

        if candidate is not None:
            if (
                candidate.stage
                != "CONFIRMED"
            ):
                violations.append(
                    "ACTIONABLE_CANDIDATE_NOT_SETUP_READY"
                )

            if (
                result.action
                != candidate.direction
            ):
                violations.append(
                    "ACTIONABLE_DIRECTION_MISMATCH"
                )

            if (
                candidate.evidence
                is None
            ):
                violations.append(
                    "ACTIONABLE_MISSING_EVIDENCE"
                )

            elif (
                candidate
                .evidence
                .total_score
                < minimum_evidence_score
            ):
                violations.append(
                    "ACTIONABLE_EVIDENCE_BELOW_ENGINE_THRESHOLD"
                )

        if (
            candidate is not None
            and plan is not None
        ):
            if (
                plan.candidate_id
                != candidate.candidate_id
            ):
                violations.append(
                    "ACTIONABLE_PLAN_CANDIDATE_MISMATCH"
                )

            if (
                plan.plan.action
                != candidate.direction
            ):
                violations.append(
                    "ACTIONABLE_PLAN_DIRECTION_MISMATCH"
                )

        blocking_reasons = {
            "INSUFFICIENT_TARGET_SPACE",
            "RISK_BLOCKED",
            "ZERO_POSITION_SIZE",
            "MARKET_ALREADY_BEYOND_INVALIDATION",
            "WAITING_RETEST",
            "WAITING_RECLAIM",
            "INSUFFICIENT_EVIDENCE",
            "MISSING_EVIDENCE",
            "NO_VALID_TARGET",
        }

        if any(
            reason
            in blocking_reasons
            or reason.startswith(
                "RISK_BLOCKED:"
            )
            for reason
            in result.reason_codes
        ):
            violations.append(
                "ACTIONABLE_HAS_BLOCKING_REASON"
            )

    else:
        violations.append(
            "UNKNOWN_RECOMMENDATION_STATE"
        )

    return _dedupe(
        violations
    )


# ---------------------------------------------------------------------------
# Candidate persistence registry
# ---------------------------------------------------------------------------


def _update_candidate_registry(
    registry: Dict[
        str,
        Dict[str, Any],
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

    stage = (
        candidate.stage
    )

    current = (
        registry.get(
            candidate_id
        )
    )

    if current is None:
        registry[
            candidate_id
        ] = {
            "candidate_id": (
                candidate_id
            ),
            "symbol": (
                candidate.symbol
            ),
            "direction": (
                candidate.direction
            ),
            "playbook": (
                candidate.playbook
            ),
            "first_seen": (
                timestamp
            ),
            "last_seen": (
                timestamp
            ),
            "snapshot_count": 1,
            "stages_seen": [
                stage
            ],
            "recommendation_states_seen": [
                result.state
            ],
            "reason_codes_seen": list(
                result.reason_codes
            ),
            "latest": (
                _candidate_payload(
                    candidate
                )
            ),
        }

        return

    current[
        "last_seen"
    ] = timestamp

    current[
        "snapshot_count"
    ] = (
        int(
            current.get(
                "snapshot_count",
                0,
            )
        )
        + 1
    )

    stages = list(
        current.get(
            "stages_seen",
            [],
        )
    )

    if stage not in stages:
        stages.append(
            stage
        )

    current[
        "stages_seen"
    ] = stages

    recommendation_states = list(
        current.get(
            "recommendation_states_seen",
            [],
        )
    )

    if (
        result.state
        not in recommendation_states
    ):
        recommendation_states.append(
            result.state
        )

    current[
        "recommendation_states_seen"
    ] = (
        recommendation_states
    )

    reasons = list(
        current.get(
            "reason_codes_seen",
            [],
        )
    )

    reasons.extend(
        result.reason_codes
    )

    current[
        "reason_codes_seen"
    ] = _dedupe(
        reasons
    )

    current[
        "latest"
    ] = _candidate_payload(
        candidate
    )


# ---------------------------------------------------------------------------
# Backtest report comparison
# ---------------------------------------------------------------------------


def _read_backtest_report() -> Optional[
    Dict[str, Any]
]:
    if not BACKTEST_REPORT_FILE.exists():
        return None

    try:
        payload = json.loads(
            BACKTEST_REPORT_FILE.read_text(
                encoding="utf-8"
            )
        )
    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ):
        return None

    if not isinstance(
        payload,
        dict,
    ):
        return None

    return payload


def _compare_with_backtest(
    *,
    diagnosis_state_counts: Mapping[
        str,
        int,
    ],
    scanned_decisions: int,
    symbol: str,
    market_type: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    step_hours: int,
) -> Dict[str, Any]:
    payload = (
        _read_backtest_report()
    )

    if payload is None:
        return {
            "available": False,
            "match": None,
            "differences": [
                "BACKTEST_REPORT_NOT_AVAILABLE"
            ],
        }

    parameters = (
        payload.get(
            "parameters"
        )
        or {}
    )

    summary = (
        payload.get(
            "summary"
        )
        or {}
    )

    differences: list[str] = []

    if str(
        parameters.get(
            "symbol",
            ""
        )
    ).upper() != str(
        symbol
    ).upper():
        differences.append(
            "SYMBOL_DIFFERS"
        )

    if str(
        parameters.get(
            "market_type",
            ""
        )
    ).upper() != str(
        market_type
    ).upper():
        differences.append(
            "MARKET_TYPE_DIFFERS"
        )

    if int(
        parameters.get(
            "step_hours",
            -1,
        )
        or -1
    ) != int(
        step_hours
    ):
        differences.append(
            "STEP_HOURS_DIFFERS"
        )

    try:
        backtest_start = _time(
            parameters.get(
                "start"
            )
        )

        if backtest_start != start:
            differences.append(
                "START_DIFFERS"
            )

    except Exception:
        differences.append(
            "BACKTEST_START_INVALID"
        )

    try:
        backtest_end = _time(
            parameters.get(
                "end"
            )
        )

        if backtest_end != end:
            differences.append(
                "END_DIFFERS"
            )

    except Exception:
        differences.append(
            "BACKTEST_END_INVALID"
        )

    backtest_scanned = int(
        summary.get(
            "scanned_decisions",
            -1,
        )
        or -1
    )

    if (
        backtest_scanned
        != scanned_decisions
    ):
        differences.append(
            "SCANNED_DECISIONS_DIFFERS"
        )

    backtest_states = (
        summary.get(
            "recommendation_state_counts"
        )
        or {}
    )

    for state in (
        "NO_TRADE",
        "WATCH",
        "ACTIONABLE",
    ):
        diagnosis_count = int(
            diagnosis_state_counts.get(
                state,
                0,
            )
        )

        backtest_count = int(
            backtest_states.get(
                state,
                0,
            )
        )

        if (
            diagnosis_count
            != backtest_count
        ):
            differences.append(
                (
                    f"{state}_COUNT_DIFFERS:"
                    f"diagnosis={diagnosis_count}:"
                    f"backtest={backtest_count}"
                )
            )

    return {
        "available": True,
        "match": (
            len(
                differences
            )
            == 0
        ),
        "differences": (
            differences
        ),
        "backtest_recommendation_state_counts": (
            backtest_states
        ),
        "backtest_scanned_decisions": (
            backtest_scanned
        ),
    }


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _build_summary(
    *,
    rows: list[
        Dict[str, Any]
    ],
    candidate_registry: Mapping[
        str,
        Mapping[str, Any],
    ],
    state_counts: Counter,
    reason_counts: Counter,
    stage_counts: Counter,
    playbook_counts: Counter,
    invariant_counts: Counter,
    data_skips: int,
) -> Dict[str, Any]:
    evidence_scores = [
        _finite(
            row.get(
                "evidence_score"
            ),
            float("nan"),
        )
        for row in rows
        if row.get(
            "evidence_score"
        )
        is not None
    ]

    evidence_scores = [
        value
        for value in evidence_scores
        if math.isfinite(
            value
        )
    ]

    evidence_confidences = [
        _finite(
            row.get(
                "evidence_confidence"
            ),
            float("nan"),
        )
        for row in rows
        if row.get(
            "evidence_confidence"
        )
        is not None
    ]

    evidence_confidences = [
        value
        for value
        in evidence_confidences
        if math.isfinite(value)
    ]

    gross_rr_values = [
        _finite(
            row.get(
                "gross_rr"
            ),
            float("nan"),
        )
        for row in rows
        if row.get(
            "gross_rr"
        )
        is not None
    ]

    gross_rr_values = [
        value
        for value
        in gross_rr_values
        if math.isfinite(value)
    ]

    net_rr_values = [
        _finite(
            row.get(
                "net_rr"
            ),
            float("nan"),
        )
        for row in rows
        if row.get(
            "net_rr"
        )
        is not None
    ]

    net_rr_values = [
        value
        for value
        in net_rr_values
        if math.isfinite(value)
    ]

    persistent_candidates = [
        item
        for item
        in candidate_registry.values()
        if int(
            item.get(
                "snapshot_count",
                0,
            )
        )
        > 1
    ]

    transitioned_candidates = [
        item
        for item
        in candidate_registry.values()
        if len(
            item.get(
                "stages_seen",
                []
            )
        )
        > 1
    ]

    confirmed_unique = [
        item
        for item
        in candidate_registry.values()
        if (
            "CONFIRMED"
            in item.get(
                "stages_seen",
                []
            )
        )
    ]

    actionable_unique = [
        item
        for item
        in candidate_registry.values()
        if (
            "ACTIONABLE"
            in item.get(
                "recommendation_states_seen",
                []
            )
        )
    ]

    watch_unique = [
        item
        for item
        in candidate_registry.values()
        if (
            "WATCH"
            in item.get(
                "recommendation_states_seen",
                []
            )
        )
    ]

    return {
        "scanned_decisions": len(
            rows
        )
        + data_skips,
        "successful_recommendation_decisions": len(
            rows
        ),
        "data_skips": (
            data_skips
        ),
        "recommendation_state_counts": dict(
            state_counts
        ),
        "recommendation_reason_counts": dict(
            reason_counts
        ),
        "selected_candidate_stage_counts": dict(
            stage_counts
        ),
        "selected_playbook_counts": dict(
            playbook_counts
        ),
        "unique_candidate_count": len(
            candidate_registry
        ),
        "persistent_candidate_count": len(
            persistent_candidates
        ),
        "candidate_stage_transition_count": len(
            transitioned_candidates
        ),
        "unique_confirmed_candidate_count": len(
            confirmed_unique
        ),
        "unique_watch_candidate_count": len(
            watch_unique
        ),
        "unique_actionable_candidate_count": len(
            actionable_unique
        ),
        "architecture_invariant_violation_count": sum(
            invariant_counts.values()
        ),
        "architecture_invariant_violations": dict(
            invariant_counts
        ),
        "evidence_score": {
            "count": len(
                evidence_scores
            ),
            "mean": (
                round(
                    _mean(
                        evidence_scores
                    )
                    or 0.0,
                    6,
                )
                if evidence_scores
                else None
            ),
            "p25": (
                round(
                    _percentile(
                        evidence_scores,
                        0.25,
                    )
                    or 0.0,
                    6,
                )
                if evidence_scores
                else None
            ),
            "median": (
                round(
                    _percentile(
                        evidence_scores,
                        0.50,
                    )
                    or 0.0,
                    6,
                )
                if evidence_scores
                else None
            ),
            "p75": (
                round(
                    _percentile(
                        evidence_scores,
                        0.75,
                    )
                    or 0.0,
                    6,
                )
                if evidence_scores
                else None
            ),
            "min": (
                round(
                    min(
                        evidence_scores
                    ),
                    6,
                )
                if evidence_scores
                else None
            ),
            "max": (
                round(
                    max(
                        evidence_scores
                    ),
                    6,
                )
                if evidence_scores
                else None
            ),
        },
        "evidence_confidence": {
            "count": len(
                evidence_confidences
            ),
            "mean": (
                round(
                    _mean(
                        evidence_confidences
                    )
                    or 0.0,
                    6,
                )
                if evidence_confidences
                else None
            ),
            "median": (
                round(
                    _percentile(
                        evidence_confidences,
                        0.50,
                    )
                    or 0.0,
                    6,
                )
                if evidence_confidences
                else None
            ),
        },
        "gross_rr": {
            "count": len(
                gross_rr_values
            ),
            "mean": (
                round(
                    _mean(
                        gross_rr_values
                    )
                    or 0.0,
                    6,
                )
                if gross_rr_values
                else None
            ),
            "median": (
                round(
                    _percentile(
                        gross_rr_values,
                        0.50,
                    )
                    or 0.0,
                    6,
                )
                if gross_rr_values
                else None
            ),
        },
        "net_rr": {
            "count": len(
                net_rr_values
            ),
            "mean": (
                round(
                    _mean(
                        net_rr_values
                    )
                    or 0.0,
                    6,
                )
                if net_rr_values
                else None
            ),
            "median": (
                round(
                    _percentile(
                        net_rr_values,
                        0.50,
                    )
                    or 0.0,
                    6,
                )
                if net_rr_values
                else None
            ),
        },
    }


# ---------------------------------------------------------------------------
# Console
# ---------------------------------------------------------------------------


def _print_summary(
    summary: Mapping[
        str,
        Any,
    ],
    *,
    comparison: Mapping[
        str,
        Any,
    ],
) -> None:
    table = Table(
        title=(
            "Swing Unified Architecture Diagnosis"
        ),
        show_header=True,
    )

    table.add_column(
        "指标"
    )

    table.add_column(
        "数值"
    )

    states = (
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
            states.get(
                "NO_TRADE",
                0,
            )
        ),
    )

    table.add_row(
        "WATCH",
        str(
            states.get(
                "WATCH",
                0,
            )
        ),
    )

    table.add_row(
        "ACTIONABLE",
        str(
            states.get(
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
        "跨 Snapshot 持续 Candidate",
        str(
            summary.get(
                "persistent_candidate_count",
                0,
            )
        ),
    )

    table.add_row(
        "发生 Stage 转换 Candidate",
        str(
            summary.get(
                "candidate_stage_transition_count",
                0,
            )
        ),
    )

    table.add_row(
        "Unique Confirmed",
        str(
            summary.get(
                "unique_confirmed_candidate_count",
                0,
            )
        ),
    )

    table.add_row(
        "Unique Actionable",
        str(
            summary.get(
                "unique_actionable_candidate_count",
                0,
            )
        ),
    )

    evidence = (
        summary.get(
            "evidence_score"
        )
        or {}
    )

    table.add_row(
        "Evidence Mean",
        (
            f"{float(evidence['mean']):.3f}"
            if evidence.get(
                "mean"
            )
            is not None
            else "N/A"
        ),
    )

    table.add_row(
        "Evidence Median",
        (
            f"{float(evidence['median']):.3f}"
            if evidence.get(
                "median"
            )
            is not None
            else "N/A"
        ),
    )

    table.add_row(
        "架构不变量违规",
        str(
            summary.get(
                "architecture_invariant_violation_count",
                0,
            )
        ),
    )

    table.add_row(
        "Backtest Recommendation 一致",
        (
            "YES"
            if comparison.get(
                "match"
            )
            is True
            else (
                "NO"
                if comparison.get(
                    "match"
                )
                is False
                else "N/A"
            )
        ),
    )

    console.print(table)

    reasons = (
        summary.get(
            "recommendation_reason_counts"
        )
        or {}
    )

    if reasons:
        reason_table = Table(
            title=(
                "Recommendation Reason Codes"
            ),
            show_header=True,
        )

        reason_table.add_column(
            "Reason"
        )

        reason_table.add_column(
            "Count",
            justify="right",
        )

        ordered = sorted(
            reasons.items(),
            key=lambda item: (
                -int(
                    item[1]
                ),
                str(
                    item[0]
                ),
            ),
        )

        for (
            reason,
            count,
        ) in ordered:
            reason_table.add_row(
                str(reason),
                str(count),
            )

        console.print(
            reason_table
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _print_observability(observability: Mapping[str, Any]) -> None:
    funnel = observability.get("funnel") or {}
    sequential = observability.get("sequential_funnel") or {}
    blockers = observability.get("primary_blocker_counts") or {}
    timing = observability.get("timing") or {}

    table = Table(
        title="Internal Planner Observability Funnel",
        show_header=True,
    )
    table.add_column("Stage")
    table.add_column("Unique Candidates", justify="right")
    for key in (
        "internal_unique_candidates",
        "ever_setup_ready",
        "ever_price_action_confirmed",
        "ever_passive_limit_ready",
        "ever_momentum_detected",
        "ever_evidence_sufficient",
        "ever_planner_seen",
        "ever_entry_reference_available",
        "ever_entry_executable",
        "ever_stop_valid",
        "ever_target_available",
        "ever_rr_pass",
        "ever_risk_pass",
        "ever_plan_feasible",
        "ever_actionable",
    ):
        table.add_row(key, str(funnel.get(key, 0)))
    console.print(table)

    sequential_table = Table(
        title="Setup-Ready Sequential Funnel",
        show_header=True,
    )
    sequential_table.add_column("Stage")
    sequential_table.add_column("Unique Candidates", justify="right")
    for key in (
        "internal_unique_candidates",
        "setup_ready",
        "evidence_sufficient",
        "evidence_sufficient_rr_pass",
        "evidence_sufficient_plan_feasible",
        "evidence_sufficient_actionable",
    ):
        sequential_table.add_row(
            key,
            str(sequential.get(key, 0)),
        )
    console.print(sequential_table)

    policy_counts = observability.get("entry_policy_unique_candidate_distribution") or {}
    if policy_counts:
        policy_table = Table(title="KOL Entry Policy Mix", show_header=True)
        policy_table.add_column("Entry Policy")
        policy_table.add_column("Unique Candidates", justify="right")
        for key, value in sorted(policy_counts.items(), key=lambda item: (-int(item[1]), str(item[0]))):
            policy_table.add_row(str(key), str(value))
        console.print(policy_table)

    blocker_table = Table(
        title="Mutually Exclusive Primary Blockers",
        show_header=True,
    )
    blocker_table.add_column("Blocker")
    blocker_table.add_column("Unique Candidates", justify="right")
    for key, value in sorted(
        blockers.items(),
        key=lambda item: (-int(item[1]), item[0]),
    ):
        blocker_table.add_row(str(key), str(value))
    console.print(blocker_table)

    ladder_table = Table(
        title="Evidence-Qualified Target Ladder Diagnostics",
        show_header=True,
    )
    ladder_table.add_column("Metric")
    ladder_table.add_column("Value", justify="right")

    nearest = (
        observability.get(
            "evidence_qualified_nearest_target_net_rr"
        )
        or {}
    )
    best = (
        observability.get(
            "evidence_qualified_best_market_target_net_rr"
        )
        or {}
    )
    first_rank = (
        observability.get(
            "evidence_qualified_first_target_rank_meeting_minimum"
        )
        or {}
    )

    ladder_table.add_row(
        "nearest_target_net_rr median",
        str(nearest.get("median")),
    )
    ladder_table.add_row(
        "best_market_target_net_rr median",
        str(best.get("median")),
    )
    ladder_table.add_row(
        "first_target_rank_meeting_minimum median",
        str(first_rank.get("median")),
    )
    ladder_table.add_row(
        "rank1_below_min_later_target_meets_min",
        str(
            observability.get(
                "evidence_qualified_rank1_below_min_later_target_meets_min_count",
                0,
            )
        ),
    )
    ladder_table.add_row(
        "no_real_target_meets_min",
        str(
            observability.get(
                "evidence_qualified_no_real_target_meets_min_count",
                0,
            )
        ),
    )
    console.print(ladder_table)

    timing_table = Table(
        title="Backtest Profiling",
        show_header=True,
    )
    timing_table.add_column("Component")
    timing_table.add_column("Calls", justify="right")
    timing_table.add_column("Total s", justify="right")
    timing_table.add_column("Mean ms", justify="right")
    for key, value in sorted(
        timing.items(),
        key=lambda item: -float(
            (item[1] or {}).get("total_seconds") or 0.0
        ),
    ):
        timing_table.add_row(
            str(key),
            str((value or {}).get("count", 0)),
            str((value or {}).get("total_seconds", 0.0)),
            str((value or {}).get("mean_ms")),
        )
    console.print(timing_table)


def diagnose() -> None:
    parser = (
        argparse.ArgumentParser(
            description=(
                "Swing RecommendationEngine "
                "architecture diagnosis"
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
            "交易标的"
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
        "--start",
        default=(
            "2021-01-01 00:00:00"
        ),
        help=(
            "诊断起始 decision_time"
        ),
    )

    parser.add_argument(
        "--end",
        default=(
            "2025-12-31 23:59:59"
        ),
        help=(
            "诊断结束 decision_time"
        ),
    )

    parser.add_argument(
        "--step_hours",
        type=int,
        default=4,
        help=(
            "扫描步长，必须为4的正整数倍"
        ),
    )

    parser.add_argument(
        "--snapshot_bars",
        type=int,
        default=120,
        help=(
            "每个 timeframe 提供给 "
            "RecommendationEngine 的历史窗口"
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

    args = (
        parser.parse_args()
    )

    if (
        args.step_hours
        <= 0
        or args.step_hours
        % 4
        != 0
    ):
        parser.error(
            "--step_hours 必须为正数且为4的整数倍"
        )

    if (
        args.snapshot_bars
        <= 0
    ):
        parser.error(
            "--snapshot_bars 必须大于0"
        )

    if args.equity <= 0:
        parser.error(
            "--equity 必须大于0"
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

    # ------------------------------------------------------------------
    # Historical market data
    # ------------------------------------------------------------------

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
            "[red]"
            "指定时间范围内没有可诊断的 4H close_time。"
            "[/red]"
        )

        return

    # ------------------------------------------------------------------
    # The only strategy entry
    # ------------------------------------------------------------------

    engine = (
        RecommendationEngine()
    )

    candidate_funnel = CandidateFunnelRegistry(
        evidence_threshold=getattr(
            engine,
            "minimum_swing_evidence_score",
            None,
        )
    )
    attach_observability(
        engine,
        candidate_funnel,
    )

    minimum_evidence_score = (
        engine
        .minimum_swing_evidence_score
    )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    rows: list[
        Dict[
            str,
            Any,
        ]
    ] = []

    state_counts: Counter = Counter()

    reason_counts: Counter = Counter()

    stage_counts: Counter = Counter()

    playbook_counts: Counter = Counter()

    invariant_counts: Counter = Counter()

    candidate_registry: Dict[
        str,
        Dict[
            str,
            Any,
        ],
    ] = {}

    data_skips = 0

    # ------------------------------------------------------------------
    # Historical observation loop
    # ------------------------------------------------------------------

    for raw_decision_time in (
        decision_times
    ):
        decision_time = (
            _time(
                raw_decision_time
            )
        )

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
                    f"数据不可用: {exc}"
                    "[/yellow]"
                )

            continue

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

        snapshot = (
            MarketSnapshot(
                symbol=(
                    request.symbol
                ),
                as_of=(
                    decision_time
                    .isoformat()
                ),
                data_status="READY",
            )
        )

        # 不使用 broad try/except。
        #
        # RecommendationEngine 内部出现：
        # - schema error
        # - import error
        # - attribute error
        # - contract mismatch
        #
        # 必须直接暴露。
        result = timed_recommend(
            engine,
            candidate_funnel,
            request,
            snapshots,
            snapshot=(
                snapshot
            ),
        )

        state_counts[
            result.state
        ] += 1

        for reason in (
            result.reason_codes
        ):
            reason_counts[
                str(reason)
            ] += 1

        candidate = (
            result.candidate
        )

        if isinstance(
            candidate,
            SwingCandidate,
        ):
            stage_counts[
                candidate.stage
            ] += 1

            playbook_counts[
                candidate.playbook
            ] += 1

            _update_candidate_registry(
                candidate_registry,
                result=(
                    result
                ),
                decision_time=(
                    decision_time
                ),
            )

        violations = (
            _validate_recommendation(
                result,
                minimum_evidence_score=(
                    minimum_evidence_score
                ),
            )
        )

        for violation in (
            violations
        ):
            invariant_counts[
                violation
            ] += 1

        row = (
            _recommendation_row(
                decision_time,
                result,
            )
        )

        row[
            "architecture_violations"
        ] = (
            violations
        )

        rows.append(
            row
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    summary = (
        _build_summary(
            rows=(
                rows
            ),
            candidate_registry=(
                candidate_registry
            ),
            state_counts=(
                state_counts
            ),
            reason_counts=(
                reason_counts
            ),
            stage_counts=(
                stage_counts
            ),
            playbook_counts=(
                playbook_counts
            ),
            invariant_counts=(
                invariant_counts
            ),
            data_skips=(
                data_skips
            ),
        )
    )

    # ------------------------------------------------------------------
    # Compare same Recommendation statistics with backtest report
    # ------------------------------------------------------------------

    comparison = (
        _compare_with_backtest(
            diagnosis_state_counts=(
                state_counts
            ),
            scanned_decisions=len(
                decision_times
            ),
            symbol=(
                args.symbol
            ),
            market_type=(
                market_type
            ),
            start=(
                start
            ),
            end=(
                end
            ),
            step_hours=(
                args.step_hours
            ),
        )
    )

    # ------------------------------------------------------------------
    # Candidate lifecycle diagnostics
    # ------------------------------------------------------------------

    candidate_lifecycle = []

    for candidate in (
        candidate_registry.values()
    ):
        first_seen = (
            _time(
                candidate[
                    "first_seen"
                ]
            )
        )

        last_seen = (
            _time(
                candidate[
                    "last_seen"
                ]
            )
        )

        candidate_lifecycle.append(
            {
                **candidate,
                "lifetime_hours_observed": (
                    round(
                        (
                            last_seen
                            - first_seen
                        )
                        .total_seconds()
                        / 3600.0,
                        4,
                    )
                ),
                "persisted_across_snapshots": (
                    int(
                        candidate.get(
                            "snapshot_count",
                            0,
                        )
                    )
                    > 1
                ),
                "stage_transition_observed": (
                    len(
                        candidate.get(
                            "stages_seen",
                            [],
                        )
                    )
                    > 1
                ),
            }
        )

    candidate_lifecycle.sort(
        key=lambda item: (
            item[
                "first_seen"
            ],
            item[
                "candidate_id"
            ],
        )
    )

    # ------------------------------------------------------------------
    # Plan diagnostics
    # ------------------------------------------------------------------

    plan_rows = []

    for row in rows:
        if not bool(
            row.get(
                "has_plan"
            )
        ):
            continue

        plan_rows.append(
            {
                "decision_time": (
                    row.get(
                        "decision_time"
                    )
                ),
                "state": (
                    row.get(
                        "state"
                    )
                ),
                "candidate_id": (
                    row.get(
                        "candidate_id"
                    )
                ),
                "candidate_stage": (
                    row.get(
                        "candidate_stage"
                    )
                ),
                "playbook": (
                    row.get(
                        "playbook"
                    )
                ),
                "evidence_score": (
                    row.get(
                        "evidence_score"
                    )
                ),
                "entry_mode": (
                    row.get(
                        "entry_mode"
                    )
                ),
                "gross_rr": (
                    row.get(
                        "gross_rr"
                    )
                ),
                "net_rr": (
                    row.get(
                        "net_rr"
                    )
                ),
                "target_space_score": (
                    row.get(
                        "target_space_score"
                    )
                ),
                "reason_codes": (
                    row.get(
                        "reason_codes"
                    )
                ),
            }
        )

    observability = (
        candidate_funnel.to_dict()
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

    # ------------------------------------------------------------------
    # Console output
    # ------------------------------------------------------------------

    _print_summary(
        summary,
        comparison=(
            comparison
        ),
    )
    _print_observability(
        observability
    )

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    report_payload = {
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
            "direct_evaluator_call": False,
            "legacy_plan_cache": False,
            "legacy_market_context": False,
            "diagnostic_role": (
                "OBSERVE_RECOMMENDATION_ONLY"
            ),
        },
        "parameters": {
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
            "signal_timeframe": (
                "4h"
            ),
            "decision_time_semantics": (
                "4H_CANDLE_CLOSE_TIME"
            ),
            "snapshot_boundary": (
                "candle.close_time <= decision_time"
            ),
            "minimum_evidence_score": (
                minimum_evidence_score
            ),
        },
        "summary": (
            summary
        ),
        "backtest_consistency": (
            comparison
        ),
        "candidate_lifecycle": (
            candidate_lifecycle
        ),
        "plan_diagnostics": (
            plan_rows
        ),
        "observability": (
            observability
        ),
        "recommendation_rows": (
            rows
        ),
    }

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = (
        REPORT_FILE.with_suffix(
            REPORT_FILE.suffix
            + ".tmp"
        )
    )

    temporary.write_text(
        json.dumps(
            report_payload,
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
        f"Swing 诊断报告已保存: {REPORT_FILE}"
        "[/green]"
    )


if __name__ == "__main__":
    diagnose()