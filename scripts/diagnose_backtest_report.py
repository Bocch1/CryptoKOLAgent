# scripts/diagnose_backtest_report.py

"""Unified Swing backtest report diagnostic.

适配当前新架构报告：

    architecture
    parameters
    summary
    candidate_registry
    execution_records

用途：

1. 判断 Candidate funnel 是否仍然存在异常收缩；
2. 判断主要瓶颈是否在 Evidence / Planner / Entry execution；
3. 分析 42 类 EXPIRED_UNFILLED 的原因；
4. 检查 20 笔真实成交交易的 MFE / MAE；
5. 判断高 MFE、低 realized R 是否说明退出效率差；
6. 检查 MAE > 1R 是否可能来自 evaluator excursion 语义；
7. 按 Playbook / Direction / Evidence / Net RR 分组；
8. 检查 TradePlan geometry；
9. 检查 Recommendation → Execution contract；
10. 检查时间因果边界；
11. 检查同一个 candidate 是否重复执行；
12. 输出一个很小的 diagnostic JSON，方便直接发给 ChatGPT。

不做：

- 不重新跑策略；
- 不调用 RecommendationEngine；
- 不重新生成 Candidate；
- 不重新评分；
- 不重新规划 Entry/Stop/Target；
- 不自动调参数。

Windows PowerShell:

    python scripts\\diagnose_backtest_report.py `
        --report cache\\swing_backtest_report.json

输出：

    cache\\swing_backtest_report_diagnostic.json

如果只想看控制台：

    python scripts\\diagnose_backtest_report.py `
        --report cache\\swing_backtest_report.json `
        --no-save
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Callable, Iterable, Mapping, Optional


# ============================================================================
# Optional Rich
# ============================================================================


try:
    from rich.console import Console
    from rich.table import Table
except ImportError:
    Console = None
    Table = None


console = (
    Console()
    if Console is not None
    else None
)


# ============================================================================
# Constants
# ============================================================================


DEFAULT_REPORT = Path(
    "cache/swing_backtest_report.json"
)

FILLED_STATUSES = {
    "TARGET_HIT",
    "STOPPED_OUT",
    "HOLD_TIMEOUT",
}

UNFILLED_STATUSES = {
    "EXPIRED_UNFILLED",
    "STRUCTURE_INVALIDATED_UNFILLED",
    "INVALID_PLAN",
    "INVALID_DATA",
    "DATA_TRUNCATED",
    "EVALUATION_ERROR",
}

TERMINAL_CANDIDATE_STAGES = {
    "INVALIDATED",
    "EXPIRED",
}

ACTIVE_CANDIDATE_STAGES = {
    "DETECTED",
    "DEVELOPING",
    "CONFIRMED",
}

VALID_DIRECTIONS = {
    "LONG",
    "SHORT",
}

VALID_RECOMMENDATION_STATES = {
    "NO_TRADE",
    "WATCH",
    "ACTIONABLE",
}


# ============================================================================
# Generic helpers
# ============================================================================


def _print(
    value: Any = "",
) -> None:
    if console is not None:
        console.print(
            value
        )
    else:
        print(
            value
        )


def _text(
    value: Any,
    default: str = "",
) -> str:
    if value is None:
        return default

    return str(
        value
    ).strip()


def _upper(
    value: Any,
    default: str = "",
) -> str:
    return _text(
        value,
        default,
    ).upper()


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

    if not math.isfinite(
        number
    ):
        return float(
            default
        )

    return number


def _optional_finite(
    value: Any,
) -> Optional[float]:
    if value is None:
        return None

    try:
        number = float(
            value
        )
    except (
        TypeError,
        ValueError,
        OverflowError,
    ):
        return None

    if not math.isfinite(
        number
    ):
        return None

    return number


def _safe_div(
    numerator: float,
    denominator: float,
    *,
    default: float = 0.0,
) -> float:
    if abs(
        denominator
    ) <= 1e-12:
        return default

    return (
        numerator
        / denominator
    )


def _mean(
    values: Iterable[float],
) -> Optional[float]:
    items = [
        float(
            value
        )
        for value
        in values
        if math.isfinite(
            float(
                value
            )
        )
    ]

    if not items:
        return None

    return (
        sum(
            items
        )
        / len(
            items
        )
    )


def _median(
    values: Iterable[float],
) -> Optional[float]:
    items = [
        float(
            value
        )
        for value
        in values
        if math.isfinite(
            float(
                value
            )
        )
    ]

    if not items:
        return None

    return float(
        median(
            items
        )
    )


def _percent(
    numerator: int | float,
    denominator: int | float,
) -> float:
    if denominator == 0:
        return 0.0

    return round(
        float(
            numerator
        )
        / float(
            denominator
        )
        * 100.0,
        4,
    )


def _round_optional(
    value: Optional[float],
    digits: int = 6,
) -> Optional[float]:
    if value is None:
        return None

    return round(
        value,
        digits,
    )


def _quantile(
    values: Iterable[float],
    probability: float,
) -> Optional[float]:
    items = sorted(
        float(
            value
        )
        for value
        in values
        if math.isfinite(
            float(
                value
            )
        )
    )

    if not items:
        return None

    if len(
        items
    ) == 1:
        return items[
            0
        ]

    probability = min(
        max(
            probability,
            0.0,
        ),
        1.0,
    )

    position = (
        (
            len(
                items
            )
            - 1
        )
        * probability
    )

    lower = int(
        math.floor(
            position
        )
    )

    upper = int(
        math.ceil(
            position
        )
    )

    if lower == upper:
        return items[
            lower
        ]

    weight = (
        position
        - lower
    )

    return (
        items[
            lower
        ]
        * (
            1.0
            - weight
        )
        + items[
            upper
        ]
        * weight
    )


def _parse_time(
    value: Any,
) -> Optional[datetime]:
    """Normalize report timestamps to UTC-naive datetime.

    Backtest reports may contain a mixture of:

        2021-01-01T03:59:59.999000
        2021-01-01T03:59:59.999000+00:00
        2021-01-01T03:59:59.999000Z
        2021-01-01 04:00:00

    Internal diagnostic comparisons must use one consistent
    representation.

    Policy:

    - timezone-aware timestamps:
        convert to UTC, then remove tzinfo

    - timezone-naive timestamps:
        treat as already normalized backtest UTC time

    Result:

        always returns UTC-naive datetime
    """

    text = _text(
        value
    )

    if not text:
        return None

    normalized = text.strip()

    if normalized.endswith(
        "Z"
    ):
        normalized = (
            normalized[:-1]
            + "+00:00"
        )

    parsed: Optional[
        datetime
    ] = None

    try:
        parsed = (
            datetime.fromisoformat(
                normalized
            )
        )

    except ValueError:
        pass

    if parsed is None:
        formats = (
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d",
        )

        for fmt in formats:
            try:
                parsed = (
                    datetime.strptime(
                        normalized,
                        fmt,
                    )
                )

                break

            except ValueError:
                continue

    if parsed is None:
        return None

    # All internal comparisons use UTC-naive datetime.
    if parsed.tzinfo is not None:
        parsed = (
            parsed
            .astimezone(
                timezone.utc
            )
            .replace(
                tzinfo=None
            )
        )

    return parsed

def _json_ready(
    value: Any,
) -> Any:
    if isinstance(
        value,
        dict,
    ):
        return {
            str(
                key
            ): _json_ready(
                item
            )
            for (
                key,
                item,
            ) in value.items()
        }

    if isinstance(
        value,
        list,
    ):
        return [
            _json_ready(
                item
            )
            for item
            in value
        ]

    if isinstance(
        value,
        tuple,
    ):
        return [
            _json_ready(
                item
            )
            for item
            in value
        ]

    if isinstance(
        value,
        float,
    ):
        if not math.isfinite(
            value
        ):
            return None

    return value


# ============================================================================
# Report loading
# ============================================================================


def load_report(
    path: Path,
) -> dict[str, Any]:
    try:
        payload = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as exc:
        raise SystemExit(
            f"无法读取报告 {path}: {exc}"
        ) from exc

    if not isinstance(
        payload,
        dict,
    ):
        raise SystemExit(
            "报告根节点必须为 JSON object"
        )

    candidate_registry = (
        payload.get(
            "candidate_registry"
        )
    )

    execution_records = (
        payload.get(
            "execution_records"
        )
    )

    if not isinstance(
        candidate_registry,
        list,
    ):
        raise SystemExit(
            "报告缺少 candidate_registry 数组"
        )

    if not isinstance(
        execution_records,
        list,
    ):
        raise SystemExit(
            "报告缺少 execution_records 数组"
        )

    return payload


# ============================================================================
# Execution helpers
# ============================================================================


def status_of(
    row: Mapping[str, Any],
) -> str:
    return _upper(
        row.get(
            "status"
        ),
        "UNKNOWN",
    )


def action_of(
    row: Mapping[str, Any],
) -> str:
    return _upper(
        row.get(
            "action"
        )
        or row.get(
            "recommendation_action"
        ),
        "UNKNOWN",
    )


def recommendation_state_of(
    row: Mapping[str, Any],
) -> str:
    return _upper(
        row.get(
            "recommendation_state"
        ),
        "UNKNOWN",
    )


def playbook_of(
    row: Mapping[str, Any],
) -> str:
    return _upper(
        row.get(
            "playbook"
        ),
        "UNKNOWN",
    )


def candidate_stage_of(
    row: Mapping[str, Any],
) -> str:
    return _upper(
        row.get(
            "candidate_stage"
        ),
        "UNKNOWN",
    )


def candidate_id_of(
    row: Mapping[str, Any],
) -> str:
    return _text(
        row.get(
            "candidate_id"
        )
    )


def is_filled(
    row: Mapping[str, Any],
) -> bool:
    return (
        row.get(
            "fill_time"
        )
        is not None
    )


def is_completed(
    row: Mapping[str, Any],
) -> bool:
    return (
        is_filled(
            row
        )
        and row.get(
            "exit_time"
        )
        is not None
    )


# ============================================================================
# Numeric distributions
# ============================================================================


def numeric_summary(
    values: Iterable[
        Optional[float]
    ],
) -> dict[str, Any]:
    items = [
        float(
            value
        )
        for value
        in values
        if (
            value is not None
            and math.isfinite(
                float(
                    value
                )
            )
        )
    ]

    if not items:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p25": None,
            "p75": None,
            "min": None,
            "max": None,
        }

    return {
        "count": len(
            items
        ),
        "mean": _round_optional(
            _mean(
                items
            )
        ),
        "median": _round_optional(
            _median(
                items
            )
        ),
        "p25": _round_optional(
            _quantile(
                items,
                0.25,
            )
        ),
        "p75": _round_optional(
            _quantile(
                items,
                0.75,
            )
        ),
        "min": round(
            min(
                items
            ),
            6,
        ),
        "max": round(
            max(
                items
            ),
            6,
        ),
    }


# ============================================================================
# Trade performance
# ============================================================================


def trade_performance(
    rows: Iterable[
        Mapping[str, Any]
    ],
) -> dict[str, Any]:
    trades = [
        row
        for row
        in rows
        if is_completed(
            row
        )
    ]

    rs = [
        _finite(
            row.get(
                "r_multiple"
            )
        )
        for row
        in trades
    ]

    pnls = [
        _finite(
            row.get(
                "pnl_usd"
            )
        )
        for row
        in trades
    ]

    wins = [
        value
        for value
        in rs
        if value > 1e-12
    ]

    losses = [
        value
        for value
        in rs
        if value < -1e-12
    ]

    flats = [
        value
        for value
        in rs
        if abs(
            value
        )
        <= 1e-12
    ]

    gross_profit_r = sum(
        wins
    )

    gross_loss_r = abs(
        sum(
            losses
        )
    )

    pf_infinite = (
        gross_profit_r > 0
        and gross_loss_r <= 1e-12
    )

    pf = (
        None
        if pf_infinite
        else _safe_div(
            gross_profit_r,
            gross_loss_r,
            default=0.0,
        )
    )

    mfe_values = [
        _optional_finite(
            row.get(
                "mfe_r"
            )
        )
        for row
        in trades
    ]

    mae_values = [
        _optional_finite(
            row.get(
                "mae_r"
            )
        )
        for row
        in trades
    ]

    return {
        "trades": len(
            trades
        ),
        "wins": len(
            wins
        ),
        "losses": len(
            losses
        ),
        "flat": len(
            flats
        ),
        "win_rate_pct": _percent(
            len(
                wins
            ),
            len(
                trades
            ),
        ),
        "profit_factor": (
            _round_optional(
                pf
            )
        ),
        "profit_factor_infinite": (
            pf_infinite
        ),
        "total_r": round(
            sum(
                rs
            ),
            6,
        ),
        "average_r": round(
            _safe_div(
                sum(
                    rs
                ),
                len(
                    rs
                ),
            ),
            6,
        ),
        "median_r": _round_optional(
            _median(
                rs
            )
        ),
        "total_pnl_usd": round(
            sum(
                pnls
            ),
            2,
        ),
        "average_mfe_r": _round_optional(
            _mean(
                value
                for value
                in mfe_values
                if value is not None
            )
        ),
        "average_mae_r": _round_optional(
            _mean(
                value
                for value
                in mae_values
                if value is not None
            )
        ),
        "mfe_distribution": numeric_summary(
            mfe_values
        ),
        "mae_distribution": numeric_summary(
            mae_values
        ),
    }


# ============================================================================
# Candidate registry
# ============================================================================


def analyze_candidates(
    registry: list[
        Mapping[str, Any]
    ],
) -> dict[str, Any]:
    latest_stage_counts: Counter[
        str
    ] = Counter()

    playbook_counts: Counter[
        str
    ] = Counter()

    direction_counts: Counter[
        str
    ] = Counter()

    actionable_candidates = 0

    watch_candidates = 0

    no_trade_candidates = 0

    observation_counts: list[
        float
    ] = []

    evidence_scores: list[
        float
    ] = []

    lifetimes_hours: list[
        float
    ] = []

    duplicate_ids: Counter[
        str
    ] = Counter()

    for item in registry:
        cid = _text(
            item.get(
                "candidate_id"
            )
        )

        if cid:
            duplicate_ids[
                cid
            ] += 1

        latest = item.get(
            "latest"
        )

        if not isinstance(
            latest,
            Mapping,
        ):
            latest = {}

        stage = _upper(
            latest.get(
                "stage"
            ),
            "UNKNOWN",
        )

        latest_stage_counts[
            stage
        ] += 1

        playbook_counts[
            _upper(
                latest.get(
                    "playbook"
                ),
                "UNKNOWN",
            )
        ] += 1

        direction_counts[
            _upper(
                latest.get(
                    "direction"
                ),
                "UNKNOWN",
            )
        ] += 1

        evidence = (
            _optional_finite(
                latest.get(
                    "evidence_score"
                )
            )
        )

        if evidence is not None:
            evidence_scores.append(
                evidence
            )

        state_counts = (
            item.get(
                "recommendation_state_counts"
            )
        )

        if not isinstance(
            state_counts,
            Mapping,
        ):
            state_counts = {}

        if (
            _finite(
                state_counts.get(
                    "ACTIONABLE"
                )
            )
            > 0
        ):
            actionable_candidates += 1

        if (
            _finite(
                state_counts.get(
                    "WATCH"
                )
            )
            > 0
        ):
            watch_candidates += 1

        if (
            _finite(
                state_counts.get(
                    "NO_TRADE"
                )
            )
            > 0
        ):
            no_trade_candidates += 1

        observation_counts.append(
            sum(
                _finite(
                    count
                )
                for count
                in state_counts.values()
            )
        )

        first_seen = (
            _parse_time(
                item.get(
                    "first_seen"
                )
            )
        )

        last_seen = (
            _parse_time(
                item.get(
                    "last_seen"
                )
            )
        )

        if (
            first_seen is not None
            and last_seen is not None
            and last_seen >= first_seen
        ):
            lifetimes_hours.append(
                (
                    last_seen
                    - first_seen
                ).total_seconds()
                / 3600.0
            )

    duplicates = {
        cid: count
        for (
            cid,
            count,
        ) in duplicate_ids.items()
        if count > 1
    }

    return {
        "unique_candidates": len(
            registry
        ),
        "candidate_id_duplicates": (
            duplicates
        ),
        "candidate_id_duplicate_count": len(
            duplicates
        ),
        "latest_stage_counts": dict(
            latest_stage_counts
        ),
        "playbook_counts": dict(
            playbook_counts
        ),
        "direction_counts": dict(
            direction_counts
        ),
        "candidates_ever_actionable": (
            actionable_candidates
        ),
        "candidates_ever_watch": (
            watch_candidates
        ),
        "candidates_ever_no_trade": (
            no_trade_candidates
        ),
        "actionable_candidate_rate_pct": (
            _percent(
                actionable_candidates,
                len(
                    registry
                ),
            )
        ),
        "observations_per_candidate": (
            numeric_summary(
                observation_counts
            )
        ),
        "candidate_lifetime_hours": (
            numeric_summary(
                lifetimes_hours
            )
        ),
        "latest_evidence_score": (
            numeric_summary(
                evidence_scores
            )
        ),
    }


# ============================================================================
# Contract checks
# ============================================================================


def analyze_execution_contract(
    rows: list[
        Mapping[str, Any]
    ],
) -> dict[str, Any]:
    violations: Counter[
        str
    ] = Counter()

    examples: dict[
        str,
        list[
            dict[str, Any]
        ],
    ] = defaultdict(
        list
    )

    def flag(
        code: str,
        row: Mapping[str, Any],
        detail: str = "",
    ) -> None:
        violations[
            code
        ] += 1

        if len(
            examples[
                code
            ]
        ) < 5:
            examples[
                code
            ].append(
                {
                    "candidate_id": (
                        candidate_id_of(
                            row
                        )
                    ),
                    "decision_time": (
                        row.get(
                            "decision_time"
                        )
                    ),
                    "status": (
                        status_of(
                            row
                        )
                    ),
                    "detail": (
                        detail
                    ),
                }
            )

    seen_execution_candidates: Counter[
        str
    ] = Counter()

    for row in rows:
        cid = (
            candidate_id_of(
                row
            )
        )

        if cid:
            seen_execution_candidates[
                cid
            ] += 1

        recommendation_state = (
            recommendation_state_of(
                row
            )
        )

        if (
            recommendation_state
            != "ACTIONABLE"
        ):
            flag(
                "EXECUTION_OF_NON_ACTIONABLE",
                row,
                recommendation_state,
            )

        stage = (
            candidate_stage_of(
                row
            )
        )

        if stage != "CONFIRMED":
            flag(
                "EXECUTION_OF_NON_CONFIRMED_CANDIDATE",
                row,
                stage,
            )

        action = (
            action_of(
                row
            )
        )

        recommendation_action = (
            _upper(
                row.get(
                    "recommendation_action"
                )
            )
        )

        if (
            recommendation_action
            and action
            != recommendation_action
        ):
            flag(
                "ACTION_MISMATCH",
                row,
                (
                    f"execution={action}, "
                    f"recommendation={recommendation_action}"
                ),
            )

        if action not in VALID_DIRECTIONS:
            flag(
                "INVALID_EXECUTION_ACTION",
                row,
                action,
            )

        decision_time = (
            _parse_time(
                row.get(
                    "decision_time"
                )
            )
        )

        fill_time = (
            _parse_time(
                row.get(
                    "fill_time"
                )
            )
        )

        exit_time = (
            _parse_time(
                row.get(
                    "exit_time"
                )
            )
        )

        if (
            fill_time is not None
            and decision_time is not None
            and fill_time <= decision_time
        ):
            flag(
                "CAUSAL_FILL_TIME_VIOLATION",
                row,
                (
                    f"decision={decision_time}, "
                    f"fill={fill_time}"
                ),
            )

        if (
            fill_time is not None
            and exit_time is not None
            and exit_time < fill_time
        ):
            flag(
                "EXIT_BEFORE_FILL",
                row,
                (
                    f"fill={fill_time}, "
                    f"exit={exit_time}"
                ),
            )

        status = (
            status_of(
                row
            )
        )

        if (
            status
            in UNFILLED_STATUSES
            and fill_time is not None
        ):
            flag(
                "UNFILLED_STATUS_HAS_FILL_TIME",
                row,
            )

        if (
            status
            in FILLED_STATUSES
            and fill_time is None
        ):
            flag(
                "FILLED_STATUS_MISSING_FILL_TIME",
                row,
            )

        entry = (
            _optional_finite(
                row.get(
                    "planned_entry"
                )
            )
        )

        if entry is None:
            entry = (
                _optional_finite(
                    row.get(
                        "entry_target"
                    )
                )
            )

        stop = (
            _optional_finite(
                row.get(
                    "stop_price"
                )
            )
        )

        if stop is None:
            stop = (
                _optional_finite(
                    row.get(
                        "stop_loss"
                    )
                )
            )

        target = (
            _optional_finite(
                row.get(
                    "target_price"
                )
            )
        )

        if target is None:
            targets = (
                row.get(
                    "take_profit_targets"
                )
            )

            if (
                isinstance(
                    targets,
                    list,
                )
                and targets
            ):
                target = (
                    _optional_finite(
                        targets[
                            0
                        ]
                    )
                )

        if (
            entry is not None
            and stop is not None
            and target is not None
        ):
            if action == "LONG":
                if not (
                    stop
                    < entry
                    < target
                ):
                    flag(
                        "INVALID_LONG_GEOMETRY",
                        row,
                        (
                            f"stop={stop}, "
                            f"entry={entry}, "
                            f"target={target}"
                        ),
                    )

            elif action == "SHORT":
                if not (
                    target
                    < entry
                    < stop
                ):
                    flag(
                        "INVALID_SHORT_GEOMETRY",
                        row,
                        (
                            f"target={target}, "
                            f"entry={entry}, "
                            f"stop={stop}"
                        ),
                    )

            risk = abs(
                entry
                - stop
            )

            reward = abs(
                target
                - entry
            )

            calculated_rr = (
                _safe_div(
                    reward,
                    risk,
                )
            )

            reported_gross_rr = (
                _optional_finite(
                    row.get(
                        "gross_rr"
                    )
                )
            )

            if (
                reported_gross_rr
                is not None
                and abs(
                    calculated_rr
                    - reported_gross_rr
                )
                > max(
                    0.05,
                    reported_gross_rr
                    * 0.03,
                )
            ):
                flag(
                    "GROSS_RR_GEOMETRY_MISMATCH",
                    row,
                    (
                        f"calculated={calculated_rr:.4f}, "
                        f"reported={reported_gross_rr:.4f}"
                    ),
                )

        zone = (
            row.get(
                "entry_zone"
            )
        )

        entry_target = (
            _optional_finite(
                row.get(
                    "entry_target"
                )
            )
        )

        if (
            entry_target is not None
            and isinstance(
                zone,
                list,
            )
            and len(
                zone
            )
            >= 2
        ):
            low = min(
                _finite(
                    zone[
                        0
                    ]
                ),
                _finite(
                    zone[
                        1
                    ]
                ),
            )

            high = max(
                _finite(
                    zone[
                        0
                    ]
                ),
                _finite(
                    zone[
                        1
                    ]
                ),
            )

            tolerance = max(
                abs(
                    entry_target
                )
                * 1e-8,
                1e-8,
            )

            if not (
                low
                - tolerance
                <= entry_target
                <= high
                + tolerance
            ):
                flag(
                    "ENTRY_TARGET_OUTSIDE_ZONE",
                    row,
                    (
                        f"zone={zone}, "
                        f"entry={entry_target}"
                    ),
                )

        r_multiple = (
            _optional_finite(
                row.get(
                    "r_multiple"
                )
            )
        )

        if (
            status == "STOPPED_OUT"
            and r_multiple is not None
            and r_multiple > 0
        ):
            flag(
                "STOPPED_OUT_POSITIVE_R",
                row,
                str(
                    r_multiple
                ),
            )

        if (
            status == "TARGET_HIT"
            and r_multiple is not None
            and r_multiple <= 0
        ):
            flag(
                "TARGET_HIT_NON_POSITIVE_R",
                row,
                str(
                    r_multiple
                ),
            )

    duplicate_execution_candidates = {
        cid: count
        for (
            cid,
            count,
        ) in seen_execution_candidates.items()
        if count > 1
    }

    if duplicate_execution_candidates:
        violations[
            "DUPLICATE_CANDIDATE_EXECUTION"
        ] = len(
            duplicate_execution_candidates
        )

        examples[
            "DUPLICATE_CANDIDATE_EXECUTION"
        ] = [
            {
                "candidate_id": (
                    cid
                ),
                "execution_count": (
                    count
                ),
            }
            for (
                cid,
                count,
            ) in list(
                duplicate_execution_candidates.items()
            )[
                :5
            ]
        ]

    return {
        "passes": (
            sum(
                violations.values()
            )
            == 0
        ),
        "violation_counts": dict(
            violations
        ),
        "examples": dict(
            examples
        ),
        "unique_execution_candidate_count": len(
            seen_execution_candidates
        ),
        "duplicate_execution_candidate_count": len(
            duplicate_execution_candidates
        ),
    }


# ============================================================================
# Entry execution analysis
# ============================================================================


def analyze_entry_execution(
    rows: list[
        Mapping[str, Any]
    ],
    *,
    near_touch_r: float,
) -> dict[str, Any]:
    attempts = len(
        rows
    )

    filled = [
        row
        for row
        in rows
        if is_filled(
            row
        )
    ]

    unfilled = [
        row
        for row
        in rows
        if not is_filled(
            row
        )
    ]

    expired = [
        row
        for row
        in rows
        if status_of(
            row
        )
        == "EXPIRED_UNFILLED"
    ]

    missed_rs = [
        value
        for value
        in (
            _optional_finite(
                row.get(
                    "wait_window_missed_r"
                )
            )
            for row
            in expired
        )
        if value is not None
    ]

    favorable_rs = [
        value
        for value
        in (
            _optional_finite(
                row.get(
                    "wait_window_best_favorable_r"
                )
            )
            for row
            in expired
        )
        if value is not None
    ]

    near_touch = [
        row
        for row
        in expired
        if (
            (
                _optional_finite(
                    row.get(
                        "wait_window_missed_r"
                    )
                )
                is not None
            )
            and _finite(
                row.get(
                    "wait_window_missed_r"
                )
            )
            <= near_touch_r
        )
    ]

    very_near_touch = [
        row
        for row
        in expired
        if (
            (
                _optional_finite(
                    row.get(
                        "wait_window_missed_r"
                    )
                )
                is not None
            )
            and _finite(
                row.get(
                    "wait_window_missed_r"
                )
            )
            <= 0.10
        )
    ]

    runaway_after_miss = [
        row
        for row
        in expired
        if (
            _finite(
                row.get(
                    "wait_window_best_favorable_r"
                )
            )
            >= 1.0
        )
    ]

    large_runaway_after_miss = [
        row
        for row
        in expired
        if (
            _finite(
                row.get(
                    "wait_window_best_favorable_r"
                )
            )
            >= 2.0
        )
    ]

    return {
        "execution_attempts": (
            attempts
        ),
        "filled_attempts": len(
            filled
        ),
        "unfilled_attempts": len(
            unfilled
        ),
        "fill_rate_pct": _percent(
            len(
                filled
            ),
            attempts,
        ),
        "unfilled_rate_pct": _percent(
            len(
                unfilled
            ),
            attempts,
        ),
        "expired_unfilled": len(
            expired
        ),
        "expired_unfilled_rate_pct": (
            _percent(
                len(
                    expired
                ),
                attempts,
            )
        ),
        "missed_entry_r": (
            numeric_summary(
                missed_rs
            )
        ),
        "unfilled_best_favorable_r": (
            numeric_summary(
                favorable_rs
            )
        ),
        "near_touch_threshold_r": (
            near_touch_r
        ),
        "near_touch_count": len(
            near_touch
        ),
        "near_touch_pct_of_expired": (
            _percent(
                len(
                    near_touch
                ),
                len(
                    expired
                ),
            )
        ),
        "very_near_touch_0_10r_count": len(
            very_near_touch
        ),
        "very_near_touch_0_10r_pct": (
            _percent(
                len(
                    very_near_touch
                ),
                len(
                    expired
                ),
            )
        ),
        "missed_then_price_moved_1r_count": len(
            runaway_after_miss
        ),
        "missed_then_price_moved_1r_pct": (
            _percent(
                len(
                    runaway_after_miss
                ),
                len(
                    expired
                ),
            )
        ),
        "missed_then_price_moved_2r_count": len(
            large_runaway_after_miss
        ),
        "missed_then_price_moved_2r_pct": (
            _percent(
                len(
                    large_runaway_after_miss
                ),
                len(
                    expired
                ),
            )
        ),
    }


# ============================================================================
# MFE / MAE diagnostics
# ============================================================================


def analyze_excursions(
    rows: list[
        Mapping[str, Any]
    ],
    *,
    high_mfe_r: float,
    high_mae_r: float,
) -> dict[str, Any]:
    filled = [
        row
        for row
        in rows
        if is_completed(
            row
        )
    ]

    stopped = [
        row
        for row
        in filled
        if status_of(
            row
        )
        == "STOPPED_OUT"
    ]

    targets = [
        row
        for row
        in filled
        if status_of(
            row
        )
        == "TARGET_HIT"
    ]

    timeouts = [
        row
        for row
        in filled
        if status_of(
            row
        )
        == "HOLD_TIMEOUT"
    ]

    same_bar_ambiguous = [
        row
        for row
        in filled
        if bool(
            row.get(
                "same_bar_ambiguous"
            )
        )
    ]

    stopped_mfe_ge_1 = [
        row
        for row
        in stopped
        if _finite(
            row.get(
                "mfe_r"
            )
        )
        >= 1.0
    ]

    stopped_mfe_ge_2 = [
        row
        for row
        in stopped
        if _finite(
            row.get(
                "mfe_r"
            )
        )
        >= 2.0
    ]

    stopped_high_mae = [
        row
        for row
        in stopped
        if _finite(
            row.get(
                "mae_r"
            )
        )
        > high_mae_r
    ]

    all_high_mae = [
        row
        for row
        in filled
        if _finite(
            row.get(
                "mae_r"
            )
        )
        > high_mae_r
    ]

    high_mfe_low_realized = [
        row
        for row
        in filled
        if (
            _finite(
                row.get(
                    "mfe_r"
                )
            )
            >= high_mfe_r
            and _finite(
                row.get(
                    "r_multiple"
                )
            )
            < 0.5
        )
    ]

    mfe_reached_planned_target_but_not_target_hit = []

    for row in filled:
        if status_of(
            row
        ) == "TARGET_HIT":
            continue

        mfe = _optional_finite(
            row.get(
                "mfe_r"
            )
        )

        gross_rr = _optional_finite(
            row.get(
                "gross_rr"
            )
        )

        if (
            mfe is not None
            and gross_rr is not None
            and mfe
            >= gross_rr
            * 0.98
        ):
            mfe_reached_planned_target_but_not_target_hit.append(
                row
            )

    winner_capture_values: list[
        float
    ] = []

    for row in filled:
        realized = _finite(
            row.get(
                "r_multiple"
            )
        )

        mfe = _finite(
            row.get(
                "mfe_r"
            )
        )

        if (
            realized > 0
            and mfe > 1e-9
        ):
            winner_capture_values.append(
                realized
                / mfe
            )

    return {
        "filled_trades": len(
            filled
        ),
        "status_counts": dict(
            Counter(
                status_of(
                    row
                )
                for row
                in filled
            )
        ),
        "mfe": numeric_summary(
            _optional_finite(
                row.get(
                    "mfe_r"
                )
            )
            for row
            in filled
        ),
        "mae": numeric_summary(
            _optional_finite(
                row.get(
                    "mae_r"
                )
            )
            for row
            in filled
        ),
        "same_bar_ambiguous_count": len(
            same_bar_ambiguous
        ),
        "same_bar_ambiguous_pct": (
            _percent(
                len(
                    same_bar_ambiguous
                ),
                len(
                    filled
                ),
            )
        ),
        "stopped_trade_count": len(
            stopped
        ),
        "stopped_with_mfe_ge_1r_count": len(
            stopped_mfe_ge_1
        ),
        "stopped_with_mfe_ge_1r_pct": (
            _percent(
                len(
                    stopped_mfe_ge_1
                ),
                len(
                    stopped
                ),
            )
        ),
        "stopped_with_mfe_ge_2r_count": len(
            stopped_mfe_ge_2
        ),
        "stopped_with_mfe_ge_2r_pct": (
            _percent(
                len(
                    stopped_mfe_ge_2
                ),
                len(
                    stopped
                ),
            )
        ),
        "high_mae_threshold_r": (
            high_mae_r
        ),
        "stopped_with_mae_above_threshold_count": len(
            stopped_high_mae
        ),
        "stopped_with_mae_above_threshold_pct": (
            _percent(
                len(
                    stopped_high_mae
                ),
                len(
                    stopped
                ),
            )
        ),
        "all_trades_mae_above_threshold_count": len(
            all_high_mae
        ),
        "all_trades_mae_above_threshold_pct": (
            _percent(
                len(
                    all_high_mae
                ),
                len(
                    filled
                ),
            )
        ),
        "high_mfe_threshold_r": (
            high_mfe_r
        ),
        "high_mfe_but_realized_lt_0_5r_count": len(
            high_mfe_low_realized
        ),
        "high_mfe_but_realized_lt_0_5r_pct": (
            _percent(
                len(
                    high_mfe_low_realized
                ),
                len(
                    filled
                ),
            )
        ),
        "mfe_reached_planned_target_but_status_not_target_hit_count": len(
            mfe_reached_planned_target_but_not_target_hit
        ),
        "target_hit_count": len(
            targets
        ),
        "hold_timeout_count": len(
            timeouts
        ),
        "winner_realized_to_mfe_capture": (
            numeric_summary(
                winner_capture_values
            )
        ),
        "examples": {
            "stopped_after_mfe_ge_1r": [
                _compact_trade(
                    row
                )
                for row
                in stopped_mfe_ge_1[
                    :10
                ]
            ],
            "high_mfe_low_realized": [
                _compact_trade(
                    row
                )
                for row
                in high_mfe_low_realized[
                    :10
                ]
            ],
            "high_mae": [
                _compact_trade(
                    row
                )
                for row
                in all_high_mae[
                    :10
                ]
            ],
            "mfe_reached_target_but_not_target_hit": [
                _compact_trade(
                    row
                )
                for row
                in mfe_reached_planned_target_but_not_target_hit[
                    :10
                ]
            ],
        },
    }


# ============================================================================
# Group analysis
# ============================================================================


def _compact_trade(
    row: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "candidate_id": (
            candidate_id_of(
                row
            )
        ),
        "decision_time": (
            row.get(
                "decision_time"
            )
        ),
        "playbook": (
            playbook_of(
                row
            )
        ),
        "action": (
            action_of(
                row
            )
        ),
        "status": (
            status_of(
                row
            )
        ),
        "evidence_score": (
            _optional_finite(
                row.get(
                    "evidence_score"
                )
            )
        ),
        "gross_rr": (
            _optional_finite(
                row.get(
                    "gross_rr"
                )
            )
        ),
        "net_rr": (
            _optional_finite(
                row.get(
                    "net_rr"
                )
            )
        ),
        "r_multiple": (
            _optional_finite(
                row.get(
                    "r_multiple"
                )
            )
        ),
        "mfe_r": (
            _optional_finite(
                row.get(
                    "mfe_r"
                )
            )
        ),
        "mae_r": (
            _optional_finite(
                row.get(
                    "mae_r"
                )
            )
        ),
        "wait_window_missed_r": (
            _optional_finite(
                row.get(
                    "wait_window_missed_r"
                )
            )
        ),
    }


def attempt_group_stats(
    rows: list[
        Mapping[str, Any]
    ],
) -> dict[str, Any]:
    filled = [
        row
        for row
        in rows
        if is_filled(
            row
        )
    ]

    evidence = [
        _optional_finite(
            row.get(
                "evidence_score"
            )
        )
        for row
        in rows
    ]

    net_rrs = [
        _optional_finite(
            row.get(
                "net_rr"
            )
        )
        for row
        in rows
    ]

    gross_rrs = [
        _optional_finite(
            row.get(
                "gross_rr"
            )
        )
        for row
        in rows
    ]

    target_space = [
        _optional_finite(
            row.get(
                "target_space_score"
            )
        )
        for row
        in rows
    ]

    cost_drag = []

    for row in rows:
        gross = (
            _optional_finite(
                row.get(
                    "gross_rr"
                )
            )
        )

        net = (
            _optional_finite(
                row.get(
                    "net_rr"
                )
            )
        )

        if (
            gross is not None
            and net is not None
        ):
            cost_drag.append(
                gross
                - net
            )

    return {
        "attempts": len(
            rows
        ),
        "unique_candidates": len(
            {
                candidate_id_of(
                    row
                )
                for row
                in rows
                if candidate_id_of(
                    row
                )
            }
        ),
        "fills": len(
            filled
        ),
        "fill_rate_pct": (
            _percent(
                len(
                    filled
                ),
                len(
                    rows
                ),
            )
        ),
        "status_counts": dict(
            Counter(
                status_of(
                    row
                )
                for row
                in rows
            )
        ),
        "evidence_score": (
            numeric_summary(
                evidence
            )
        ),
        "gross_rr": (
            numeric_summary(
                gross_rrs
            )
        ),
        "net_rr": (
            numeric_summary(
                net_rrs
            )
        ),
        "target_space_score": (
            numeric_summary(
                target_space
            )
        ),
        "gross_to_net_rr_cost_drag": (
            numeric_summary(
                cost_drag
            )
        ),
        "filled_performance": (
            trade_performance(
                filled
            )
        ),
    }


def group_attempts(
    rows: list[
        Mapping[str, Any]
    ],
    key_fn: Callable[
        [Mapping[str, Any]],
        str,
    ],
) -> dict[
    str,
    dict[str, Any],
]:
    groups: dict[
        str,
        list[
            Mapping[str, Any]
        ],
    ] = defaultdict(
        list
    )

    for row in rows:
        key = _text(
            key_fn(
                row
            ),
            "UNKNOWN",
        )

        groups[
            key
        ].append(
            row
        )

    return {
        key: attempt_group_stats(
            group
        )
        for (
            key,
            group,
        ) in sorted(
            groups.items()
        )
    }


def evidence_bucket(
    row: Mapping[str, Any],
) -> str:
    value = (
        _finite(
            row.get(
                "evidence_score"
            )
        )
    )

    if value < 0.50:
        return "<0.50"

    if value < 0.55:
        return "0.50-0.55"

    if value < 0.60:
        return "0.55-0.60"

    if value < 0.65:
        return "0.60-0.65"

    if value < 0.70:
        return "0.65-0.70"

    return ">=0.70"


def net_rr_bucket(
    row: Mapping[str, Any],
) -> str:
    value = (
        _finite(
            row.get(
                "net_rr"
            )
        )
    )

    if value < 1.5:
        return "<1.5"

    if value < 2.0:
        return "1.5-2.0"

    if value < 3.0:
        return "2.0-3.0"

    return ">=3.0"


# ============================================================================
# Automatic diagnosis
# ============================================================================


def build_diagnosis(
    *,
    report: Mapping[str, Any],
    candidate_analysis: Mapping[str, Any],
    execution_analysis: Mapping[str, Any],
    excursion_analysis: Mapping[str, Any],
    contract_analysis: Mapping[str, Any],
    overall_performance: Mapping[str, Any],
) -> list[dict[str, Any]]:
    diagnoses: list[
        dict[str, Any]
    ] = []

    def add(
        priority: int,
        code: str,
        severity: str,
        conclusion: str,
        evidence: dict[str, Any],
        next_action: str,
    ) -> None:
        diagnoses.append(
            {
                "priority": (
                    priority
                ),
                "code": (
                    code
                ),
                "severity": (
                    severity
                ),
                "conclusion": (
                    conclusion
                ),
                "evidence": (
                    evidence
                ),
                "next_action": (
                    next_action
                ),
            }
        )

    violation_counts = (
        contract_analysis.get(
            "violation_counts",
            {}
        )
    )

    critical_contract_count = sum(
        int(
            value
        )
        for (
            key,
            value,
        ) in violation_counts.items()
        if key
        in {
            "CAUSAL_FILL_TIME_VIOLATION",
            "EXIT_BEFORE_FILL",
            "INVALID_LONG_GEOMETRY",
            "INVALID_SHORT_GEOMETRY",
            "GROSS_RR_GEOMETRY_MISMATCH",
            "EXECUTION_OF_NON_ACTIONABLE",
            "EXECUTION_OF_NON_CONFIRMED_CANDIDATE",
            "DUPLICATE_CANDIDATE_EXECUTION",
        }
    )

    if critical_contract_count > 0:
        add(
            1,
            "EXECUTION_CONTRACT_FAILURE",
            "CRITICAL",
            (
                "存在执行/几何/因果 contract violation，"
                "当前 PnL 暂时不能用于评价策略质量。"
            ),
            {
                "critical_violation_count": (
                    critical_contract_count
                ),
                "violations": (
                    violation_counts
                ),
            },
            (
                "先修复对应 contract，再重新回测；"
                "不要调整 Evidence 或 RR 参数。"
            ),
        )

    fill_rate = (
        _finite(
            execution_analysis.get(
                "fill_rate_pct"
            )
        )
    )

    expired_rate = (
        _finite(
            execution_analysis.get(
                "expired_unfilled_rate_pct"
            )
        )
    )

    if expired_rate >= 50.0:
        add(
            2,
            "ENTRY_EXECUTION_BOTTLENECK",
            "HIGH",
            (
                "超过一半 ACTIONABLE execution attempts "
                "最终没有成交，当前主要漏斗之一位于 Entry execution。"
            ),
            {
                "fill_rate_pct": (
                    fill_rate
                ),
                "expired_unfilled_rate_pct": (
                    expired_rate
                ),
                "near_touch_pct_of_expired": (
                    execution_analysis.get(
                        "near_touch_pct_of_expired"
                    )
                ),
                "missed_then_price_moved_1r_pct": (
                    execution_analysis.get(
                        "missed_then_price_moved_1r_pct"
                    )
                ),
            },
            (
                "先分析未成交订单距 entry 的 missed_r，"
                "区分“entry 太深”与“机会本来就没回踩”；"
                "不要直接提高信号数量。"
            ),
        )

    average_r = (
        _finite(
            overall_performance.get(
                "average_r"
            )
        )
    )

    profit_factor = (
        overall_performance.get(
            "profit_factor"
        )
    )

    if (
        average_r <= 0
        or (
            profit_factor is not None
            and _finite(
                profit_factor
            )
            < 1.0
        )
    ):
        add(
            3,
            "BASELINE_NOT_YET_PROFITABLE",
            "HIGH",
            (
                "当前新架构已经产生足够多的独立机会，"
                "但成交样本仍未形成正期望。"
            ),
            {
                "trades": (
                    overall_performance.get(
                        "trades"
                    )
                ),
                "win_rate_pct": (
                    overall_performance.get(
                        "win_rate_pct"
                    )
                ),
                "profit_factor": (
                    profit_factor
                ),
                "total_r": (
                    overall_performance.get(
                        "total_r"
                    )
                ),
                "average_r": (
                    average_r
                ),
            },
            (
                "先分解 Playbook、Entry、MFE/MAE 和 target capture，"
                "不要立即调全局阈值。"
            ),
        )

    average_mfe = (
        _optional_finite(
            overall_performance.get(
                "average_mfe_r"
            )
        )
    )

    if (
        average_mfe is not None
        and average_mfe >= 1.5
        and average_r <= 0
    ):
        add(
            4,
            "HIGH_MFE_LOW_REALIZED_RETURN",
            "HIGH",
            (
                "成交后曾出现较大的有利 excursion，"
                "但最终 realized R 接近或低于 0。"
                "这可能是 exit/target capture 问题，"
                "也可能是 MFE 统计语义包含退出后的 bar path。"
            ),
            {
                "average_mfe_r": (
                    average_mfe
                ),
                "average_r": (
                    average_r
                ),
                "high_mfe_but_realized_lt_0_5r_pct": (
                    excursion_analysis.get(
                        "high_mfe_but_realized_lt_0_5r_pct"
                    )
                ),
                "stopped_with_mfe_ge_1r_pct": (
                    excursion_analysis.get(
                        "stopped_with_mfe_ge_1r_pct"
                    )
                ),
            },
            (
                "优先核对 evaluator 对 exit bar 的 MFE/MAE 统计边界；"
                "若统计正确，再研究 target/exit management。"
            ),
        )

    average_mae = (
        _optional_finite(
            overall_performance.get(
                "average_mae_r"
            )
        )
    )

    high_mae_pct = (
        _finite(
            excursion_analysis.get(
                "all_trades_mae_above_threshold_pct"
            )
        )
    )

    if (
        (
            average_mae is not None
            and average_mae > 1.20
        )
        or high_mae_pct >= 25.0
    ):
        add(
            5,
            "MFE_MAE_SEMANTICS_REQUIRE_VALIDATION",
            "HIGH",
            (
                "MAE 明显经常超过初始 1R stop distance。"
                "在 stop 应及时终止持仓的模型里，"
                "需要确认 excursion 是否统计了 exit bar "
                "中止损触发之后的价格路径。"
            ),
            {
                "average_mae_r": (
                    average_mae
                ),
                "mae_above_threshold_pct": (
                    high_mae_pct
                ),
                "same_bar_ambiguous_pct": (
                    excursion_analysis.get(
                        "same_bar_ambiguous_pct"
                    )
                ),
            },
            (
                "下一步使用原始 1H bars 对 20 笔 filled trades "
                "重新计算 fill→exit 范围内的 causal MFE/MAE。"
            ),
        )

    actionable_rate = (
        _finite(
            candidate_analysis.get(
                "actionable_candidate_rate_pct"
            )
        )
    )

    if (
        candidate_analysis.get(
            "unique_candidates",
            0
        )
        >= 100
        and candidate_analysis.get(
            "candidates_ever_actionable",
            0
        )
        >= 20
    ):
        add(
            6,
            "OLD_SIGNAL_STARVATION_RESOLVED",
            "INFO",
            (
                "旧架构的极端 signal starvation 已经消失。"
                "当前不应再以“增加 setup 数量”为首要目标。"
            ),
            {
                "unique_candidates": (
                    candidate_analysis.get(
                        "unique_candidates"
                    )
                ),
                "candidates_ever_actionable": (
                    candidate_analysis.get(
                        "candidates_ever_actionable"
                    )
                ),
                "actionable_candidate_rate_pct": (
                    actionable_rate
                ),
            },
            (
                "后续优化应集中在质量、执行和收益捕获，"
                "而不是继续放宽结构检测。"
            ),
        )

    diagnoses.sort(
        key=lambda item: (
            item[
                "priority"
            ],
            item[
                "code"
            ],
        )
    )

    return diagnoses


# ============================================================================
# Console rendering
# ============================================================================


def print_basic_table(
    title: str,
    rows: list[
        tuple[
            str,
            Any,
        ]
    ],
) -> None:
    if (
        console is None
        or Table is None
    ):
        _print(
            f"\n{title}"
        )

        for (
            key,
            value,
        ) in rows:
            _print(
                f"{key}: {value}"
            )

        return

    table = Table(
        title=(
            title
        )
    )

    table.add_column(
        "指标"
    )

    table.add_column(
        "数值",
        justify="right",
    )

    for (
        key,
        value,
    ) in rows:
        table.add_row(
            str(
                key
            ),
            str(
                value
            ),
        )

    console.print(
        table
    )


def render_report(
    diagnostic: Mapping[str, Any],
) -> None:
    source = (
        diagnostic[
            "source_summary"
        ]
    )

    candidate = (
        diagnostic[
            "candidate_analysis"
        ]
    )

    execution = (
        diagnostic[
            "entry_execution"
        ]
    )

    performance = (
        diagnostic[
            "overall_performance"
        ]
    )

    excursion = (
        diagnostic[
            "excursion_analysis"
        ]
    )

    contract = (
        diagnostic[
            "contract_analysis"
        ]
    )

    _print(
        "\n[bold cyan]"
        "Swing Backtest Diagnostic"
        "[/bold cyan]"
        if console is not None
        else "\nSwing Backtest Diagnostic"
    )

    print_basic_table(
        "Baseline",
        [
            (
                "Scanned Decisions",
                source.get(
                    "scanned_decisions"
                ),
            ),
            (
                "Unique Candidates",
                candidate.get(
                    "unique_candidates"
                ),
            ),
            (
                "Ever Actionable Candidates",
                candidate.get(
                    "candidates_ever_actionable"
                ),
            ),
            (
                "Execution Attempts",
                execution.get(
                    "execution_attempts"
                ),
            ),
            (
                "Filled",
                execution.get(
                    "filled_attempts"
                ),
            ),
            (
                "Fill Rate",
                (
                    f"{execution.get('fill_rate_pct', 0):.2f}%"
                ),
            ),
            (
                "Expired Unfilled",
                execution.get(
                    "expired_unfilled"
                ),
            ),
            (
                "Trades",
                performance.get(
                    "trades"
                ),
            ),
            (
                "Win Rate",
                (
                    f"{performance.get('win_rate_pct', 0):.2f}%"
                ),
            ),
            (
                "Profit Factor",
                performance.get(
                    "profit_factor"
                ),
            ),
            (
                "Total R",
                performance.get(
                    "total_r"
                ),
            ),
            (
                "Average R",
                performance.get(
                    "average_r"
                ),
            ),
        ],
    )

    print_basic_table(
        "Excursion",
        [
            (
                "Average MFE R",
                performance.get(
                    "average_mfe_r"
                ),
            ),
            (
                "Average MAE R",
                performance.get(
                    "average_mae_r"
                ),
            ),
            (
                "Stopped after MFE >= 1R",
                (
                    f"{excursion.get('stopped_with_mfe_ge_1r_count', 0)} "
                    f"({excursion.get('stopped_with_mfe_ge_1r_pct', 0):.2f}%)"
                ),
            ),
            (
                "Stopped after MFE >= 2R",
                (
                    f"{excursion.get('stopped_with_mfe_ge_2r_count', 0)} "
                    f"({excursion.get('stopped_with_mfe_ge_2r_pct', 0):.2f}%)"
                ),
            ),
            (
                "High MFE / Realized <0.5R",
                (
                    f"{excursion.get('high_mfe_but_realized_lt_0_5r_count', 0)} "
                    f"({excursion.get('high_mfe_but_realized_lt_0_5r_pct', 0):.2f}%)"
                ),
            ),
            (
                "MAE Above Diagnostic Threshold",
                (
                    f"{excursion.get('all_trades_mae_above_threshold_count', 0)} "
                    f"({excursion.get('all_trades_mae_above_threshold_pct', 0):.2f}%)"
                ),
            ),
            (
                "Same-bar Ambiguous",
                excursion.get(
                    "same_bar_ambiguous_count"
                ),
            ),
        ],
    )

    print_basic_table(
        "Execution Contract",
        [
            (
                "PASS",
                contract.get(
                    "passes"
                ),
            ),
            (
                "Unique Execution Candidates",
                contract.get(
                    "unique_execution_candidate_count"
                ),
            ),
            (
                "Duplicate Execution Candidates",
                contract.get(
                    "duplicate_execution_candidate_count"
                ),
            ),
            (
                "Violations",
                contract.get(
                    "violation_counts"
                ),
            ),
        ],
    )

    _print(
        "\n[bold yellow]Automatic Diagnosis[/bold yellow]"
        if console is not None
        else "\nAutomatic Diagnosis"
    )

    for item in diagnostic[
        "diagnosis"
    ]:
        _print(
            (
                f"[{item['severity']}] "
                f"{item['code']}\n"
                f"  {item['conclusion']}\n"
                f"  Evidence: {item['evidence']}\n"
                f"  Next: {item['next_action']}\n"
            )
        )


# ============================================================================
# Main diagnostic
# ============================================================================


def diagnose(
    report: Mapping[str, Any],
    *,
    near_touch_r: float,
    high_mfe_r: float,
    high_mae_r: float,
) -> dict[str, Any]:
    registry = [
        item
        for item
        in report.get(
            "candidate_registry",
            []
        )
        if isinstance(
            item,
            Mapping,
        )
    ]

    executions = [
        item
        for item
        in report.get(
            "execution_records",
            []
        )
        if isinstance(
            item,
            Mapping,
        )
    ]

    summary = (
        report.get(
            "summary"
        )
    )

    if not isinstance(
        summary,
        Mapping,
    ):
        summary = {}

    candidate_analysis = (
        analyze_candidates(
            registry
        )
    )

    entry_execution = (
        analyze_entry_execution(
            executions,
            near_touch_r=(
                near_touch_r
            ),
        )
    )

    completed = [
        row
        for row
        in executions
        if is_completed(
            row
        )
    ]

    overall_performance = (
        trade_performance(
            completed
        )
    )

    excursion_analysis = (
        analyze_excursions(
            executions,
            high_mfe_r=(
                high_mfe_r
            ),
            high_mae_r=(
                high_mae_r
            ),
        )
    )

    contract_analysis = (
        analyze_execution_contract(
            executions
        )
    )

    by_playbook = (
        group_attempts(
            executions,
            playbook_of,
        )
    )

    by_direction = (
        group_attempts(
            executions,
            action_of,
        )
    )

    by_evidence = (
        group_attempts(
            executions,
            evidence_bucket,
        )
    )

    by_net_rr = (
        group_attempts(
            executions,
            net_rr_bucket,
        )
    )

    diagnosis = (
        build_diagnosis(
            report=(
                report
            ),
            candidate_analysis=(
                candidate_analysis
            ),
            execution_analysis=(
                entry_execution
            ),
            excursion_analysis=(
                excursion_analysis
            ),
            contract_analysis=(
                contract_analysis
            ),
            overall_performance=(
                overall_performance
            ),
        )
    )

    # Compact section specifically designed to paste into ChatGPT.
    share_with_assistant = {
        "baseline": {
            "scanned_decisions": (
                summary.get(
                    "scanned_decisions"
                )
            ),
            "recommendation_state_counts": (
                summary.get(
                    "recommendation_state_counts"
                )
            ),
            "unique_candidates": (
                candidate_analysis.get(
                    "unique_candidates"
                )
            ),
            "unique_actionable_candidates": (
                candidate_analysis.get(
                    "candidates_ever_actionable"
                )
            ),
            "execution_attempts": (
                entry_execution.get(
                    "execution_attempts"
                )
            ),
            "fill_rate_pct": (
                entry_execution.get(
                    "fill_rate_pct"
                )
            ),
            "expired_unfilled": (
                entry_execution.get(
                    "expired_unfilled"
                )
            ),
        },
        "performance": (
            overall_performance
        ),
        "entry_execution": {
            "expired_unfilled_rate_pct": (
                entry_execution.get(
                    "expired_unfilled_rate_pct"
                )
            ),
            "missed_entry_r": (
                entry_execution.get(
                    "missed_entry_r"
                )
            ),
            "near_touch_pct_of_expired": (
                entry_execution.get(
                    "near_touch_pct_of_expired"
                )
            ),
            "missed_then_price_moved_1r_pct": (
                entry_execution.get(
                    "missed_then_price_moved_1r_pct"
                )
            ),
            "missed_then_price_moved_2r_pct": (
                entry_execution.get(
                    "missed_then_price_moved_2r_pct"
                )
            ),
        },
        "excursion": {
            key: value
            for (
                key,
                value,
            ) in excursion_analysis.items()
            if key
            not in {
                "examples",
            }
        },
        "contract": (
            contract_analysis
        ),
        "by_playbook": (
            by_playbook
        ),
        "by_evidence": (
            by_evidence
        ),
        "by_net_rr": (
            by_net_rr
        ),
        "diagnosis": (
            diagnosis
        ),
    }

    return {
        "architecture": (
            report.get(
                "architecture"
            )
        ),
        "parameters": (
            report.get(
                "parameters"
            )
        ),
        "source_summary": dict(
            summary
        ),
        "candidate_analysis": (
            candidate_analysis
        ),
        "entry_execution": (
            entry_execution
        ),
        "overall_performance": (
            overall_performance
        ),
        "excursion_analysis": (
            excursion_analysis
        ),
        "contract_analysis": (
            contract_analysis
        ),
        "by_playbook": (
            by_playbook
        ),
        "by_direction": (
            by_direction
        ),
        "by_evidence_bucket": (
            by_evidence
        ),
        "by_net_rr_bucket": (
            by_net_rr
        ),
        "diagnosis": (
            diagnosis
        ),
        "share_with_assistant": (
            share_with_assistant
        ),
    }


# ============================================================================
# CLI
# ============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose unified Swing backtest report"
        )
    )

    parser.add_argument(
        "--report",
        default=str(
            DEFAULT_REPORT
        ),
        help=(
            "Backtest report JSON path"
        ),
    )

    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Diagnostic JSON output path"
        ),
    )

    parser.add_argument(
        "--near-touch-r",
        type=float,
        default=0.25,
        help=(
            "Diagnostic threshold for an expired "
            "entry that nearly touched the planned entry"
        ),
    )

    parser.add_argument(
        "--high-mfe-r",
        type=float,
        default=2.0,
        help=(
            "Diagnostic high-MFE threshold"
        ),
    )

    parser.add_argument(
        "--high-mae-r",
        type=float,
        default=1.25,
        help=(
            "Diagnostic suspicious-MAE threshold"
        ),
    )

    parser.add_argument(
        "--no-save",
        action="store_true",
        help=(
            "Do not write diagnostic JSON"
        ),
    )

    return (
        parser.parse_args()
    )


def main() -> None:
    args = (
        parse_args()
    )

    report_path = Path(
        args.report
    )

    report = (
        load_report(
            report_path
        )
    )

    diagnostic = diagnose(
        report,
        near_touch_r=max(
            float(
                args.near_touch_r
            ),
            0.0,
        ),
        high_mfe_r=max(
            float(
                args.high_mfe_r
            ),
            0.0,
        ),
        high_mae_r=max(
            float(
                args.high_mae_r
            ),
            0.0,
        ),
    )

    render_report(
        diagnostic
    )

    if args.no_save:
        return

    if args.output:
        output = Path(
            args.output
        )
    else:
        output = (
            report_path.with_name(
                (
                    f"{report_path.stem}"
                    "_diagnostic.json"
                )
            )
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = (
        output.with_suffix(
            output.suffix
            + ".tmp"
        )
    )

    temporary.write_text(
        json.dumps(
            _json_ready(
                diagnostic
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary.replace(
        output
    )

    _print(
        f"\nDiagnostic saved: {output}"
    )

    _print(
        "\n下一步只需要把 diagnostic JSON 中的 "
        "`share_with_assistant` 段贴出来即可，"
        "不需要上传完整 1.8MB 回测报告。"
    )


if __name__ == "__main__":
    main()