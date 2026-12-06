# scripts/analyze_backtest.py

"""Analyze unified Swing backtest reports.

目标输入：

    scripts/backtest_swing.py
        ↓
    RecommendationEngine
        ↓
    RecommendationResult
        ↓
    SwingTradeEvaluator
        ↓
    swing_backtest_report.json
        ↓
    analyze_backtest.py

本脚本只做结果统计。

严格禁止：

- 调用 Screener；
- 调用 Scorer；
- 调用 Planner；
- 调用 RecommendationEngine；
- 调用 Evaluator；
- 重建 TradePlan；
- 重算 Entry / Stop / Target；
- 根据结果重新判断 ACTIONABLE；
- 根据盈亏修改策略参数；
- 依赖旧 plan cache；
- 依赖 structure_event_id；
- 依赖 signal_state；
- 依赖 deterministic_trade_setup。

核心分析维度：

Recommendation 层：
    NO_TRADE
    WATCH
    ACTIONABLE

Candidate 层：
    stage
    playbook
    evidence score

Planner 层：
    gross RR
    net RR

Execution 层：
    TARGET_HIT
    STOPPED_OUT
    HOLD_TIMEOUT
    EXPIRED_UNFILLED
    STRUCTURE_INVALIDATED_UNFILLED
    DATA_TRUNCATED
    INVALID_DATA
    INVALID_PLAN

绩效层：
    win rate
    profit factor
    total R
    expectancy R
    max drawdown R
    USD PnL
    MFE / MAE

该脚本不会进行参数优化。
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional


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


DEFAULT_REPORT = Path(
    "cache/swing_backtest_report.json"
)


FILLED_EXECUTION_STATUSES = {
    "TARGET_HIT",
    "STOPPED_OUT",
    "HOLD_TIMEOUT",
}


NON_FILLED_EXECUTION_STATUSES = {
    "EXPIRED_UNFILLED",
    "STRUCTURE_INVALIDATED_UNFILLED",
    "DATA_TRUNCATED",
    "INVALID_DATA",
    "INVALID_PLAN",
    "EVALUATION_ERROR",
}


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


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


def _text(
    value: Any,
    default: str = "",
) -> str:
    result = str(
        value
        if value is not None
        else default
    ).strip()

    return result


def _upper(
    value: Any,
    default: str = "",
) -> str:
    return _text(
        value,
        default,
    ).upper()


def _dict(
    value: Any,
) -> dict[str, Any]:
    return (
        dict(
            value
        )
        if isinstance(
            value,
            Mapping,
        )
        else {}
    )


def _first(
    row: Mapping[str, Any],
    *keys: str,
    default: Any = None,
) -> Any:
    for key in keys:
        if key not in row:
            continue

        value = row.get(
            key
        )

        if value is not None:
            return value

    return default


# ---------------------------------------------------------------------------
# Report loading
# ---------------------------------------------------------------------------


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
            f"无法读取回测报告 {path}: {exc}"
        ) from exc

    if not isinstance(
        payload,
        dict,
    ):
        raise SystemExit(
            "回测报告根节点必须是 JSON object"
        )

    records = payload.get(
        "records"
    )

    if not isinstance(
        records,
        list,
    ):
        raise SystemExit(
            "回测报告必须包含 records 数组"
        )

    invalid = [
        index
        for (
            index,
            row,
        ) in enumerate(
            records
        )
        if not isinstance(
            row,
            dict,
        )
    ]

    if invalid:
        raise SystemExit(
            "records 中存在非 object 项，"
            f"首个索引: {invalid[0]}"
        )

    return payload


# ---------------------------------------------------------------------------
# Unified report adapters
# ---------------------------------------------------------------------------


def recommendation_state(
    row: Mapping[str, Any],
) -> str:
    return _upper(
        _first(
            row,
            "recommendation_state",
            "state",
            default="UNKNOWN",
        ),
        "UNKNOWN",
    )


def execution_status(
    row: Mapping[str, Any],
) -> str:
    return _upper(
        _first(
            row,
            "execution_status",
            "status",
            default="NO_EXECUTION",
        ),
        "NO_EXECUTION",
    )


def candidate_id(
    row: Mapping[str, Any],
) -> str:
    return _text(
        _first(
            row,
            "candidate_id",
            default="",
        )
    )


def candidate_stage(
    row: Mapping[str, Any],
) -> str:
    return _upper(
        _first(
            row,
            "candidate_stage",
            "stage",
            default="NONE",
        ),
        "NONE",
    )


def playbook(
    row: Mapping[str, Any],
) -> str:
    return _upper(
        _first(
            row,
            "playbook",
            "candidate_playbook",
            default="NONE",
        ),
        "NONE",
    )


def direction(
    row: Mapping[str, Any],
) -> str:
    return _upper(
        _first(
            row,
            "action",
            "direction",
            default="WAIT",
        ),
        "WAIT",
    )


def evidence_score(
    row: Mapping[str, Any],
) -> Optional[float]:
    return _optional_finite(
        _first(
            row,
            "evidence_score",
            "candidate_evidence_score",
        )
    )


def net_rr(
    row: Mapping[str, Any],
) -> Optional[float]:
    return _optional_finite(
        _first(
            row,
            "net_rr",
            "plan_net_rr",
        )
    )


def gross_rr(
    row: Mapping[str, Any],
) -> Optional[float]:
    return _optional_finite(
        _first(
            row,
            "gross_rr",
            "plan_gross_rr",
        )
    )


def decision_time(
    row: Mapping[str, Any],
) -> str:
    return _text(
        _first(
            row,
            "decision_time",
            "time",
            "generated_at",
            default="",
        )
    )


def reason_codes(
    row: Mapping[str, Any],
) -> list[str]:
    value = _first(
        row,
        "reason_codes",
        "reasons",
        default=[],
    )

    if isinstance(
        value,
        str,
    ):
        return [
            value
        ] if value else []

    if isinstance(
        value,
        (
            list,
            tuple,
            set,
        ),
    ):
        return [
            _text(
                item
            )
            for item
            in value
            if _text(
                item
            )
        ]

    return []


# ---------------------------------------------------------------------------
# Execution classification
# ---------------------------------------------------------------------------


def is_filled_execution(
    row: Mapping[str, Any],
) -> bool:
    status = (
        execution_status(
            row
        )
    )

    if status in FILLED_EXECUTION_STATUSES:
        return True

    if status in NON_FILLED_EXECUTION_STATUSES:
        return False

    # Defensive fallback:
    #
    # fill_time / fill_price exists => order was filled.
    #
    # This is still result analysis,
    # not strategy inference.
    return (
        _first(
            row,
            "fill_time",
        )
        is not None
        or _optional_finite(
            _first(
                row,
                "fill_price",
            )
        )
        is not None
    )


def filled_records(
    records: Iterable[
        Mapping[str, Any]
    ],
) -> list[dict[str, Any]]:
    return [
        dict(
            row
        )
        for row
        in records
        if is_filled_execution(
            row
        )
    ]


def actionable_records(
    records: Iterable[
        Mapping[str, Any]
    ],
) -> list[dict[str, Any]]:
    return [
        dict(
            row
        )
        for row
        in records
        if (
            recommendation_state(
                row
            )
            == "ACTIONABLE"
        )
    ]


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------


def year_of(
    row: Mapping[str, Any],
) -> str:
    value = (
        decision_time(
            row
        )
    )

    if (
        len(
            value
        )
        >= 4
        and value[:4].isdigit()
    ):
        return value[:4]

    return "UNKNOWN"


def filter_years(
    rows: Iterable[
        Mapping[str, Any]
    ],
    *,
    from_year: Optional[int],
    to_year: Optional[int],
) -> list[dict[str, Any]]:
    result: list[
        dict[str, Any]
    ] = []

    for row in rows:
        year_text = (
            year_of(
                row
            )
        )

        if not year_text.isdigit():
            continue

        year = int(
            year_text
        )

        if (
            from_year is not None
            and year < from_year
        ):
            continue

        if (
            to_year is not None
            and year > to_year
        ):
            continue

        result.append(
            dict(
                row
            )
        )

    return result


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def max_drawdown(
    values: Iterable[float],
) -> float:
    equity = 0.0
    peak = 0.0
    worst = 0.0

    for value in values:
        equity += _finite(
            value
        )

        peak = max(
            peak,
            equity,
        )

        worst = min(
            worst,
            equity - peak,
        )

    return worst


def profit_factor(
    values: Iterable[float],
) -> Optional[float]:
    values = list(
        values
    )

    gross_profit = sum(
        value
        for value
        in values
        if value > 0
    )

    gross_loss = abs(
        sum(
            value
            for value
            in values
            if value < 0
        )
    )

    if gross_loss <= 0:
        if gross_profit > 0:
            return None

        return 0.0

    return (
        gross_profit
        / gross_loss
    )


def trade_stats(
    rows: Iterable[
        Mapping[str, Any]
    ],
) -> dict[str, Any]:
    records = [
        dict(
            row
        )
        for row
        in rows
    ]

    r_values = [
        _finite(
            row.get(
                "r_multiple",
                0.0,
            )
        )
        for row
        in records
    ]

    pnl_values = [
        _finite(
            row.get(
                "pnl_usd",
                0.0,
            )
        )
        for row
        in records
    ]

    mfe_values = [
        value
        for value
        in (
            _optional_finite(
                row.get(
                    "mfe_r"
                )
            )
            for row
            in records
        )
        if value is not None
    ]

    mae_values = [
        value
        for value
        in (
            _optional_finite(
                row.get(
                    "mae_r"
                )
            )
            for row
            in records
        )
        if value is not None
    ]

    wins = [
        value
        for value
        in r_values
        if value > 0
    ]

    losses = [
        value
        for value
        in r_values
        if value < 0
    ]

    breakevens = [
        value
        for value
        in r_values
        if abs(
            value
        )
        <= 1e-12
    ]

    count = len(
        r_values
    )

    pf = profit_factor(
        r_values
    )

    return {
        "trades": (
            count
        ),
        "wins": len(
            wins
        ),
        "losses": len(
            losses
        ),
        "breakevens": len(
            breakevens
        ),
        "win_rate_pct": round(
            (
                len(
                    wins
                )
                / count
                * 100.0
            )
            if count
            else 0.0,
            4,
        ),
        "profit_factor": (
            round(
                pf,
                6,
            )
            if pf is not None
            else None
        ),
        "total_r": round(
            sum(
                r_values
            ),
            6,
        ),
        "average_r": round(
            (
                sum(
                    r_values
                )
                / count
            )
            if count
            else 0.0,
            6,
        ),
        "max_drawdown_r": round(
            max_drawdown(
                r_values
            ),
            6,
        ),
        "total_pnl_usd": round(
            sum(
                pnl_values
            ),
            2,
        ),
        "average_pnl_usd": round(
            (
                sum(
                    pnl_values
                )
                / count
            )
            if count
            else 0.0,
            2,
        ),
        "average_mfe_r": round(
            (
                sum(
                    mfe_values
                )
                / len(
                    mfe_values
                )
            )
            if mfe_values
            else 0.0,
            6,
        ),
        "average_mae_r": round(
            (
                sum(
                    mae_values
                )
                / len(
                    mae_values
                )
            )
            if mae_values
            else 0.0,
            6,
        ),
    }


def bootstrap_mean_r_ci(
    rows: Iterable[
        Mapping[str, Any]
    ],
    *,
    iterations: int = 3000,
    seed: int = 20261007,
) -> dict[str, Optional[float]]:
    values = [
        _finite(
            row.get(
                "r_multiple",
                0.0,
            )
        )
        for row
        in rows
    ]

    if len(
        values
    ) < 2:
        return {
            "lower_2_5_pct": None,
            "median": None,
            "upper_97_5_pct": None,
        }

    iterations = max(
        int(
            iterations
        ),
        100,
    )

    rng = random.Random(
        seed
    )

    means: list[
        float
    ] = []

    size = len(
        values
    )

    for _ in range(
        iterations
    ):
        sample = [
            values[
                rng.randrange(
                    size
                )
            ]
            for _ in range(
                size
            )
        ]

        means.append(
            sum(
                sample
            )
            / size
        )

    means.sort()

    def percentile(
        probability: float,
    ) -> float:
        index = int(
            round(
                (
                    len(
                        means
                    )
                    - 1
                )
                * probability
            )
        )

        index = min(
            max(
                index,
                0,
            ),
            len(
                means
            )
            - 1,
        )

        return means[
            index
        ]

    return {
        "lower_2_5_pct": round(
            percentile(
                0.025
            ),
            6,
        ),
        "median": round(
            percentile(
                0.50
            ),
            6,
        ),
        "upper_97_5_pct": round(
            percentile(
                0.975
            ),
            6,
        ),
    }


# ---------------------------------------------------------------------------
# Recommendation funnel
# ---------------------------------------------------------------------------


def recommendation_summary(
    rows: Iterable[
        Mapping[str, Any]
    ],
) -> dict[str, Any]:
    records = list(
        rows
    )

    states = Counter(
        recommendation_state(
            row
        )
        for row
        in records
    )

    stages = Counter(
        candidate_stage(
            row
        )
        for row
        in records
        if (
            candidate_stage(
                row
            )
            != "NONE"
        )
    )

    playbooks = Counter(
        playbook(
            row
        )
        for row
        in records
        if (
            playbook(
                row
            )
            != "NONE"
        )
    )

    reasons: Counter[str] = (
        Counter()
    )

    for row in records:
        reasons.update(
            reason_codes(
                row
            )
        )

    candidate_ids = {
        candidate_id(
            row
        )
        for row
        in records
        if candidate_id(
            row
        )
    }

    actionable = sum(
        1
        for row
        in records
        if (
            recommendation_state(
                row
            )
            == "ACTIONABLE"
        )
    )

    executed = sum(
        1
        for row
        in records
        if is_filled_execution(
            row
        )
    )

    return {
        "observation_count": len(
            records
        ),
        "state_counts": dict(
            states
        ),
        "candidate_stage_counts": dict(
            stages
        ),
        "playbook_counts": dict(
            playbooks
        ),
        "reason_counts": dict(
            reasons.most_common()
        ),
        "unique_candidate_count": len(
            candidate_ids
        ),
        "actionable_count": (
            actionable
        ),
        "filled_execution_count": (
            executed
        ),
        "actionable_to_filled_pct": round(
            (
                executed
                / actionable
                * 100.0
            )
            if actionable
            else 0.0,
            4,
        ),
    }


def planner_summary(
    rows: Iterable[
        Mapping[str, Any]
    ],
) -> dict[str, Any]:
    evidence_values: list[
        float
    ] = []

    net_rr_values: list[
        float
    ] = []

    gross_rr_values: list[
        float
    ] = []

    for row in rows:
        evidence = (
            evidence_score(
                row
            )
        )

        if evidence is not None:
            evidence_values.append(
                evidence
            )

        net_value = (
            net_rr(
                row
            )
        )

        if net_value is not None:
            net_rr_values.append(
                net_value
            )

        gross_value = (
            gross_rr(
                row
            )
        )

        if gross_value is not None:
            gross_rr_values.append(
                gross_value
            )

    def summarize(
        values: list[float],
    ) -> dict[str, Any]:
        if not values:
            return {
                "count": 0,
                "mean": None,
                "min": None,
                "max": None,
            }

        return {
            "count": len(
                values
            ),
            "mean": round(
                sum(
                    values
                )
                / len(
                    values
                ),
                6,
            ),
            "min": round(
                min(
                    values
                ),
                6,
            ),
            "max": round(
                max(
                    values
                ),
                6,
            ),
        }

    return {
        "evidence_score": summarize(
            evidence_values
        ),
        "gross_rr": summarize(
            gross_rr_values
        ),
        "net_rr": summarize(
            net_rr_values
        ),
    }


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------


def grouped_trade_stats(
    rows: Iterable[
        Mapping[str, Any]
    ],
    key_fn,
) -> dict[
    str,
    dict[str, Any],
]:
    groups: dict[
        str,
        list[
            dict[str, Any]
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
            dict(
                row
            )
        )

    return {
        key: trade_stats(
            group
        )
        for (
            key,
            group,
        ) in sorted(
            groups.items()
        )
    }


# ---------------------------------------------------------------------------
# Console tables
# ---------------------------------------------------------------------------


def print_trade_table(
    title: str,
    grouped: Mapping[
        str,
        Mapping[str, Any],
    ],
) -> None:
    if not grouped:
        return

    if (
        console is None
        or Table is None
    ):
        _print(
            f"\n{title}"
        )

        for (
            key,
            stats,
        ) in grouped.items():
            _print(
                f"{key}: {stats}"
            )

        return

    table = Table(
        title=(
            title
        ),
        show_header=True,
    )

    for column in (
        "分组",
        "成交",
        "胜率",
        "PF",
        "平均R",
        "累计R",
        "最大回撤R",
        "累计USD",
    ):
        table.add_column(
            column
        )

    for (
        key,
        item,
    ) in grouped.items():
        pf = item[
            "profit_factor"
        ]

        pf_text = (
            "∞"
            if pf is None
            and item[
                "wins"
            ]
            > 0
            else (
                "N/A"
                if pf is None
                else f"{pf:.2f}"
            )
        )

        table.add_row(
            key,
            str(
                item[
                    "trades"
                ]
            ),
            (
                f"{item['win_rate_pct']:.1f}%"
            ),
            pf_text,
            (
                f"{item['average_r']:+.3f}"
            ),
            (
                f"{item['total_r']:+.2f}"
            ),
            (
                f"{item['max_drawdown_r']:+.2f}"
            ),
            (
                f"${item['total_pnl_usd']:+,.2f}"
            ),
        )

    console.print(
        table
    )


def print_counter_table(
    title: str,
    values: Mapping[
        str,
        int,
    ],
) -> None:
    if not values:
        return

    if (
        console is None
        or Table is None
    ):
        _print(
            f"\n{title}: "
            f"{dict(values)}"
        )

        return

    table = Table(
        title=(
            title
        )
    )

    table.add_column(
        "项目"
    )

    table.add_column(
        "数量",
        justify="right",
    )

    for (
        key,
        value,
    ) in sorted(
        values.items(),
        key=lambda item: (
            -item[1],
            item[0],
        ),
    ):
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


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------


def analyze(
    report: Mapping[
        str,
        Any,
    ],
    *,
    report_path: Path,
    from_year: Optional[int],
    to_year: Optional[int],
    bootstrap_iterations: int,
) -> dict[str, Any]:
    all_records = [
        dict(
            row
        )
        for row
        in report[
            "records"
        ]
    ]

    filtered_records = (
        filter_years(
            all_records,
            from_year=(
                from_year
            ),
            to_year=(
                to_year
            ),
        )
    )

    actionable = (
        actionable_records(
            filtered_records
        )
    )

    filled = (
        filled_records(
            filtered_records
        )
    )

    execution_counts = Counter(
        execution_status(
            row
        )
        for row
        in filtered_records
    )

    recommendation = (
        recommendation_summary(
            filtered_records
        )
    )

    planner = (
        planner_summary(
            filtered_records
        )
    )

    overall = (
        trade_stats(
            filled
        )
    )

    bootstrap = (
        bootstrap_mean_r_ci(
            filled,
            iterations=(
                bootstrap_iterations
            ),
        )
    )

    by_year = grouped_trade_stats(
        filled,
        year_of,
    )

    by_direction = (
        grouped_trade_stats(
            filled,
            direction,
        )
    )

    by_playbook = (
        grouped_trade_stats(
            filled,
            playbook,
        )
    )

    by_execution_status = (
        grouped_trade_stats(
            filled,
            execution_status,
        )
    )

    return {
        "report": str(
            report_path
        ),
        "source_parameters": _dict(
            report.get(
                "parameters"
            )
        ),
        "source_summary": _dict(
            report.get(
                "summary"
            )
        ),
        "filter": {
            "from_year": (
                from_year
            ),
            "to_year": (
                to_year
            ),
        },
        "record_counts": {
            "source_records": len(
                all_records
            ),
            "filtered_records": len(
                filtered_records
            ),
            "excluded_by_date": (
                len(
                    all_records
                )
                - len(
                    filtered_records
                )
            ),
            "actionable_records": len(
                actionable
            ),
            "filled_trades": len(
                filled
            ),
        },
        "recommendation": (
            recommendation
        ),
        "planner_distribution": (
            planner
        ),
        "execution_status_counts": dict(
            execution_counts
        ),
        "performance": {
            "overall": (
                overall
            ),
            "bootstrap_mean_r_95_ci": (
                bootstrap
            ),
            "by_year": (
                by_year
            ),
            "by_direction": (
                by_direction
            ),
            "by_playbook": (
                by_playbook
            ),
            "by_execution_status": (
                by_execution_status
            ),
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze unified Swing backtest "
            "Recommendation and execution results"
        )
    )

    parser.add_argument(
        "--report",
        default=str(
            DEFAULT_REPORT
        ),
        help=(
            "Swing backtest report JSON path"
        ),
    )

    parser.add_argument(
        "--from-year",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--to-year",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=3000,
    )

    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Analysis JSON output path"
        ),
    )

    return (
        parser.parse_args()
    )


def main() -> None:
    args = (
        parse_args()
    )

    if (
        args.from_year
        is not None
        and args.to_year
        is not None
        and args.from_year
        > args.to_year
    ):
        raise SystemExit(
            "--from-year 不能大于 --to-year"
        )

    report_path = Path(
        args.report
    )

    report = (
        load_report(
            report_path
        )
    )

    result = analyze(
        report,
        report_path=(
            report_path
        ),
        from_year=(
            args.from_year
        ),
        to_year=(
            args.to_year
        ),
        bootstrap_iterations=(
            args.bootstrap_iterations
        ),
    )

    recommendation = (
        result[
            "recommendation"
        ]
    )

    performance = (
        result[
            "performance"
        ]
    )

    _print(
        "[Swing Unified Backtest Analysis]"
    )

    _print(
        f"Report: {report_path}"
    )

    _print(
        "Records: "
        f"{result['record_counts']}"
    )

    print_counter_table(
        "Recommendation State",
        recommendation[
            "state_counts"
        ],
    )

    print_counter_table(
        "Candidate Stage",
        recommendation[
            "candidate_stage_counts"
        ],
    )

    print_counter_table(
        "Playbook Distribution",
        recommendation[
            "playbook_counts"
        ],
    )

    print_counter_table(
        "Execution Status",
        result[
            "execution_status_counts"
        ],
    )

    print_counter_table(
        "Recommendation Reasons",
        recommendation[
            "reason_counts"
        ],
    )

    print_trade_table(
        "年度绩效",
        performance[
            "by_year"
        ],
    )

    print_trade_table(
        "方向绩效",
        performance[
            "by_direction"
        ],
    )

    print_trade_table(
        "Playbook 绩效",
        performance[
            "by_playbook"
        ],
    )

    _print()

    _print(
        "Overall Performance: "
        f"{performance['overall']}"
    )

    _print(
        "Bootstrap Mean R 95% CI: "
        f"{performance['bootstrap_mean_r_95_ci']}"
    )

    _print(
        "Planner Distribution: "
        f"{result['planner_distribution']}"
    )

    output_path = (
        Path(
            args.output
        )
        if args.output
        else report_path.with_name(
            (
                f"{report_path.stem}"
                "_analysis.json"
            )
        )
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = (
        output_path.with_suffix(
            output_path.suffix
            + ".tmp"
        )
    )

    temporary.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary.replace(
        output_path
    )

    _print(
        f"Analysis saved: {output_path}"
    )


if __name__ == "__main__":
    main()