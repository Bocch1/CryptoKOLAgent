# formatters/console.py

"""Pure console formatter for RecommendationResult.

职责：

RecommendationResult
    ↓
Console Representation

本模块只负责展示已经存在的数据。

严格禁止：

- 创建 Recommendation；
- 修改 Recommendation.state；
- 修改 Recommendation.action；
- 创建 Candidate；
- 修改 Candidate.stage；
- 计算 Evidence；
- 调用 Screener；
- 调用 Planner；
- 重新计算 Entry / Stop / Target；
- 重新计算 RR；
- 判断 WATCH / ACTIONABLE / NO_TRADE；
- 根据缺失字段生成交易参数；
- 调用 LLM。

Formatter 必须满足：

    input object == output decision source

即：

所有展示值必须直接来自 RecommendationResult
及其已经存在的 Candidate / TradePlan。

本模块不拥有任何交易决策权。
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Optional

from agent.schemas import (
    RecommendationResult,
    SwingCandidate,
    TradePlan,
)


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


def _optional_number(
    value: Any,
) -> str:
    if value is None:
        return "N/A"

    try:
        number = float(
            value
        )
    except (
        TypeError,
        ValueError,
        OverflowError,
    ):
        return str(
            value
        )

    if not math.isfinite(
        number
    ):
        return "N/A"

    return f"{number:g}"


def _percentage(
    value: Any,
) -> str:
    if value is None:
        return "N/A"

    number = _finite(
        value,
        float("nan"),
    )

    if not math.isfinite(
        number
    ):
        return "N/A"

    return (
        f"{number * 100.0:.3f}%"
    )


def _json(
    value: Any,
) -> str:
    if hasattr(
        value,
        "model_dump",
    ):
        value = (
            value.model_dump()
        )

    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        default=str,
    )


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


def _join(
    values: Any,
) -> str:
    if not values:
        return "-"

    return ", ".join(
        str(
            value
        )
        for value
        in values
    )


# ---------------------------------------------------------------------------
# Read-only payload adapters
# ---------------------------------------------------------------------------


def _request_rows(
    result: RecommendationResult,
) -> list[
    tuple[
        str,
        str,
    ]
]:
    request = (
        result.request
    )

    return [
        (
            "Symbol",
            str(
                request.symbol
            ),
        ),
        (
            "Strategy",
            str(
                request.strategy_style
            ),
        ),
        (
            "Market",
            str(
                request.market_type
            ),
        ),
        (
            "As Of",
            str(
                request.as_of
                or "-"
            ),
        ),
        (
            "Account Equity",
            (
                f"${_finite(request.account_equity):,.2f}"
            ),
        ),
        (
            "Refresh Data",
            str(
                bool(
                    request.refresh_data
                )
            ),
        ),
    ]


def _recommendation_rows(
    result: RecommendationResult,
) -> list[
    tuple[
        str,
        str,
    ]
]:
    return [
        (
            "State",
            str(
                result.state
            ),
        ),
        (
            "Action",
            str(
                result.action
            ),
        ),
        (
            "Generated At",
            str(
                result.generated_at
                or "-"
            ),
        ),
        (
            "Reason Codes",
            _join(
                result.reason_codes
            ),
        ),
        (
            "Message",
            str(
                result.message
                or "-"
            ),
        ),
    ]


def _candidate_rows(
    candidate: SwingCandidate,
) -> list[
    tuple[
        str,
        str,
    ]
]:
    evidence = (
        candidate.evidence
    )

    event_types = [
        event.event_type
        for event
        in candidate.events
    ]

    rows = [
        (
            "Candidate ID",
            str(
                candidate.candidate_id
            ),
        ),
        (
            "Direction",
            str(
                candidate.direction
            ),
        ),
        (
            "Playbook",
            str(
                candidate.playbook
            ),
        ),
        (
            "Stage",
            str(
                candidate.stage
            ),
        ),
        (
            "Created At",
            str(
                candidate.created_at
            ),
        ),
        (
            "Updated At",
            str(
                candidate.updated_at
            ),
        ),
        (
            "Expires At",
            str(
                candidate.expires_at
                or "-"
            ),
        ),
        (
            "Anchor",
            _optional_number(
                candidate.anchor_level
            ),
        ),
        (
            "Invalidation",
            _optional_number(
                candidate
                .invalidation_level
            ),
        ),
        (
            "Events",
            _join(
                event_types
            ),
        ),
        (
            "Candidate Reasons",
            _join(
                candidate.reason_codes
            ),
        ),
    ]

    if evidence is not None:
        rows.extend(
            [
                (
                    "Evidence Score",
                    (
                        f"{_finite(evidence.total_score):.3f}"
                    ),
                ),
                (
                    "Evidence Confidence",
                    (
                        f"{_finite(evidence.confidence):.3f}"
                    ),
                ),
                (
                    "Evidence Flags",
                    _join(
                        evidence.evidence
                    ),
                ),
                (
                    "Evidence Warnings",
                    _join(
                        evidence.warnings
                    ),
                ),
            ]
        )

        for (
            name,
            value,
        ) in (
            evidence.components
            .items()
        ):
            rows.append(
                (
                    (
                        "Evidence/"
                        f"{name}"
                    ),
                    (
                        f"{_finite(value):.3f}"
                    ),
                )
            )

    return rows


def _plan_rows(
    plan: TradePlan,
) -> list[
    tuple[
        str,
        str,
    ]
]:
    trade = (
        plan.plan
    )

    metrics = (
        plan.metrics
    )

    risk = (
        plan.risk_metrics
    )

    rows = [
        (
            "Candidate ID",
            str(
                plan.candidate_id
            ),
        ),
        (
            "Plan Version",
            str(
                plan.strategy_version
            ),
        ),
        (
            "Plan Timestamp",
            str(
                plan.timestamp
            ),
        ),
        (
            "Data As Of",
            str(
                plan.data_as_of
                or "-"
            ),
        ),
        (
            "Direction",
            str(
                trade.action
            ),
        ),
        (
            "Order Type",
            str(
                trade.order_type
            ),
        ),
        (
            "Entry Mode",
            str(
                trade.entry_mode
            ),
        ),
        (
            "Entry Zone",
            _join(
                trade.entry_zone
            ),
        ),
        (
            "Entry Target",
            _optional_number(
                trade.entry_target
            ),
        ),
        (
            "Stop Loss",
            _optional_number(
                trade.stop_loss
            ),
        ),
        (
            "Targets",
            _join(
                trade
                .take_profit_targets
            ),
        ),
        (
            "Gross RR",
            (
                f"{_finite(metrics.gross_rr):.3f}"
            ),
        ),
        (
            "Net RR",
            (
                f"{_finite(metrics.net_rr):.3f}"
            ),
        ),
        (
            "Initial Risk Distance",
            _optional_number(
                metrics
                .initial_risk_distance
            ),
        ),
        (
            "Target Distance",
            _optional_number(
                metrics
                .target_distance
            ),
        ),
        (
            "Stop ATR Multiple",
            (
                f"{_finite(metrics.stop_atr_multiple):.3f}"
            ),
        ),
        (
            "Target Space Score",
            (
                f"{_finite(metrics.target_space_score):.3f}"
            ),
        ),
        (
            "Estimated Cost",
            (
                f"${_finite(metrics.estimated_cost_usd):,.2f}"
            ),
        ),
        (
            "Invalidation Condition",
            str(
                trade
                .invalidation_condition
                or "-"
            ),
        ),
        (
            "Execution Source",
            str(
                trade.execution_source
            ),
        ),
        (
            "Margin Mode",
            str(
                trade.margin_mode
                or "-"
            ),
        ),
        (
            "Leverage",
            (
                (
                    f"{_finite(trade.leverage):g}x"
                )
                if trade.leverage
                is not None
                else "N/A"
            ),
        ),
    ]

    if risk is not None:
        rows.extend(
            [
                (
                    "Risk %",
                    _percentage(
                        risk.risk_pct
                    ),
                ),
                (
                    "Risk Budget",
                    (
                        f"${_finite(risk.risk_budget_usd):,.2f}"
                    ),
                ),
                (
                    "Actual Stop Risk",
                    (
                        f"${_finite(risk.actual_stop_risk_usd):,.2f}"
                    ),
                ),
                (
                    "Position Quantity",
                    _optional_number(
                        risk.position_quantity
                    ),
                ),
                (
                    "Notional",
                    (
                        f"${_finite(risk.notional_usd):,.2f}"
                    ),
                ),
                (
                    "Required Margin",
                    (
                        f"${_finite(risk.required_margin_usd):,.2f}"
                    ),
                ),
                (
                    "Selected Leverage",
                    (
                        f"{_finite(risk.selected_leverage):g}x"
                    ),
                ),
                (
                    "Max Safe Leverage",
                    (
                        f"{_finite(risk.max_safe_leverage):g}x"
                    ),
                ),
                (
                    "Liquidation Price",
                    _optional_number(
                        risk
                        .estimated_liquidation_price
                    ),
                ),
                (
                    "Liquidation Safe",
                    str(
                        bool(
                            risk
                            .is_liquidation_safe
                        )
                    ),
                ),
                (
                    "Risk Rejection",
                    str(
                        risk
                        .rejection_reason
                        or "-"
                    ),
                ),
            ]
        )

    return rows


def _market_rows(
    result: RecommendationResult,
) -> list[
    tuple[
        str,
        str,
    ]
]:
    snapshot = (
        result.market_snapshot
    )

    if snapshot is None:
        return []

    rows = [
        (
            "Data Status",
            str(
                snapshot.data_status
            ),
        ),
        (
            "Market As Of",
            str(
                snapshot.as_of
                or "-"
            ),
        ),
    ]

    for (
        timeframe,
        window,
    ) in (
        snapshot.windows.items()
    ):
        rows.extend(
            [
                (
                    (
                        f"{timeframe}/Bars"
                    ),
                    str(
                        window.bar_count
                    ),
                ),
                (
                    (
                        f"{timeframe}/Last Closed"
                    ),
                    str(
                        window
                        .last_closed_bar_time
                        or "-"
                    ),
                ),
                (
                    (
                        f"{timeframe}/Source"
                    ),
                    str(
                        window.source
                    ),
                ),
                (
                    (
                        f"{timeframe}/Stale"
                    ),
                    str(
                        bool(
                            window.is_stale
                        )
                    ),
                ),
            ]
        )

    return rows


# ---------------------------------------------------------------------------
# Rendering primitives
# ---------------------------------------------------------------------------


def _render_table(
    title: str,
    rows: list[
        tuple[
            str,
            str,
        ]
    ],
) -> None:
    if not rows:
        return

    if (
        console is None
        or Table is None
    ):
        _print(
            f"\n{title}"
        )

        _print(
            "-" * len(
                title
            )
        )

        for (
            field,
            value,
        ) in rows:
            _print(
                f"{field}: {value}"
            )

        return

    table = Table(
        title=(
            title
        ),
        show_header=False,
    )

    table.add_column(
        "Field"
    )

    table.add_column(
        "Value"
    )

    for (
        field,
        value,
    ) in rows:
        table.add_row(
            str(
                field
            ),
            str(
                value
            ),
        )

    console.print(
        table
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_recommendation(
    result: RecommendationResult,
    *,
    show_raw: bool = False,
) -> None:
    """Render an authoritative RecommendationResult.

    Pure representation function.

    不返回新的 Recommendation，
    不修改传入对象。
    """

    if not isinstance(
        result,
        RecommendationResult,
    ):
        raise TypeError(
            "render_recommendation() "
            "只接受 RecommendationResult"
        )

    _render_table(
        "Request",
        _request_rows(
            result
        ),
    )

    _render_table(
        "Recommendation",
        _recommendation_rows(
            result
        ),
    )

    candidate = (
        result.candidate
    )

    if isinstance(
        candidate,
        SwingCandidate,
    ):
        _render_table(
            "Swing Candidate",
            _candidate_rows(
                candidate
            ),
        )

    elif candidate is not None:
        _render_table(
            "Candidate",
            [
                (
                    "Payload",
                    _json(
                        candidate
                    ),
                )
            ],
        )

    plan = (
        result.plan
    )

    if isinstance(
        plan,
        TradePlan,
    ):
        _render_table(
            "Trade Plan",
            _plan_rows(
                plan
            ),
        )

    _render_table(
        "Market Data",
        _market_rows(
            result
        ),
    )

    if result.explanation:
        _render_table(
            "Explanation",
            [
                (
                    "Text",
                    str(
                        result.explanation
                    ),
                )
            ],
        )

    if result.warnings:
        _render_table(
            "Warnings",
            [
                (
                    str(
                        index
                    ),
                    str(
                        warning
                    ),
                )
                for (
                    index,
                    warning,
                ) in enumerate(
                    result.warnings,
                    start=1,
                )
            ],
        )

    if show_raw:
        _print(
            "\nRaw RecommendationResult:"
        )

        _print(
            result.model_dump_json(
                indent=2,
            )
        )


def recommendation_to_text(
    result: RecommendationResult,
) -> str:
    """Return a deterministic plain-text representation.

    只读取已有 RecommendationResult。
    """

    if not isinstance(
        result,
        RecommendationResult,
    ):
        raise TypeError(
            "recommendation_to_text() "
            "只接受 RecommendationResult"
        )

    sections: list[str] = []

    def append_section(
        title: str,
        rows: list[
            tuple[
                str,
                str,
            ]
        ],
    ) -> None:
        if not rows:
            return

        lines = [
            title,
            "-" * len(
                title
            ),
        ]

        lines.extend(
            (
                f"{field}: {value}"
            )
            for (
                field,
                value,
            ) in rows
        )

        sections.append(
            "\n".join(
                lines
            )
        )

    append_section(
        "Request",
        _request_rows(
            result
        ),
    )

    append_section(
        "Recommendation",
        _recommendation_rows(
            result
        ),
    )

    if isinstance(
        result.candidate,
        SwingCandidate,
    ):
        append_section(
            "Swing Candidate",
            _candidate_rows(
                result.candidate
            ),
        )

    elif (
        result.candidate
        is not None
    ):
        append_section(
            "Candidate",
            [
                (
                    "Payload",
                    _json(
                        result.candidate
                    ),
                )
            ],
        )

    if isinstance(
        result.plan,
        TradePlan,
    ):
        append_section(
            "Trade Plan",
            _plan_rows(
                result.plan
            ),
        )

    append_section(
        "Market Data",
        _market_rows(
            result
        ),
    )

    if result.explanation:
        append_section(
            "Explanation",
            [
                (
                    "Text",
                    str(
                        result.explanation
                    ),
                )
            ],
        )

    if result.warnings:
        append_section(
            "Warnings",
            [
                (
                    str(
                        index
                    ),
                    str(
                        warning
                    ),
                )
                for (
                    index,
                    warning,
                ) in enumerate(
                    result.warnings,
                    start=1,
                )
            ],
        )

    return "\n\n".join(
        sections
    )


__all__ = [
    "console",
    "render_recommendation",
    "recommendation_to_text",
]