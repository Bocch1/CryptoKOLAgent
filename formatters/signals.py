# formatters/signals.py

"""Pure social-signal formatter for RecommendationResult.

职责：

RecommendationResult
    ↓
Telegram / Twitter Text

本模块只负责把已经确定的 RecommendationResult
转换为文本表示。

严格禁止：

- 创建 Recommendation；
- 修改 Recommendation.state；
- 修改 Recommendation.action；
- 创建或修改 Candidate；
- 重新评分 Evidence；
- 调用 Screener；
- 调用 Planner；
- 调用 RiskManager；
- 调用 Brain；
- 根据 RR 自己判断是否交易；
- 根据缺失字段把 WATCH 升级为 ACTIONABLE；
- 根据 action 猜测缺失方向；
- 创建 Entry / Stop / Target；
- 调整 leverage / position size；
- 使用旧 signal_state；
- 使用旧 structure_event_id；
- 使用旧 TradePlan-only formatter contract。

公开 formatter 输入统一为：

    RecommendationResult

而不是：

    TradePlan

原因：

Recommendation state 属于 RecommendationEngine，
TradePlan 本身不能代表：

    NO_TRADE
    WATCH
    ACTIONABLE

因此社群输出必须展示完整 Recommendation 语义。
"""

from __future__ import annotations

import math
from typing import Any

from agent.schemas import (
    RecommendationResult,
    SwingCandidate,
    TradePlan,
)


# ---------------------------------------------------------------------------
# Helpers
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


def _price(
    value: Any,
) -> str:
    number = _finite(
        value,
        float("nan"),
    )

    if not math.isfinite(
        number
    ):
        return "N/A"

    return f"{number:g}"


def _money(
    value: Any,
) -> str:
    number = _finite(
        value,
        float("nan"),
    )

    if not math.isfinite(
        number
    ):
        return "N/A"

    return f"${number:,.2f}"


def _percent(
    value: Any,
) -> str:
    number = _finite(
        value,
        float("nan"),
    )

    if not math.isfinite(
        number
    ):
        return "N/A"

    return (
        f"{number * 100.0:.2f}%"
    )


def _score(
    value: Any,
) -> str:
    number = _finite(
        value,
        float("nan"),
    )

    if not math.isfinite(
        number
    ):
        return "N/A"

    return f"{number:.3f}"


def _join(
    values: Any,
    *,
    separator: str = ", ",
    empty: str = "-",
) -> str:
    if not values:
        return empty

    return separator.join(
        str(
            value
        )
        for value
        in values
    )


def _direction_label(
    action: str,
) -> str:
    """Representation only.

    不允许使用：
        if LONG else SHORT

    因为 WAIT 不能被错误表示为 SHORT。
    """

    labels = {
        "LONG": (
            "LONG / 做多"
        ),
        "SHORT": (
            "SHORT / 做空"
        ),
        "WAIT": (
            "WAIT / 观望"
        ),
    }

    value = str(
        action
        or ""
    ).upper().strip()

    return labels.get(
        value,
        value or "UNKNOWN",
    )


def _state_label(
    state: str,
) -> str:
    labels = {
        "NO_TRADE": (
            "NO_TRADE / 暂无交易"
        ),
        "WATCH": (
            "WATCH / 观察"
        ),
        "ACTIONABLE": (
            "ACTIONABLE / 可执行"
        ),
    }

    value = str(
        state
        or ""
    ).upper().strip()

    return labels.get(
        value,
        value or "UNKNOWN",
    )


def _candidate(
    result: RecommendationResult,
) -> SwingCandidate | None:
    value = (
        result.candidate
    )

    return (
        value
        if isinstance(
            value,
            SwingCandidate,
        )
        else None
    )


def _plan(
    result: RecommendationResult,
) -> TradePlan | None:
    value = (
        result.plan
    )

    return (
        value
        if isinstance(
            value,
            TradePlan,
        )
        else None
    )


def _candidate_lines(
    candidate: SwingCandidate,
) -> list[str]:
    evidence = (
        candidate.evidence
    )

    lines = [
        (
            "Candidate: "
            f"{candidate.candidate_id}"
        ),
        (
            "Playbook: "
            f"{candidate.playbook}"
        ),
        (
            "Stage: "
            f"{candidate.stage}"
        ),
        (
            "Direction: "
            f"{_direction_label(candidate.direction)}"
        ),
        (
            "Anchor: "
            f"{_price(candidate.anchor_level)}"
        ),
        (
            "Structural Invalidation: "
            f"{_price(candidate.invalidation_level)}"
        ),
    ]

    if candidate.events:
        lines.append(
            (
                "Structure Events: "
                f"{_join([event.event_type for event in candidate.events])}"
            )
        )

    if evidence is not None:
        lines.extend(
            [
                (
                    "Evidence Score: "
                    f"{_score(evidence.total_score)}"
                ),
                (
                    "Evidence Confidence: "
                    f"{_score(evidence.confidence)}"
                ),
            ]
        )

        if evidence.evidence:
            lines.append(
                (
                    "Evidence: "
                    f"{_join(evidence.evidence)}"
                )
            )

        if evidence.warnings:
            lines.append(
                (
                    "Evidence Warnings: "
                    f"{_join(evidence.warnings)}"
                )
            )

    return lines


def _plan_lines(
    plan: TradePlan,
) -> list[str]:
    trade = (
        plan.plan
    )

    metrics = (
        plan.metrics
    )

    risk = (
        plan.risk_metrics
    )

    entry_zone = " - ".join(
        _price(
            value
        )
        for value
        in trade.entry_zone
    )

    targets = _join(
        [
            _price(
                value
            )
            for value
            in trade
            .take_profit_targets
        ]
    )

    lines = [
        (
            "Order: "
            f"{trade.order_type}"
        ),
        (
            "Entry Mode: "
            f"{trade.entry_mode}"
        ),
        (
            "Entry Zone: "
            f"{entry_zone or 'N/A'}"
        ),
        (
            "Entry: "
            f"{_price(trade.entry_target)}"
        ),
        (
            "Stop: "
            f"{_price(trade.stop_loss)}"
        ),
        (
            "Targets: "
            f"{targets}"
        ),
        (
            "Gross RR: "
            f"{_score(metrics.gross_rr)}"
        ),
        (
            "Net RR: "
            f"{_score(metrics.net_rr)}"
        ),
        (
            "Target Space: "
            f"{_score(metrics.target_space_score)}"
        ),
        (
            "Estimated Cost: "
            f"{_money(metrics.estimated_cost_usd)}"
        ),
    ]

    if risk is not None:
        lines.extend(
            [
                (
                    "Risk: "
                    f"{_percent(risk.risk_pct)}"
                    " / "
                    f"{_money(risk.risk_budget_usd)}"
                ),
                (
                    "Quantity: "
                    f"{_price(risk.position_quantity)}"
                ),
                (
                    "Notional: "
                    f"{_money(risk.notional_usd)}"
                ),
                (
                    "Leverage: "
                    f"{_price(risk.selected_leverage)}x"
                ),
            ]
        )

    if trade.invalidation_condition:
        lines.append(
            (
                "Invalidation: "
                f"{trade.invalidation_condition}"
            )
        )

    return lines


# ---------------------------------------------------------------------------
# Signal Formatter
# ---------------------------------------------------------------------------


class SignalFormatter:
    """Pure RecommendationResult formatter."""

    @staticmethod
    def to_telegram(
        result: RecommendationResult,
    ) -> str:
        """Convert RecommendationResult to Telegram text.

        不产生任何新决策。

        ACTIONABLE:
            展示最终 TradePlan。

        WATCH:
            展示 Candidate 和等待原因。

        NO_TRADE:
            展示 NO_TRADE 原因。

        Formatter 不根据字段自行改变上述分类。
        """

        if not isinstance(
            result,
            RecommendationResult,
        ):
            raise TypeError(
                "SignalFormatter.to_telegram() "
                "只接受 RecommendationResult"
            )

        request = (
            result.request
        )

        lines = [
            (
                "Trading Recommendation"
            ),
            (
                "━━━━━━━━━━━━━━━━━━"
            ),
            (
                "Symbol: "
                f"{request.symbol}"
            ),
            (
                "Strategy: "
                f"{request.strategy_style}"
            ),
            (
                "Market: "
                f"{request.market_type}"
            ),
            (
                "State: "
                f"{_state_label(result.state)}"
            ),
            (
                "Action: "
                f"{_direction_label(result.action)}"
            ),
        ]

        if (
            result.market_snapshot
            is not None
            and result
            .market_snapshot
            .as_of
        ):
            lines.append(
                (
                    "Data As Of: "
                    f"{result.market_snapshot.as_of}"
                )
            )

        candidate = (
            _candidate(
                result
            )
        )

        if candidate is not None:
            lines.extend(
                [
                    "",
                    "Candidate",
                    "────────────",
                    *_candidate_lines(
                        candidate
                    ),
                ]
            )

        plan = (
            _plan(
                result
            )
        )

        if plan is not None:
            lines.extend(
                [
                    "",
                    "Trade Plan",
                    "────────────",
                    *_plan_lines(
                        plan
                    ),
                ]
            )

        if result.reason_codes:
            lines.extend(
                [
                    "",
                    (
                        "Reason Codes: "
                        f"{_join(result.reason_codes)}"
                    ),
                ]
            )

        if result.message:
            lines.extend(
                [
                    "",
                    (
                        "Status Detail: "
                        f"{result.message}"
                    ),
                ]
            )

        if result.explanation:
            lines.extend(
                [
                    "",
                    "Explanation",
                    "────────────",
                    str(
                        result.explanation
                    ),
                ]
            )

        warnings = list(
            result.warnings
        )

        if warnings:
            lines.extend(
                [
                    "",
                    (
                        "Warnings: "
                        f"{_join(warnings, separator='; ')}"
                    ),
                ]
            )

        return "\n".join(
            lines
        ).strip()

    @staticmethod
    def to_twitter(
        result: RecommendationResult,
        *,
        max_length: int = 280,
    ) -> str:
        """Convert RecommendationResult to concise social text.

        只做压缩表示。

        截断文本不会改变 Recommendation state/action，
        也不会创造交易参数。
        """

        if not isinstance(
            result,
            RecommendationResult,
        ):
            raise TypeError(
                "SignalFormatter.to_twitter() "
                "只接受 RecommendationResult"
            )

        max_length = int(
            max_length
        )

        if max_length <= 0:
            raise ValueError(
                "max_length 必须大于0"
            )

        request = (
            result.request
        )

        parts = [
            str(
                request.symbol
            ),
            str(
                request.strategy_style
            ),
            str(
                result.state
            ),
            str(
                result.action
            ),
        ]

        candidate = (
            _candidate(
                result
            )
        )

        if candidate is not None:
            parts.append(
                str(
                    candidate.playbook
                )
            )

            if (
                candidate.evidence
                is not None
            ):
                parts.append(
                    (
                        "Evidence "
                        f"{_score(candidate.evidence.total_score)}"
                    )
                )

        plan = (
            _plan(
                result
            )
        )

        if plan is not None:
            parts.extend(
                [
                    (
                        "Entry "
                        f"{_price(plan.plan.entry_target)}"
                    ),
                    (
                        "SL "
                        f"{_price(plan.plan.stop_loss)}"
                    ),
                    (
                        "TP "
                        f"{_join([_price(value) for value in plan.plan.take_profit_targets], separator='/')}"
                    ),
                    (
                        "NetRR "
                        f"{_score(plan.metrics.net_rr)}"
                    ),
                ]
            )

        elif result.reason_codes:
            parts.append(
                _join(
                    result.reason_codes,
                    separator="/",
                )
            )

        text = " | ".join(
            parts
        )

        if len(
            text
        ) <= max_length:
            return text

        if max_length <= 3:
            return text[
                :max_length
            ]

        return (
            text[
                : max_length
                - 3
            ].rstrip()
            + "..."
        )


# ---------------------------------------------------------------------------
# Functional API
# ---------------------------------------------------------------------------


def to_telegram(
    result: RecommendationResult,
) -> str:
    """Functional alias for SignalFormatter.to_telegram()."""

    return (
        SignalFormatter
        .to_telegram(
            result
        )
    )


def to_twitter(
    result: RecommendationResult,
    *,
    max_length: int = 280,
) -> str:
    """Functional alias for SignalFormatter.to_twitter()."""

    return (
        SignalFormatter
        .to_twitter(
            result,
            max_length=(
                max_length
            ),
        )
    )


__all__ = [
    "SignalFormatter",
    "to_telegram",
    "to_twitter",
]