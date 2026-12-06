# main.py

"""Trading Agent single-recommendation CLI.

统一调用链：

CLI
    ↓
RecommendationRequest
    ↓
RecommendationEngine
    ↓
RecommendationResult
    ↓
Console / Export

CLI 只负责：

- 接收用户参数；
- 构造 RecommendationRequest；
- 调用 RecommendationEngine；
- 展示 RecommendationResult；
- 导出 RecommendationResult。

严格禁止 CLI：

- 直接调用 Screener；
- 直接调用 Scorer；
- 直接调用 Planner；
- 直接调用 RiskManager；
- 直接调用 Brain 生成交易计划；
- 自己判断 WATCH / ACTIONABLE / NO_TRADE；
- 自己修改 Entry / Stop / Target；
- 自己重新计算 RR；
- 通过 include_watch 改变 Candidate 生命周期。

RecommendationEngine 是唯一 Recommendation Authority。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional


ROOT_DIR = (
    Path(__file__)
    .resolve()
    .parent
)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT_DIR),
    )


from agent.schemas import (
    RecommendationRequest,
    RecommendationResult,
    SwingCandidate,
    TradePlan,
)
from engine.recommendation_engine import (
    RecommendationEngine,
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
# Generic output
# ---------------------------------------------------------------------------


def _print(
    message: Any = "",
) -> None:
    if console is not None:
        console.print(
            message
        )
    else:
        print(
            message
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


# ---------------------------------------------------------------------------
# Request helpers
# ---------------------------------------------------------------------------


def _normalize_style(
    value: str,
) -> str:
    style = str(
        value
        or "SWING"
    ).upper().strip()

    if style not in {
        "SWING",
        "INTRADAY",
        "SPOT",
    }:
        raise ValueError(
            "style 必须为 "
            "swing / intraday / spot"
        )

    return style


def _normalize_market_type(
    value: Optional[str],
    *,
    strategy_style: str,
) -> str:
    if value:
        market_type = str(
            value
        ).upper().strip()

        if market_type == "FUTURES":
            market_type = (
                "PERPETUAL"
            )

    else:
        # CLI 层只决定用户没有明确指定产品时的默认产品。
        #
        # 这不是交易方向或 Recommendation 决策。
        market_type = (
            "SPOT"
            if strategy_style
            == "SPOT"
            else "PERPETUAL"
        )

    if market_type not in {
        "SPOT",
        "PERPETUAL",
        "OPTION",
        "CFD",
    }:
        raise ValueError(
            "market_type 必须为 "
            "spot / perpetual / option / cfd"
        )

    return market_type


def _build_request(
    args: argparse.Namespace,
) -> RecommendationRequest:
    style = (
        _normalize_style(
            args.style
        )
    )

    market_type = (
        _normalize_market_type(
            args.market_type,
            strategy_style=(
                style
            ),
        )
    )

    return RecommendationRequest(
        symbol=(
            args.symbol
        ),
        strategy_style=(
            style
        ),
        market_type=(
            market_type
        ),
        as_of=(
            args.time
        ),
        account_equity=(
            args.equity
        ),
        refresh_data=(
            not args.no_refresh
        ),
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _candidate_summary(
    candidate: SwingCandidate,
) -> dict[str, Any]:
    evidence = (
        candidate.evidence
    )

    return {
        "candidate_id": (
            candidate.candidate_id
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
            candidate
            .invalidation_level
        ),
        "event_types": [
            event.event_type
            for event
            in candidate.events
        ],
        "reason_codes": list(
            candidate.reason_codes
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


def _plan_summary(
    plan: TradePlan,
) -> dict[str, Any]:
    risk = (
        plan.risk_metrics
    )

    return {
        "candidate_id": (
            plan.candidate_id
        ),
        "strategy_version": (
            plan.strategy_version
        ),
        "timestamp": (
            plan.timestamp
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
        "invalidation_condition": (
            plan.plan
            .invalidation_condition
        ),
        "position_quantity": (
            risk.position_quantity
            if risk is not None
            else None
        ),
        "notional_usd": (
            risk.notional_usd
            if risk is not None
            else None
        ),
        "risk_pct": (
            risk.risk_pct
            if risk is not None
            else None
        ),
        "risk_budget_usd": (
            risk.risk_budget_usd
            if risk is not None
            else None
        ),
        "selected_leverage": (
            risk.selected_leverage
            if risk is not None
            else None
        ),
    }


def _render_header(
    result: RecommendationResult,
) -> None:
    request = (
        result.request
    )

    _print(
        "\n"
        "Trading Recommendation"
    )

    _print(
        "─" * 72
    )

    _print(
        f"Symbol: {request.symbol}"
    )

    _print(
        (
            "Strategy: "
            f"{request.strategy_style}"
        )
    )

    _print(
        (
            "Market: "
            f"{request.market_type}"
        )
    )

    _print(
        (
            "State: "
            f"{result.state}"
        )
    )

    _print(
        (
            "Action: "
            f"{result.action}"
        )
    )

    _print(
        (
            "Generated at: "
            f"{result.generated_at}"
        )
    )


def _render_candidate(
    candidate: SwingCandidate,
) -> None:
    summary = (
        _candidate_summary(
            candidate
        )
    )

    if (
        console is not None
        and Table is not None
    ):
        table = Table(
            title="Candidate",
            show_header=False,
        )

        table.add_column(
            "Field"
        )

        table.add_column(
            "Value"
        )

        table.add_row(
            "Candidate ID",
            str(
                summary[
                    "candidate_id"
                ]
            ),
        )

        table.add_row(
            "Direction",
            str(
                summary[
                    "direction"
                ]
            ),
        )

        table.add_row(
            "Playbook",
            str(
                summary[
                    "playbook"
                ]
            ),
        )

        table.add_row(
            "Stage",
            str(
                summary[
                    "stage"
                ]
            ),
        )

        table.add_row(
            "Anchor",
            str(
                summary[
                    "anchor_level"
                ]
            ),
        )

        table.add_row(
            "Invalidation",
            str(
                summary[
                    "invalidation_level"
                ]
            ),
        )

        table.add_row(
            "Events",
            ", ".join(
                summary[
                    "event_types"
                ]
            )
            or "-",
        )

        evidence_score = (
            summary[
                "evidence_score"
            ]
        )

        table.add_row(
            "Evidence",
            (
                f"{float(evidence_score):.3f}"
                if evidence_score
                is not None
                else "N/A"
            ),
        )

        confidence = (
            summary[
                "evidence_confidence"
            ]
        )

        table.add_row(
            "Evidence Confidence",
            (
                f"{float(confidence):.3f}"
                if confidence
                is not None
                else "N/A"
            ),
        )

        console.print(
            table
        )

        return

    _print(
        "\nCandidate:"
    )

    _print(
        _json(
            summary
        )
    )


def _render_plan(
    plan: TradePlan,
) -> None:
    summary = (
        _plan_summary(
            plan
        )
    )

    if (
        console is not None
        and Table is not None
    ):
        table = Table(
            title="Trade Plan",
            show_header=False,
        )

        table.add_column(
            "Field"
        )

        table.add_column(
            "Value"
        )

        table.add_row(
            "Action",
            str(
                summary[
                    "action"
                ]
            ),
        )

        table.add_row(
            "Order",
            str(
                summary[
                    "order_type"
                ]
            ),
        )

        table.add_row(
            "Entry Mode",
            str(
                summary[
                    "entry_mode"
                ]
            ),
        )

        table.add_row(
            "Entry Zone",
            " - ".join(
                f"{float(value):g}"
                for value in (
                    summary[
                        "entry_zone"
                    ]
                )
            ),
        )

        table.add_row(
            "Entry",
            f"{float(summary['entry_target']):g}",
        )

        table.add_row(
            "Stop",
            f"{float(summary['stop_loss']):g}",
        )

        table.add_row(
            "Targets",
            ", ".join(
                f"{float(value):g}"
                for value in (
                    summary[
                        "take_profit_targets"
                    ]
                )
            ),
        )

        table.add_row(
            "Gross RR",
            (
                f"{float(summary['gross_rr']):.3f}"
            ),
        )

        table.add_row(
            "Net RR",
            (
                f"{float(summary['net_rr']):.3f}"
            ),
        )

        table.add_row(
            "Risk %",
            (
                f"{float(summary['risk_pct']) * 100:.3f}%"
                if summary[
                    "risk_pct"
                ]
                is not None
                else "N/A"
            ),
        )

        table.add_row(
            "Risk Budget",
            (
                f"${float(summary['risk_budget_usd']):,.2f}"
                if summary[
                    "risk_budget_usd"
                ]
                is not None
                else "N/A"
            ),
        )

        table.add_row(
            "Quantity",
            (
                f"{float(summary['position_quantity']):g}"
                if summary[
                    "position_quantity"
                ]
                is not None
                else "N/A"
            ),
        )

        table.add_row(
            "Leverage",
            (
                f"{float(summary['selected_leverage']):g}x"
                if summary[
                    "selected_leverage"
                ]
                is not None
                else "N/A"
            ),
        )

        console.print(
            table
        )

        return

    _print(
        "\nTrade Plan:"
    )

    _print(
        _json(
            summary
        )
    )


def _render_result(
    result: RecommendationResult,
) -> None:
    """Representation only.

    本函数不得改变任何 Recommendation 字段。
    """

    _render_header(
        result
    )

    if result.reason_codes:
        _print(
            "\nReason Codes:"
        )

        for reason in (
            result.reason_codes
        ):
            _print(
                f"  - {reason}"
            )

    if result.message:
        _print(
            "\nMessage:"
        )

        _print(
            result.message
        )

    candidate = (
        result.candidate
    )

    if isinstance(
        candidate,
        SwingCandidate,
    ):
        _render_candidate(
            candidate
        )

    if isinstance(
        result.plan,
        TradePlan,
    ):
        _render_plan(
            result.plan
        )

    if result.explanation:
        _print(
            "\nExplanation:"
        )

        _print(
            result.explanation
        )

    if result.warnings:
        _print(
            "\nWarnings:"
        )

        for warning in (
            result.warnings
        ):
            _print(
                f"  - {warning}"
            )

    _print(
        ""
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _safe_filename_part(
    value: Any,
) -> str:
    text = str(
        value
        or ""
    ).strip()

    for character in (
        "/",
        "\\",
        ":",
        " ",
        ".",
    ):
        text = text.replace(
            character,
            "_",
        )

    return (
        text
        or "unknown"
    )


def _export_result(
    result: RecommendationResult,
) -> Path:
    """始终导出完整 RecommendationResult。

    不再导出第二套“Telegram TradePlan”。

    ACTIONABLE / WATCH / NO_TRADE
    使用相同的公开数据契约。
    """

    output_dir = (
        ROOT_DIR
        / "reports"
        / "signals"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = (
        result.generated_at
        or "latest"
    )

    filename = (
        "recommendation_"
        f"{_safe_filename_part(result.request.symbol)}_"
        f"{_safe_filename_part(timestamp)}_"
        f"{result.request.strategy_style.lower()}_"
        f"{result.state.lower()}.json"
    )

    path = (
        output_dir
        / filename
    )

    temporary = (
        path.with_suffix(
            path.suffix
            + ".tmp"
        )
    )

    temporary.write_text(
        result.model_dump_json(
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary.replace(
        path
    )

    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def run_cli() -> None:
    parser = (
        argparse.ArgumentParser(
            description=(
                "Crypto Trading Agent - "
                "Unified Recommendation CLI"
            )
        )
    )

    parser.add_argument(
        "--symbol",
        type=str,
        default="BTC/USDT",
        help=(
            "交易标的，例如 "
            "BTC/USDT、ETH/USDT、BTCUSDT"
        ),
    )

    parser.add_argument(
        "--style",
        type=str,
        choices=[
            "swing",
            "intraday",
            "spot",
        ],
        default="swing",
        help=(
            "交易模式"
        ),
    )

    parser.add_argument(
        "--market-type",
        dest="market_type",
        type=str,
        choices=[
            "spot",
            "perpetual",
            "futures",
            "option",
            "cfd",
        ],
        default=None,
        help=(
            "金融产品。"
            "未指定时："
            "spot 模式默认 SPOT，"
            "其他模式默认 PERPETUAL。"
        ),
    )

    parser.add_argument(
        "--time",
        type=str,
        default=None,
        help=(
            "分析截止时刻；"
            "为空时使用最新已收盘数据"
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
        "--no-refresh",
        action="store_true",
        help=(
            "只读取本地缓存，"
            "不执行行情增量更新"
        ),
    )

    parser.add_argument(
        "--export",
        action="store_true",
        help=(
            "将完整 RecommendationResult "
            "导出到 reports/signals/"
        ),
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "直接输出完整 JSON，"
            "不使用表格视图"
        ),
    )

    args = (
        parser.parse_args()
    )

    if args.equity <= 0:
        parser.error(
            "--equity 必须大于0"
        )

    try:
        request = (
            _build_request(
                args
            )
        )

    except Exception as exc:
        parser.error(
            f"请求参数无效: {exc}"
        )

    _print(
        (
            "Trading Agent | "
            f"{request.symbol} | "
            f"{request.strategy_style} | "
            f"{request.market_type} | "
            f"As Of: "
            f"{request.as_of or 'LATEST CLOSED DATA'}"
        )
    )

    engine = (
        RecommendationEngine()
    )

    try:
        result = (
            engine.recommend(
                request
            )
        )

    except Exception as exc:
        _print(
            (
                "RecommendationEngine error: "
                f"{type(exc).__name__}: {exc}"
            )
        )

        raise

    if not isinstance(
        result,
        RecommendationResult,
    ):
        raise TypeError(
            "RecommendationEngine.recommend() "
            "必须返回 RecommendationResult"
        )

    if args.json:
        _print(
            result.model_dump_json(
                indent=2,
            )
        )

    else:
        _render_result(
            result
        )

    if args.export:
        path = (
            _export_result(
                result
            )
        )

        _print(
            (
                "Result exported: "
                f"{path}"
            )
        )


if __name__ == "__main__":
    run_cli()