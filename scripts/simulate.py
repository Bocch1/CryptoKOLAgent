# scripts/simulate.py

"""Single-point Recommendation simulation.

统一模拟调用链：

    CLI arguments
        ↓
    RecommendationRequest
        ↓
    RecommendationEngine
        ↓
    RecommendationResult
        ↓
    Console Formatter

本脚本用于：

- 指定 symbol；
- 指定 strategy style；
- 指定 market type；
- 指定历史或当前分析时刻；
- 使用与 Web / Runtime / Backtest 相同的 RecommendationEngine；
- 查看完整 RecommendationResult。

严格禁止：

- 直接调用 SetupScreener；
- 直接调用 SwingScreener；
- 直接调用 Evidence Scorer；
- 直接调用 Planner；
- 直接调用 RiskManager；
- 调用 KOLBrain.formulate_plan；
- 重建 TradePlan；
- 修改 Recommendation.state；
- 自己判断 WATCH / ACTIONABLE / NO_TRADE；
- 使用旧 include_watch；
- 使用旧 signal_state；
- 使用旧 structure_event_id；
- 使用 deterministic_trade_setup。

Simulation 不是第二套策略。

它只是 RecommendationEngine 的一个人工检查入口。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional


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
    RecommendationRequest,
    RecommendationResult,
)
from engine.recommendation_engine import (
    RecommendationEngine,
)
from formatters.console import (
    render_recommendation,
)


VALID_STYLES = {
    "SWING",
    "INTRADAY",
    "SPOT",
}

VALID_MARKETS = {
    "SPOT",
    "PERPETUAL",
    "OPTION",
    "CFD",
}


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def _normalize_symbol(
    value: str,
) -> str:
    symbol = str(
        value
        or ""
    ).upper().strip()

    if not symbol:
        raise ValueError(
            "symbol 不能为空"
        )

    symbol = (
        symbol
        .replace(
            "-",
            "/",
        )
        .replace(
            "_",
            "/",
        )
        .replace(
            ":",
            "/",
        )
    )

    if "/" not in symbol:
        for quote in (
            "USDT",
            "USDC",
            "BUSD",
            "USD",
        ):
            if (
                symbol.endswith(
                    quote
                )
                and len(symbol)
                > len(quote)
            ):
                symbol = (
                    f"{symbol[:-len(quote)]}"
                    f"/{quote}"
                )

                break

    return symbol


def _normalize_style(
    value: str,
) -> str:
    style = str(
        value
        or ""
    ).upper().strip()

    if style not in VALID_STYLES:
        raise ValueError(
            "strategy_style 必须为 "
            "SWING / INTRADAY / SPOT"
        )

    return style


def _normalize_market(
    value: Optional[str],
    *,
    style: str,
) -> str:
    if value is None:
        return (
            "SPOT"
            if style == "SPOT"
            else "PERPETUAL"
        )

    market = str(
        value
    ).upper().strip()

    if market == "FUTURES":
        market = "PERPETUAL"

    if market not in VALID_MARKETS:
        raise ValueError(
            "market_type 必须为 "
            "SPOT / PERPETUAL / OPTION / CFD"
        )

    return market


# ---------------------------------------------------------------------------
# Request construction
# ---------------------------------------------------------------------------


def build_request(
    *,
    symbol: str,
    strategy_style: str,
    market_type: Optional[str],
    as_of: Optional[str],
    account_equity: float,
    refresh_data: bool,
) -> RecommendationRequest:
    """Build the authoritative Recommendation request.

    不加入任何旧策略参数。
    """

    normalized_symbol = (
        _normalize_symbol(
            symbol
        )
    )

    normalized_style = (
        _normalize_style(
            strategy_style
        )
    )

    normalized_market = (
        _normalize_market(
            market_type,
            style=(
                normalized_style
            ),
        )
    )

    equity = float(
        account_equity
    )

    if equity <= 0:
        raise ValueError(
            "account_equity 必须大于0"
        )

    payload = {
        "symbol": (
            normalized_symbol
        ),
        "strategy_style": (
            normalized_style
        ),
        "market_type": (
            normalized_market
        ),
        "account_equity": (
            equity
        ),
        "refresh_data": (
            bool(
                refresh_data
            )
        ),
    }

    if as_of:
        payload[
            "as_of"
        ] = str(
            as_of
        ).strip()

    return (
        RecommendationRequest
        .model_validate(
            payload
        )
    )


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def run_simulation(
    *,
    symbol: str,
    strategy_style: str = "SWING",
    market_type: Optional[str] = None,
    as_of: Optional[str] = None,
    account_equity: float = 10000.0,
    refresh_data: bool = False,
    show_raw: bool = False,
    engine: Optional[
        RecommendationEngine
    ] = None,
) -> RecommendationResult:
    """Run one RecommendationEngine simulation.

    Historical simulation 建议：

        refresh_data=False

    这样只使用当前本地历史缓存，并按 as_of
    截止时间构建因果快照。

    当前实时检查可以显式：

        refresh_data=True
    """

    request = build_request(
        symbol=(
            symbol
        ),
        strategy_style=(
            strategy_style
        ),
        market_type=(
            market_type
        ),
        as_of=(
            as_of
        ),
        account_equity=(
            account_equity
        ),
        refresh_data=(
            refresh_data
        ),
    )

    recommendation_engine = (
        engine
        or RecommendationEngine()
    )

    if not isinstance(
        recommendation_engine,
        RecommendationEngine,
    ):
        raise TypeError(
            "engine 必须是 RecommendationEngine"
        )

    result = (
        recommendation_engine
        .recommend(
            request
        )
    )

    if not isinstance(
        result,
        RecommendationResult,
    ):
        raise RuntimeError(
            "RecommendationEngine.recommend() "
            "未返回 RecommendationResult"
        )

    render_recommendation(
        result,
        show_raw=(
            show_raw
        ),
    )

    return result


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_result(
    result: RecommendationResult,
    path: Path,
) -> Path:
    """Export the complete authoritative RecommendationResult.

    不导出重新构造的 signal payload。
    """

    path = (
        path.expanduser()
        .resolve()
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = (
        path.with_suffix(
            path.suffix
            + ".tmp"
        )
    )

    payload = (
        result.model_dump(
            mode="json"
        )
    )

    temporary.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=str,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a single RecommendationEngine "
            "simulation at a selected market time"
        )
    )

    parser.add_argument(
        "--symbol",
        default="BTC/USDT",
        help=(
            "交易标的，例如 BTC/USDT、"
            "ETH/USDT、BTCUSDT"
        ),
    )

    parser.add_argument(
        "--style",
        default="swing",
        choices=[
            "swing",
            "intraday",
            "spot",
        ],
        help=(
            "交易策略"
        ),
    )

    parser.add_argument(
        "--market-type",
        default=None,
        choices=[
            "spot",
            "perpetual",
            "futures",
            "option",
            "cfd",
        ],
        help=(
            "金融产品；未填写时 "
            "SWING/INTRADAY 默认 PERPETUAL，"
            "SPOT 默认 SPOT"
        ),
    )

    parser.add_argument(
        "--time",
        default=None,
        help=(
            "分析截止时刻。"
            "历史模拟示例："
            "'2025-06-01 00:00:00'"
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
        "--refresh-data",
        action="store_true",
        help=(
            "分析前允许 MarketDataManager "
            "检查并更新行情缓存"
        ),
    )

    parser.add_argument(
        "--raw",
        action="store_true",
        help=(
            "同时打印完整 RecommendationResult JSON"
        ),
    )

    parser.add_argument(
        "--output",
        default=None,
        help=(
            "可选：导出完整 RecommendationResult "
            "JSON 路径"
        ),
    )

    return (
        parser.parse_args()
    )


def main() -> None:
    args = (
        parse_args()
    )

    try:
        result = run_simulation(
            symbol=(
                args.symbol
            ),
            strategy_style=(
                args.style
            ),
            market_type=(
                args.market_type
            ),
            as_of=(
                args.time
            ),
            account_equity=(
                args.equity
            ),
            refresh_data=(
                args.refresh_data
            ),
            show_raw=(
                args.raw
            ),
        )

    except (
        ValueError,
        TypeError,
        RuntimeError,
        FileNotFoundError,
    ) as exc:
        raise SystemExit(
            f"Simulation failed: {exc}"
        ) from exc

    if args.output:
        output = export_result(
            result,
            Path(
                args.output
            ),
        )

        print(
            f"Recommendation saved: {output}"
        )


if __name__ == "__main__":
    main()