# web/api.py

"""Trading Agent Web API.

统一调用链：

HTTP Request
    ↓
RecommendationRequest
    ↓
RecommendationEngine
    ↓
RecommendationResult
    ↓
HTTP Response

Web 层只负责：

- HTTP 请求接收；
- Pydantic 请求校验；
- 调用 RecommendationEngine；
- 序列化 RecommendationResult；
- 暴露基础健康检查。

严格禁止 Web API：

- 直接调用 Screener；
- 直接调用 Evidence Scorer；
- 直接调用 Planner；
- 直接调用 RiskManager；
- 调用 Brain 重新决策；
- 自己计算 Entry / Stop / Target；
- 自己计算 RR；
- 自己决定 WATCH / ACTIONABLE / NO_TRADE；
- 根据前端参数修改 Candidate lifecycle；
- 将 Portfolio allocation rejection 改写为 Recommendation state；
- 返回一套与 RecommendationResult 不同的交易契约。

RecommendationEngine 是唯一公开交易推荐入口。
"""

from __future__ import annotations

from typing import Optional

from agent.schemas import (
    RecommendationRequest,
    RecommendationResult,
)
from engine.recommendation_engine import (
    RECOMMENDATION_ENGINE_VERSION,
    RecommendationEngine,
)


API_VERSION = "1.0.0"


def create_app(
    engine: Optional[
        RecommendationEngine
    ] = None,
):
    """Create the FastAPI application.

    FastAPI 属于可选 Web 部署依赖。

    CLI、Backtest、Diagnose、Strategy Engine
    不依赖 FastAPI，因此仅在真正创建 Web 应用时导入。
    """

    try:
        from fastapi import (
            FastAPI,
            HTTPException,
        )

    except ImportError as exc:
        raise RuntimeError(
            "Web API 需要安装 fastapi。"
            "核心 RecommendationEngine、"
            "CLI 和回测不依赖该包。"
        ) from exc

    if (
        engine is not None
        and not isinstance(
            engine,
            RecommendationEngine,
        )
    ):
        raise TypeError(
            "create_app(engine=...) "
            "必须传入 RecommendationEngine"
        )

    recommendation_engine = (
        engine
        or RecommendationEngine()
    )

    app = FastAPI(
        title=(
            "Trading Recommendation Agent"
        ),
        description=(
            "Deterministic multi-symbol "
            "trading recommendation API"
        ),
        version=(
            API_VERSION
        ),
    )

    # --------------------------------------------------------------
    # Application state
    #
    # 保留唯一 RecommendationEngine 实例，
    # 避免每次请求重复创建数据缓存/策略组件。
    # --------------------------------------------------------------

    app.state.recommendation_engine = (
        recommendation_engine
    )

    # --------------------------------------------------------------
    # Health
    # --------------------------------------------------------------

    @app.get(
        "/health",
        tags=[
            "system"
        ],
    )
    def health() -> dict[
        str,
        str,
    ]:
        """Process-level health endpoint.

        不运行策略，
        不拉取行情，
        不产生 Recommendation。
        """

        return {
            "status": "ok",
            "api_version": (
                API_VERSION
            ),
            "recommendation_engine_version": (
                RECOMMENDATION_ENGINE_VERSION
            ),
        }

    # --------------------------------------------------------------
    # Recommendation
    # --------------------------------------------------------------

    @app.post(
        "/api/v1/recommendations",
        response_model=(
            RecommendationResult
        ),
        response_model_exclude_none=False,
        tags=[
            "recommendations"
        ],
        summary=(
            "Generate a trading recommendation"
        ),
    )
    def recommendation(
        request: RecommendationRequest,
    ) -> RecommendationResult:
        """Generate one authoritative RecommendationResult.

        请求示例语义：

            symbol = BTC/USDT
            strategy_style = SWING
            market_type = PERPETUAL

        返回状态只能由 RecommendationEngine 产生：

            NO_TRADE
            WATCH
            ACTIONABLE

        Web 层不会修改这些状态。
        """

        try:
            result = (
                recommendation_engine
                .recommend(
                    request
                )
            )

        except (
            ValueError,
            FileNotFoundError,
        ) as exc:
            # RecommendationEngine 正常情况下应该把
            # 数据不可用转换为 fail-closed NO_TRADE。
            #
            # 如果基础输入/数据层在到达 Engine contract
            # 之前已经失败，则作为明确的客户端/数据错误暴露，
            # 而不是伪造 Recommendation。
            raise HTTPException(
                status_code=422,
                detail={
                    "error": (
                        type(
                            exc
                        ).__name__
                    ),
                    "message": str(
                        exc
                    ),
                },
            ) from exc

        if not isinstance(
            result,
            RecommendationResult,
        ):
            # 这是服务器内部 contract violation。
            #
            # 不能用一个临时 WAIT/NO_TRADE 响应掩盖它，
            # 否则会形成第二个 Recommendation authority。
            raise HTTPException(
                status_code=500,
                detail={
                    "error": (
                        "RECOMMENDATION_CONTRACT_VIOLATION"
                    ),
                    "message": (
                        "RecommendationEngine.recommend() "
                        "did not return RecommendationResult"
                    ),
                },
            )

        return result

    return app


__all__ = [
    "API_VERSION",
    "create_app",
]