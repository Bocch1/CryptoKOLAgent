# agent/schemas.py

"""Trading Agent 的统一数据契约。

本模块只定义数据形状、字段归一化与跨层一致性约束，不承担交易决策。

Swing 最新架构的核心对象：
MarketStateSnapshot -> StructureEvent -> SwingCandidate -> EvidenceSnapshot
-> TradePlanBuildResult -> RecommendationResult

职责边界：
- Schema 不根据分数、RR、趋势或任何交易参数决定 ACTIONABLE/WATCH/NO_TRADE。
- EvidenceSnapshot 不包含推荐状态，也不根据 RR 决定状态。
- SwingCandidate 不携带 entry/stop/target/RR；候选机会与交易计划严格分离。
- TradePlan 只保存确定性 planner 生成的执行参数与客观指标。
- RecommendationResult 的 state/action 必须由 RecommendationEngine 显式给出。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cryptokolagent.market_data.window import DataWindow, MarketType


StrategyStyle = Literal[
    "SWING",
    "INTRADAY",
    "SPOT",
]

TradeDirection = Literal[
    "LONG",
    "SHORT",
]

MarketDirection = Literal[
    "LONG",
    "SHORT",
    "NEUTRAL",
]

RecommendationAction = Literal[
    "LONG",
    "SHORT",
    "WAIT",
]

RecommendationState = Literal[
    "NO_TRADE",
    "WATCH",
    "ACTIONABLE",
]

CandidateStage = Literal[
    "DETECTED",
    "DEVELOPING",
    "CONFIRMED",
    "INVALIDATED",
    "EXPIRED",
]

StructureRegime = Literal[
    "TREND",
    "RANGE",
    "TRANSITION",
    "UNKNOWN",
]

VolatilityRegime = Literal[
    "LOW",
    "NORMAL",
    "HIGH",
    "UNKNOWN",
]

StructureEventType = Literal[
                         "SR_TOUCH",
                         "SR_CONFIRMATION",
                         "SR_INVALIDATION",
                         "BOS",
                         "MSS",
                         "BREAKOUT",
                         "RETEST",
                         "RECLAIM",
                         "LIQUIDITY_SWEEP",
                     ]

SwingPlaybook = Literal[
                    "SR_INTERACTION",
                ]

OrderType = Literal[
    "LIMIT",
    "MARKET",
]


SUPPORTED_STRATEGY_STYLES = {
    "SWING",
    "INTRADAY",
    "SPOT",
}

SUPPORTED_MARKET_TYPES = {
    "SPOT",
    "PERPETUAL",
    "OPTION",
    "CFD",
}


STRICT_MODEL_CONFIG = ConfigDict(
    extra="forbid",
    validate_assignment=True,
    str_strip_whitespace=True,
)


def _finite_float(
    value: Any,
    default: float = 0.0,
) -> float:
    try:
        result = float(value)
    except (
        TypeError,
        ValueError,
        OverflowError,
    ):
        return float(default)

    return (
        result
        if math.isfinite(result)
        else float(default)
    )


def _clamp(
    value: Any,
    lower: float = 0.0,
    upper: float = 1.0,
) -> float:
    number = _finite_float(
        value,
        lower,
    )

    return min(
        max(
            number,
            float(lower),
        ),
        float(upper),
    )


def _clean_string_list(
    value: Any,
) -> List[str]:
    if value is None:
        return []

    if isinstance(
        value,
        str,
    ):
        item = value.strip()

        return (
            [item]
            if item
            else []
        )

    if not isinstance(
        value,
        (
            list,
            tuple,
            set,
        ),
    ):
        return []

    result: List[str] = []

    for item in value:
        text = str(
            item
        ).strip()

        if (
            text
            and text not in result
        ):
            result.append(
                text
            )

    return result


def _clean_number_list(
    value: Any,
    *,
    positive_only: bool = True,
) -> List[float]:
    if not isinstance(
        value,
        (
            list,
            tuple,
        ),
    ):
        return []

    result: List[float] = []

    for item in value:
        number = _finite_float(
            item,
            float("nan"),
        )

        if not math.isfinite(
            number
        ):
            continue

        if (
            positive_only
            and number <= 0
        ):
            continue

        result.append(
            number
        )

    return result


def _clean_score_map(
    value: Any,
) -> Dict[str, float]:
    if not isinstance(
        value,
        dict,
    ):
        return {}

    return {
        str(key): _clamp(
            item,
            0.0,
            1.0,
        )
        for key, item in value.items()
        if str(key).strip()
    }


def _normalize_symbol(
    value: Any,
) -> str:
    symbol = str(
        value or ""
    ).strip().upper()

    if not symbol:
        raise ValueError(
            "symbol 不能为空"
        )

    symbol = (
        symbol
        .replace("-", "/")
        .replace(":", "/")
        .replace("_", "/")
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

    parts = [
        part.strip()
        for part in symbol.split("/")
        if part.strip()
    ]

    if len(parts) == 2:
        return (
            f"{parts[0]}"
            f"/{parts[1]}"
        )

    if len(parts) == 1:
        return parts[0]

    raise ValueError(
        f"无法规范化交易标的: {value!r}"
    )


def _normalize_strategy_style(
    value: Any,
) -> str:
    style = str(
        value or ""
    ).upper().strip()

    if style not in (
        SUPPORTED_STRATEGY_STYLES
    ):
        raise ValueError(
            "strategy_style 必须为 "
            "SWING、INTRADAY 或 SPOT"
        )

    return style


def _normalize_market_type(
    value: Any,
    *,
    strategy_style: str,
) -> str:
    if (
        value is None
        or str(value).strip() == ""
    ):
        return (
            "SPOT"
            if strategy_style == "SPOT"
            else "PERPETUAL"
        )

    market_type = str(
        value
    ).upper().strip()

    if market_type not in (
        SUPPORTED_MARKET_TYPES
    ):
        raise ValueError(
            "market_type 不在支持的产品类型中"
        )

    return market_type


class RiskMetrics(BaseModel):
    """确定性风险计算结果。

    本模型只承载风险计算结果，
    不决定是否推荐交易。
    """

    model_config = STRICT_MODEL_CONFIG

    risk_budget_usd: float = Field(
        0.0,
        ge=0.0,
    )

    risk_pct: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
    )

    risk_pct_display: float = Field(
        0.0,
        ge=0.0,
    )

    position_quantity: float = Field(
        0.0,
        ge=0.0,
    )

    notional_usd: float = Field(
        0.0,
        ge=0.0,
    )

    required_margin_usd: float = Field(
        0.0,
        ge=0.0,
    )

    selected_leverage: int = Field(
        0,
        ge=0,
    )

    max_safe_leverage: float = Field(
        0.0,
        ge=0.0,
    )

    initial_stop_distance: float = Field(
        0.0,
        ge=0.0,
    )

    actual_stop_risk_usd: float = Field(
        0.0,
        ge=0.0,
    )

    estimated_cost_usd: float = Field(
        0.0,
        ge=0.0,
    )

    estimated_liquidation_price: Optional[
        float
    ] = None

    is_liquidation_safe: bool = False

    margin_mode: str = "ISOLATED"

    market_type: MarketType = (
        "PERPETUAL"
    )

    note: str = ""

    rejection_reason: str = ""

    @model_validator(
        mode="before"
    )
    @classmethod
    def normalize_fields(
        cls,
        data: Any,
    ) -> Any:
        if data is None:
            return {}

        if not isinstance(
            data,
            dict,
        ):
            return data

        cleaned = dict(
            data
        )

        numeric_nonnegative = (
            "risk_budget_usd",
            "risk_pct_display",
            "position_quantity",
            "notional_usd",
            "required_margin_usd",
            "max_safe_leverage",
            "initial_stop_distance",
            "actual_stop_risk_usd",
            "estimated_cost_usd",
        )

        for name in (
            numeric_nonnegative
        ):
            cleaned[name] = max(
                _finite_float(
                    cleaned.get(
                        name
                    ),
                    0.0,
                ),
                0.0,
            )

        risk_pct = max(
            _finite_float(
                cleaned.get(
                    "risk_pct"
                ),
                0.0,
            ),
            0.0,
        )

        if risk_pct > 1.0:
            risk_pct /= 100.0

        cleaned[
            "risk_pct"
        ] = min(
            risk_pct,
            1.0,
        )

        leverage = _finite_float(
            cleaned.get(
                "selected_leverage"
            ),
            0.0,
        )

        cleaned[
            "selected_leverage"
        ] = max(
            int(
                round(
                    leverage
                )
            ),
            0,
        )

        liquidation = cleaned.get(
            "estimated_liquidation_price"
        )

        if liquidation in (
            None,
            "",
        ):
            cleaned[
                "estimated_liquidation_price"
            ] = None
        else:
            value = _finite_float(
                liquidation,
                float("nan"),
            )

            cleaned[
                "estimated_liquidation_price"
            ] = (
                value
                if math.isfinite(
                    value
                )
                else None
            )

        safe_flag = cleaned.get(
            "is_liquidation_safe",
            False,
        )

        if isinstance(
            safe_flag,
            str,
        ):
            safe_flag = (
                safe_flag
                .strip()
                .lower()
                in {
                    "1",
                    "true",
                    "yes",
                    "safe",
                    "是",
                }
            )

        cleaned[
            "is_liquidation_safe"
        ] = bool(
            safe_flag
        )

        cleaned[
            "margin_mode"
        ] = str(
            cleaned.get(
                "margin_mode"
            )
            or "ISOLATED"
        ).upper()

        market_type = str(
            cleaned.get(
                "market_type"
            )
            or "PERPETUAL"
        ).upper()

        cleaned[
            "market_type"
        ] = market_type

        cleaned[
            "note"
        ] = str(
            cleaned.get(
                "note"
            )
            or ""
        )

        cleaned[
            "rejection_reason"
        ] = str(
            cleaned.get(
                "rejection_reason"
            )
            or ""
        )

        return cleaned


class RecommendationRequest(
    BaseModel
):
    """统一推荐请求。

    WATCH 是 Candidate 生命周期的一等状态，
    不允许由入口参数决定是否创建或删除。

    如果展示层需要隐藏 WATCH，
    必须在 RecommendationResult 已经生成后处理。
    """

    model_config = STRICT_MODEL_CONFIG

    symbol: str

    strategy_style: StrategyStyle = (
        "SWING"
    )

    market_type: MarketType = (
        "PERPETUAL"
    )

    as_of: Optional[str] = None

    account_equity: float = Field(
        10000.0,
        gt=0.0,
    )

    refresh_data: bool = True

    @model_validator(
        mode="before"
    )
    @classmethod
    def normalize_request(
        cls,
        data: Any,
    ) -> Any:
        if not isinstance(
            data,
            dict,
        ):
            return data

        cleaned = dict(
            data
        )

        cleaned[
            "symbol"
        ] = _normalize_symbol(
            cleaned.get(
                "symbol"
            )
        )

        style = (
            _normalize_strategy_style(
                cleaned.get(
                    "strategy_style"
                )
                or "SWING"
            )
        )

        cleaned[
            "strategy_style"
        ] = style

        cleaned[
            "market_type"
        ] = _normalize_market_type(
            cleaned.get(
                "market_type"
            ),
            strategy_style=style,
        )

        return cleaned


class MarketSnapshot(BaseModel):
    """RecommendationEngine 使用的行情窗口元数据。

    不直接携带 DataFrame。
    """

    model_config = STRICT_MODEL_CONFIG

    symbol: str

    as_of: Optional[
        str
    ] = None

    data_status: str = (
        "READY"
    )

    windows: Dict[
        str,
        DataWindow,
    ] = Field(
        default_factory=dict
    )

    warnings: List[
        str
    ] = Field(
        default_factory=list
    )


class MarketStateSnapshot(
    BaseModel
):
    """市场状态的多维上下文。

    市场状态不是：
        TREND / RANGE / HIGH_VOL / LOW_VOL / TRANSITION
    的单一五选一分类。

    趋势结构、方向、波动率、压缩、扩张和转换概率
    分别表达。
    """

    model_config = STRICT_MODEL_CONFIG

    timeframe: str

    as_of: str

    structure_regime: StructureRegime = (
        "UNKNOWN"
    )

    direction: MarketDirection = (
        "NEUTRAL"
    )

    trend_strength: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
    )

    range_strength: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
    )

    volatility_regime: VolatilityRegime = (
        "UNKNOWN"
    )

    volatility_percentile: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
    )

    compression_score: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
    )

    expansion_score: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
    )

    transition_score: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
    )

    confidence: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
    )

    insufficient_context: bool = (
        False
    )

    diagnostics: Dict[
        str,
        Any,
    ] = Field(
        default_factory=dict
    )

    @model_validator(
        mode="before"
    )
    @classmethod
    def normalize_scores(
        cls,
        data: Any,
    ) -> Any:
        if not isinstance(
            data,
            dict,
        ):
            return data

        cleaned = dict(
            data
        )

        for name in (
            "trend_strength",
            "range_strength",
            "volatility_percentile",
            "compression_score",
            "expansion_score",
            "transition_score",
            "confidence",
        ):
            cleaned[
                name
            ] = _clamp(
                cleaned.get(
                    name
                ),
                0.0,
                1.0,
            )

        return cleaned


class StructureEvent(BaseModel):
    """结构事件只回答“发生了什么”。

    本对象不能：
    - 根据 RR 删除事件
    - 根据趋势一致性删除事件
    - 决定 WATCH / ACTIONABLE
    - 生成最终 TradePlan
    """

    model_config = STRICT_MODEL_CONFIG

    event_id: str

    event_type: StructureEventType

    symbol: str

    timeframe: str

    direction: TradeDirection

    occurred_at: str

    level: Optional[
        float
    ] = Field(
        None,
        gt=0.0,
    )

    anchor_time: Optional[
        str
    ] = None

    anchor_level: Optional[
        float
    ] = Field(
        None,
        gt=0.0,
    )

    invalidation_level: Optional[
        float
    ] = Field(
        None,
        gt=0.0,
    )

    metrics: Dict[
        str,
        float,
    ] = Field(
        default_factory=dict
    )

    details: Dict[
        str,
        Any,
    ] = Field(
        default_factory=dict
    )

    @model_validator(
        mode="before"
    )
    @classmethod
    def normalize_metrics(
        cls,
        data: Any,
    ) -> Any:
        if not isinstance(
            data,
            dict,
        ):
            return data

        cleaned = dict(
            data
        )

        metrics = cleaned.get(
            "metrics"
        )

        if isinstance(
            metrics,
            dict,
        ):
            normalized: Dict[
                str,
                float,
            ] = {}

            for (
                key,
                value,
            ) in metrics.items():
                number = (
                    _finite_float(
                        value,
                        float("nan"),
                    )
                )

                if math.isfinite(
                    number
                ):
                    normalized[
                        str(key)
                    ] = number

            cleaned[
                "metrics"
            ] = normalized

        else:
            cleaned[
                "metrics"
            ] = {}

        return cleaned


class EvidenceSnapshot(BaseModel):
    """Candidate 的证据评分。

    这里故意不存在：
    - state
    - ACTIONABLE
    - WATCH
    - minimum_required_rr
    - risk_reward_ratio

    Evidence 层只描述证据强弱，
    不决定是否执行交易。
    """

    model_config = STRICT_MODEL_CONFIG

    total_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
    )

    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
    )

    components: Dict[
        str,
        float,
    ] = Field(
        default_factory=dict
    )

    evidence: List[
        str
    ] = Field(
        default_factory=list
    )

    warnings: List[
        str
    ] = Field(
        default_factory=list
    )

    scored_at: Optional[
        str
    ] = None

    scorer_version: Optional[
        str
    ] = None

    @model_validator(
        mode="before"
    )
    @classmethod
    def normalize_evidence(
        cls,
        data: Any,
    ) -> Any:
        if not isinstance(
            data,
            dict,
        ):
            return data

        cleaned = dict(
            data
        )

        cleaned[
            "total_score"
        ] = _clamp(
            cleaned.get(
                "total_score"
            ),
            0.0,
            1.0,
        )

        cleaned[
            "confidence"
        ] = _clamp(
            cleaned.get(
                "confidence"
            ),
            0.0,
            1.0,
        )

        cleaned[
            "components"
        ] = _clean_score_map(
            cleaned.get(
                "components"
            )
        )

        cleaned[
            "evidence"
        ] = _clean_string_list(
            cleaned.get(
                "evidence"
            )
        )

        cleaned[
            "warnings"
        ] = _clean_string_list(
            cleaned.get(
                "warnings"
            )
        )

        return cleaned


class SignalCandidate(BaseModel):
    """所有策略 Candidate 的最小公共契约。

    Candidate 表达：
    - 市场机会
    - 生命周期
    - 方向
    - Evidence

    Candidate 不包含：
    - entry
    - stop
    - target
    - RR
    - 最终 recommendation state
    """

    model_config = STRICT_MODEL_CONFIG

    candidate_id: str

    symbol: str

    strategy_style: StrategyStyle

    market_type: MarketType

    direction: TradeDirection

    stage: CandidateStage

    created_at: str

    updated_at: str

    expires_at: Optional[
        str
    ] = None

    evidence: Optional[
        EvidenceSnapshot
    ] = None

    reason_codes: List[
        str
    ] = Field(
        default_factory=list
    )

    strategy_version: Optional[
        str
    ] = None

    data_as_of: Optional[
        str
    ] = None

    @model_validator(
        mode="before"
    )
    @classmethod
    def normalize_candidate(
        cls,
        data: Any,
    ) -> Any:
        if not isinstance(
            data,
            dict,
        ):
            return data

        cleaned = dict(
            data
        )

        cleaned[
            "symbol"
        ] = _normalize_symbol(
            cleaned.get(
                "symbol"
            )
        )

        style_value = cleaned.get(
            "strategy_style"
        )

        if not style_value:
            default_style = (
                cls.model_fields[
                    "strategy_style"
                ].default
            )

            style_value = (
                default_style
                if isinstance(
                    default_style,
                    str,
                )
                else None
            )

        cleaned[
            "strategy_style"
        ] = (
            _normalize_strategy_style(
                style_value
            )
        )

        cleaned[
            "market_type"
        ] = _normalize_market_type(
            cleaned.get(
                "market_type"
            ),
            strategy_style=cleaned[
                "strategy_style"
            ],
        )

        cleaned[
            "reason_codes"
        ] = _clean_string_list(
            cleaned.get(
                "reason_codes"
            )
        )

        return cleaned


class SwingCandidate(
    SignalCandidate
):
    """Swing 机会的正式生命周期对象。"""

    strategy_style: Literal[
        "SWING"
    ] = "SWING"

    signal_timeframe: str = "4H"

    playbook: SwingPlaybook

    anchor_level: Optional[
        float
    ] = Field(
        None,
        gt=0.0,
    )

    invalidation_level: Optional[
        float
    ] = Field(
        None,
        gt=0.0,
    )

    market_state: Dict[
        str,
        MarketStateSnapshot,
    ] = Field(
        default_factory=dict
    )

    events: List[
        StructureEvent
    ] = Field(
        default_factory=list
    )

    invalidation_reason: str = ""

    @model_validator(
        mode="after"
    )
    def validate_lifecycle(
        self,
    ) -> "SwingCandidate":
        if (
            self.stage
            == "INVALIDATED"
            and not self.invalidation_reason
        ):
            raise ValueError(
                "INVALIDATED candidate "
                "必须提供 invalidation_reason"
            )

        if (
            self.stage
            not in {
                "INVALIDATED",
                "EXPIRED",
            }
            and self.invalidation_reason
        ):
            raise ValueError(
                "只有 INVALIDATED/EXPIRED "
                "candidate 可以携带 "
                "invalidation_reason"
            )

        return self


class TradePlanMetrics(BaseModel):
    """Planner 计算出的客观执行指标。

    不包含推荐状态，
    不决定 WATCH/ACTIONABLE。
    """

    model_config = STRICT_MODEL_CONFIG

    initial_risk_distance: float = Field(
        ...,
        gt=0.0,
    )

    target_distance: float = Field(
        ...,
        ge=0.0,
    )

    gross_rr: float = Field(
        ...,
        ge=0.0,
    )

    net_rr: float = Field(
        ...,
        ge=0.0,
    )

    estimated_cost_usd: float = Field(
        0.0,
        ge=0.0,
    )

    stop_atr_multiple: Optional[
        float
    ] = Field(
        None,
        ge=0.0,
    )

    target_space_score: Optional[
        float
    ] = Field(
        None,
        ge=0.0,
        le=1.0,
    )


class TradeAction(BaseModel):
    """确定性 Planner 生成的执行参数。

    不包含：
    - signal_state
    - quality_score
    - quality_components
    - evidence
    - Candidate 生命周期

    这些字段分别属于 Candidate、
    Evidence 和 Recommendation 层。
    """

    model_config = STRICT_MODEL_CONFIG

    action: TradeDirection

    strategy_style: StrategyStyle

    order_type: OrderType = (
        "LIMIT"
    )

    entry_zone: List[
        float
    ] = Field(
        default_factory=list
    )

    entry_target: float = Field(
        ...,
        gt=0.0,
    )

    entry_mode: str

    stop_loss: float = Field(
        ...,
        gt=0.0,
    )

    take_profit_targets: List[
        float
    ] = Field(
        default_factory=list
    )

    invalidation_condition: str

    risk_reward_ratio: float = Field(
        ...,
        ge=0.0,
    )

    market_type: MarketType

    margin_mode: str = (
        "ISOLATED"
    )

    leverage: Optional[
        float
    ] = Field(
        None,
        gt=0.0,
    )

    execution_source: str = (
        "DETERMINISTIC_PLANNER"
    )

    @model_validator(
        mode="before"
    )
    @classmethod
    def normalize_action(
        cls,
        data: Any,
    ) -> Any:
        if not isinstance(
            data,
            dict,
        ):
            return data

        cleaned = dict(
            data
        )

        if "action" in cleaned:
            cleaned[
                "action"
            ] = str(
                cleaned[
                    "action"
                ]
            ).upper().strip()

        if (
            "strategy_style"
            in cleaned
        ):
            cleaned[
                "strategy_style"
            ] = (
                _normalize_strategy_style(
                    cleaned[
                        "strategy_style"
                    ]
                )
            )

        if "market_type" in cleaned:
            cleaned[
                "market_type"
            ] = _normalize_market_type(
                cleaned[
                    "market_type"
                ],
                strategy_style=(
                    cleaned.get(
                        "strategy_style",
                        "SWING",
                    )
                ),
            )

        if (
            "order_type"
            in cleaned
        ):
            cleaned[
                "order_type"
            ] = str(
                cleaned[
                    "order_type"
                ]
            ).upper().strip()

        cleaned[
            "entry_zone"
        ] = _clean_number_list(
            cleaned.get(
                "entry_zone"
            )
        )

        cleaned[
            "take_profit_targets"
        ] = _clean_number_list(
            cleaned.get(
                "take_profit_targets"
            )
        )

        for name in (
            "entry_target",
            "stop_loss",
            "risk_reward_ratio",
            "leverage",
        ):
            if (
                name not in cleaned
                or cleaned[
                    name
                ] in (
                    None,
                    "",
                )
            ):
                continue

            value = _finite_float(
                cleaned[
                    name
                ],
                float("nan"),
            )

            cleaned[
                name
            ] = (
                value
                if math.isfinite(
                    value
                )
                else None
            )

        cleaned[
            "entry_mode"
        ] = str(
            cleaned.get(
                "entry_mode"
            )
            or ""
        ).upper().strip()

        cleaned[
            "invalidation_condition"
        ] = str(
            cleaned.get(
                "invalidation_condition"
            )
            or ""
        ).strip()

        cleaned[
            "margin_mode"
        ] = str(
            cleaned.get(
                "margin_mode"
            )
            or "ISOLATED"
        ).upper()

        cleaned[
            "execution_source"
        ] = str(
            cleaned.get(
                "execution_source"
            )
            or "DETERMINISTIC_PLANNER"
        ).upper()

        return cleaned

    @model_validator(
        mode="after"
    )
    def validate_geometry(
        self,
    ) -> "TradeAction":
        if not self.entry_zone:
            raise ValueError(
                "TradeAction.entry_zone "
                "不能为空"
            )

        if not (
            self.take_profit_targets
        ):
            raise ValueError(
                "TradeAction.take_profit_targets "
                "不能为空"
            )

        low = min(
            self.entry_zone
        )

        high = max(
            self.entry_zone
        )

        if not (
            low
            <= self.entry_target
            <= high
        ):
            raise ValueError(
                "entry_target 必须位于 "
                "entry_zone 内"
            )

        if (
            self.action
            == "LONG"
        ):
            if (
                self.stop_loss
                >= self.entry_target
            ):
                raise ValueError(
                    "LONG stop_loss 必须低于 "
                    "entry_target"
                )

            if not any(
                target
                > self.entry_target
                for target
                in self.take_profit_targets
            ):
                raise ValueError(
                    "LONG 至少需要一个高于 "
                    "entry_target 的目标"
                )

        else:
            if (
                self.stop_loss
                <= self.entry_target
            ):
                raise ValueError(
                    "SHORT stop_loss 必须高于 "
                    "entry_target"
                )

            if not any(
                target
                < self.entry_target
                for target
                in self.take_profit_targets
            ):
                raise ValueError(
                    "SHORT 至少需要一个低于 "
                    "entry_target 的目标"
                )

        return self


class TradePlan(BaseModel):
    """Planner 成功构建后的确定性交易计划。"""

    model_config = STRICT_MODEL_CONFIG

    symbol: str

    timestamp: str

    strategy_version: str

    data_as_of: Optional[
        str
    ] = None

    candidate_id: str

    plan: TradeAction

    metrics: TradePlanMetrics

    risk_metrics: Optional[
        RiskMetrics
    ] = None

    @model_validator(
        mode="before"
    )
    @classmethod
    def normalize_plan(
        cls,
        data: Any,
    ) -> Any:
        if not isinstance(
            data,
            dict,
        ):
            return data

        cleaned = dict(
            data
        )

        cleaned[
            "symbol"
        ] = _normalize_symbol(
            cleaned.get(
                "symbol"
            )
        )

        return cleaned


class TradePlanBuildResult(
    BaseModel
):
    """Planner 的结构化返回值。

    plan=None：
        当前 Candidate 无法构造有效 TradePlan。

    reason_codes：
        只解释为什么当前无法构造计划。

    Planner 在这里不决定：
        WATCH
        ACTIONABLE
        NO_TRADE
    """

    model_config = STRICT_MODEL_CONFIG

    candidate_id: str

    plan: Optional[
        TradePlan
    ] = None

    reason_codes: List[
        str
    ] = Field(
        default_factory=list
    )

    diagnostics: Dict[
        str,
        Any,
    ] = Field(
        default_factory=dict
    )

    @model_validator(
        mode="before"
    )
    @classmethod
    def normalize_reasons(
        cls,
        data: Any,
    ) -> Any:
        if not isinstance(
            data,
            dict,
        ):
            return data

        cleaned = dict(
            data
        )

        cleaned[
            "reason_codes"
        ] = _clean_string_list(
            cleaned.get(
                "reason_codes"
            )
        )

        return cleaned

    @model_validator(
        mode="after"
    )
    def validate_build_result(
        self,
    ) -> "TradePlanBuildResult":
        if (
            self.plan is None
            and not self.reason_codes
        ):
            raise ValueError(
                "plan=None 时必须提供 "
                "reason_codes"
            )

        if (
            self.plan is not None
            and self.plan.candidate_id
            != self.candidate_id
        ):
            raise ValueError(
                "TradePlan.candidate_id "
                "与 build result 不一致"
            )

        return self


CandidateModel = Union[
    SwingCandidate,
    SignalCandidate,
]


class RecommendationResult(
    BaseModel
):
    """RecommendationEngine 的唯一最终业务结果。

    state/action 必须由 RecommendationEngine
    显式产生。

    Schema 只验证结果的一致性，
    不根据：
    - score
    - RR
    - trend
    - target space
    - volatility

    自动升级或降级 recommendation state。
    """

    model_config = STRICT_MODEL_CONFIG

    request: RecommendationRequest

    state: RecommendationState

    action: RecommendationAction

    candidate: Optional[
        CandidateModel
    ] = None

    plan: Optional[
        TradePlan
    ] = None

    market_snapshot: Optional[
        MarketSnapshot
    ] = None

    reason_codes: List[
        str
    ] = Field(
        default_factory=list
    )

    message: str = ""

    explanation: str = ""

    generated_at: str

    warnings: List[
        str
    ] = Field(
        default_factory=list
    )

    @model_validator(
        mode="before"
    )
    @classmethod
    def normalize_result(
        cls,
        data: Any,
    ) -> Any:
        if not isinstance(
            data,
            dict,
        ):
            return data

        cleaned = dict(
            data
        )

        if "state" in cleaned:
            cleaned[
                "state"
            ] = str(
                cleaned[
                    "state"
                ]
            ).upper().strip()

        if "action" in cleaned:
            cleaned[
                "action"
            ] = str(
                cleaned[
                    "action"
                ]
            ).upper().strip()

        cleaned[
            "reason_codes"
        ] = _clean_string_list(
            cleaned.get(
                "reason_codes"
            )
        )

        cleaned[
            "warnings"
        ] = _clean_string_list(
            cleaned.get(
                "warnings"
            )
        )

        return cleaned

    @model_validator(
        mode="after"
    )
    def validate_consistency(
        self,
    ) -> "RecommendationResult":
        if (
            self.state
            == "ACTIONABLE"
        ):
            if self.action not in {
                "LONG",
                "SHORT",
            }:
                raise ValueError(
                    "ACTIONABLE recommendation "
                    "必须是 LONG 或 SHORT"
                )

            if self.candidate is None:
                raise ValueError(
                    "ACTIONABLE recommendation "
                    "必须包含 candidate"
                )

            if (
                self.candidate.stage
                != "CONFIRMED"
            ):
                raise ValueError(
                    "ACTIONABLE recommendation "
                    "的 candidate 必须为 "
                    "CONFIRMED"
                )

            if self.plan is None:
                raise ValueError(
                    "ACTIONABLE recommendation "
                    "必须包含 TradePlan"
                )

            if (
                self.plan.candidate_id
                != self.candidate.candidate_id
            ):
                raise ValueError(
                    "Recommendation candidate "
                    "与 TradePlan candidate_id "
                    "不一致"
                )

            if (
                self.action
                != self.plan.plan.action
            ):
                raise ValueError(
                    "Recommendation action "
                    "与 TradePlan action 不一致"
                )

            if (
                self.action
                != self.candidate.direction
            ):
                raise ValueError(
                    "Recommendation action "
                    "与 Candidate direction "
                    "不一致"
                )

        elif (
            self.state
            == "WATCH"
        ):
            if self.candidate is None:
                raise ValueError(
                    "WATCH recommendation "
                    "必须包含 candidate"
                )

            if (
                self.candidate.stage
                in {
                    "INVALIDATED",
                    "EXPIRED",
                }
            ):
                raise ValueError(
                    "INVALIDATED/EXPIRED "
                    "candidate 不能处于 WATCH"
                )

            if (
                self.action
                != self.candidate.direction
            ):
                raise ValueError(
                    "WATCH action 必须与 "
                    "Candidate direction 一致"
                )

            if (
                self.plan is not None
                and self.plan.candidate_id
                != self.candidate.candidate_id
            ):
                raise ValueError(
                    "WATCH TradePlan 必须属于 "
                    "同一个 Candidate"
                )

        else:
            if (
                self.action
                != "WAIT"
            ):
                raise ValueError(
                    "NO_TRADE recommendation "
                    "的 action 必须为 WAIT"
                )

            if self.plan is not None:
                raise ValueError(
                    "NO_TRADE recommendation "
                    "不应携带可执行 TradePlan"
                )

        return self


__all__ = [
    "StrategyStyle",
    "MarketType",
    "TradeDirection",
    "MarketDirection",
    "RecommendationAction",
    "RecommendationState",
    "CandidateStage",
    "StructureRegime",
    "VolatilityRegime",
    "StructureEventType",
    "SwingPlaybook",
    "OrderType",
    "SUPPORTED_STRATEGY_STYLES",
    "SUPPORTED_MARKET_TYPES",
    "RiskMetrics",
    "RecommendationRequest",
    "DataWindow",
    "MarketSnapshot",
    "MarketStateSnapshot",
    "StructureEvent",
    "EvidenceSnapshot",
    "SignalCandidate",
    "SwingCandidate",
    "TradePlanMetrics",
    "TradeAction",
    "TradePlan",
    "TradePlanBuildResult",
    "RecommendationResult",
]