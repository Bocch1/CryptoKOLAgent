# engine/recommendation_engine.py

"""Unified Recommendation Authority.

这是整个交易系统中唯一允许产生最终 Recommendation State 的模块。

最新 Swing 主链：

Market Data
    ↓
Swing Features
    ↓
SwingScreener
    ↓
SwingCandidate
    ↓
EvidenceSnapshot
    ↓
SwingTradePlanner
    ↓
TradePlanBuildResult
    ↓
RecommendationEngine
    ↓
NO_TRADE / WATCH / ACTIONABLE
    ↓
KOLBrain explanation only

严格职责边界：

RecommendationEngine 可以：
- 调用 MarketDataManager 获取数据；
- 调用 SwingScreener 获取 Candidate；
- 调用 SwingTradePlanner 构造 TradePlan；
- 根据 Candidate lifecycle、Evidence、Plan feasibility
  产生最终 Recommendation State；
- 在多个 Candidate 中选择当前最值得返回的机会；
- 调用 Brain 生成说明文本。

只有 RecommendationEngine 可以：
- 输出 NO_TRADE；
- 输出 WATCH；
- 输出 ACTIONABLE。

严格禁止：
- Brain 改变交易决策；
- Screener 决定 WATCH/ACTIONABLE；
- Scorer 决定 WATCH/ACTIONABLE；
- Planner 决定 WATCH/ACTIONABLE；
- Formatter 决定 WATCH/ACTIONABLE；
- Backtest 自己构造 Swing Plan；
- 缺失 state 时默认 ACTIONABLE；
- 从旧 market_context dict 重新拼 Candidate；
- include_watch 控制 Candidate 是否存在；
- 旧 deterministic_trade_setup 路径；
- SignalCandidate 中混入 Entry / Stop / Target / RR。

注意：
当前本次重构只完成 Swing 最新架构。
INTRADAY / SPOT 后续应分别迁移到相同 Recommendation Contract，
在迁移完成以前，本模块不会偷偷回退到旧交易逻辑。
"""

from __future__ import annotations

from datetime import datetime, timezone
import inspect
from typing import Any, Dict, Iterable, Mapping, Optional

import pandas as pd

from agent.brain import KOLBrain
from agent.schemas import (
    MarketSnapshot,
    RecommendationRequest,
    RecommendationResult,
    SwingCandidate,
    TradePlan,
    TradePlanBuildResult,
)
from cryptokolagent.market_data.market_manager import (
    MarketDataManager,
)
from cryptokolagent.market_data.providers.legacy_factory import (
    create_market_data_provider,
)
from cryptokolagent.analysis.indicators.swing_features import (
    build_swing_features,
)
from cryptokolagent.strategies.swing.trade_planner import (
    SwingTradePlanner,
)
from cryptokolagent.strategies.swing.candidate_screener import (
    SwingScreener,
)

try:
    from config.settings import settings
except Exception:
    settings = None


RECOMMENDATION_ENGINE_VERSION = (
    "recommendation-engine-2026-10-v5"
)


# ---------------------------------------------------------------------------
# Settings helpers
# ---------------------------------------------------------------------------


def _setting(
    name: str,
    default: Any,
) -> Any:
    if settings is None:
        return default

    return getattr(
        settings,
        name,
        default,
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

    return (
        number
        if pd.notna(
            number
        )
        and number
        not in {
            float("inf"),
            float("-inf"),
        }
        else float(
            default
        )
    )


def _clamp(
    value: Any,
    lower: float = 0.0,
    upper: float = 1.0,
) -> float:
    number = _finite(
        value,
        lower,
    )

    return min(
        max(
            number,
            lower,
        ),
        upper,
    )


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


# ---------------------------------------------------------------------------
# RecommendationEngine
# ---------------------------------------------------------------------------


class RecommendationEngine:
    """Single Source of Truth for Recommendation State."""

    TIMEFRAMES = {
        "SWING": (
            "4h",
            "1d",
        ),
        "INTRADAY": (
            "15m",
            "1h",
            "4h",
            "1d",
        ),
        "SPOT": (
            "15m",
            "1h",
            "4h",
            "1d",
        ),
    }

    def __init__(
        self,
        *,
        data_manager: Optional[
            MarketDataManager
        ] = None,
        swing_screener: Optional[
            SwingScreener
        ] = None,
        swing_planner: Optional[
            SwingTradePlanner
        ] = None,
        brain: Optional[
            KOLBrain
        ] = None,
        minimum_swing_evidence_score: Optional[
            float
        ] = None,
        minimum_swing_net_rr: Optional[
            float
        ] = None,
    ) -> None:
        self._owns_data_manager = (
            data_manager is None
        )

        self.data_manager = (
            data_manager
            or MarketDataManager(
                provider=(
                    create_market_data_provider()
                )
            )
        )

        self.swing_screener = (
            swing_screener
            or SwingScreener()
        )

        configured_evidence = (
            _setting(
                "SWING_MIN_EVIDENCE_SCORE",
                0.60,
            )
            if minimum_swing_evidence_score
            is None
            else minimum_swing_evidence_score
        )

        self.minimum_swing_evidence_score = (
            _clamp(
                configured_evidence,
                0.0,
                1.0,
            )
        )

        self.swing_planner = (
            swing_planner
            or SwingTradePlanner(
                minimum_net_rr=(
                    minimum_swing_net_rr
                )
            )
        )

        self.brain = (
            brain
            or KOLBrain()
        )

    # ------------------------------------------------------------------
    # Market data
    # ------------------------------------------------------------------

    def _prepare_market_provider(
        self,
        market_type: str,
    ) -> None:
        """根据 request market_type 配置默认 Provider。

        外部注入 MarketDataManager 时，
        RecommendationEngine 不修改其 Provider。
        """

        if not (
            self._owns_data_manager
        ):
            return

        normalized = str(
            market_type
            or "PERPETUAL"
        ).upper().strip()

        if normalized == "FUTURES":
            normalized = (
                "PERPETUAL"
            )

        self.data_manager.provider = (
            create_market_data_provider(
                normalized
            )
        )

    @staticmethod
    def _frame_as_of(
        frames: Mapping[
            str,
            Any,
        ],
    ) -> Optional[str]:
        """从已关闭行情中确定决策时刻。

        这里只用于 metadata，
        不参与信号计算。
        """

        timestamps: list[
            pd.Timestamp
        ] = []

        for frame in (
            frames.values()
        ):
            if (
                not isinstance(
                    frame,
                    pd.DataFrame,
                )
                or frame.empty
            ):
                continue

            column = None

            if (
                "close_time"
                in frame.columns
            ):
                column = (
                    "close_time"
                )

            elif (
                "datetime"
                in frame.columns
            ):
                column = (
                    "datetime"
                )

            if column is None:
                continue

            parsed = pd.to_datetime(
                frame[
                    column
                ].iloc[-1],
                errors="coerce",
                utc=True,
            )

            if pd.isna(
                parsed
            ):
                continue

            timestamps.append(
                pd.Timestamp(
                    parsed
                )
            )

        if not timestamps:
            return None

        latest = max(
            timestamps
        )

        return latest.isoformat()

    @classmethod
    def _resolve_as_of(
        cls,
        *,
        request: RecommendationRequest,
        frames: Mapping[
            str,
            Any,
        ],
        snapshot: Optional[
            MarketSnapshot
        ],
    ) -> str:
        if (
            snapshot is not None
            and snapshot.as_of
        ):
            return str(
                snapshot.as_of
            )

        if request.as_of:
            return str(
                request.as_of
            )

        frame_time = (
            cls._frame_as_of(
                frames
            )
        )

        if frame_time:
            return frame_time

        # 只有完全没有时间信息时才使用 wall clock。
        # 历史回测正常情况下不会走到这里。
        return datetime.now(
            timezone.utc
        ).isoformat()

    @staticmethod
    def _ensure_snapshot(
        request: RecommendationRequest,
        *,
        snapshot: Optional[
            MarketSnapshot
        ],
        as_of: str,
    ) -> MarketSnapshot:
        if snapshot is None:
            return MarketSnapshot(
                symbol=(
                    request.symbol
                ),
                as_of=(
                    as_of
                ),
                data_status="READY",
            )

        if snapshot.as_of:
            return snapshot

        return snapshot.model_copy(
            update={
                "as_of": (
                    as_of
                )
            },
            deep=True,
        )

    # ------------------------------------------------------------------
    # Recommendation result construction
    # ------------------------------------------------------------------

    def _finalize(
        self,
        result: RecommendationResult,
    ) -> RecommendationResult:
        """Explanation 是 Recommendation 之后的只读步骤。"""

        if self.brain is None:
            return result

        try:
            return (
                self.brain
                .attach_explanation(
                    result
                )
            )

        except Exception:
            # Explanation 失败绝不能改变交易结果。
            return result

    def _no_trade(
        self,
        *,
        request: RecommendationRequest,
        snapshot: MarketSnapshot,
        generated_at: str,
        reason_codes: Iterable[str],
        message: str,
        warnings: Optional[
            Iterable[str]
        ] = None,
    ) -> RecommendationResult:
        result = (
            RecommendationResult(
                request=(
                    request
                ),
                state="NO_TRADE",
                action="WAIT",
                candidate=None,
                plan=None,
                market_snapshot=(
                    snapshot
                ),
                reason_codes=(
                    _dedupe(
                        reason_codes
                    )
                ),
                message=(
                    message
                ),
                generated_at=(
                    generated_at
                ),
                warnings=(
                    _dedupe(
                        warnings
                        or []
                    )
                ),
            )
        )

        return self._finalize(
            result
        )

    def _watch(
        self,
        *,
        request: RecommendationRequest,
        snapshot: MarketSnapshot,
        generated_at: str,
        candidate: SwingCandidate,
        reason_codes: Iterable[str],
        message: str,
        plan: Optional[
            TradePlan
        ] = None,
        warnings: Optional[
            Iterable[str]
        ] = None,
    ) -> RecommendationResult:
        result = (
            RecommendationResult(
                request=(
                    request
                ),
                state="WATCH",
                action=(
                    candidate.direction
                ),
                candidate=(
                    candidate
                ),
                plan=(
                    plan
                ),
                market_snapshot=(
                    snapshot
                ),
                reason_codes=(
                    _dedupe(
                        reason_codes
                    )
                ),
                message=(
                    message
                ),
                generated_at=(
                    generated_at
                ),
                warnings=(
                    _dedupe(
                        warnings
                        or []
                    )
                ),
            )
        )

        return self._finalize(
            result
        )

    def _actionable(
        self,
        *,
        request: RecommendationRequest,
        snapshot: MarketSnapshot,
        generated_at: str,
        candidate: SwingCandidate,
        plan: TradePlan,
        reason_codes: Iterable[str],
        warnings: Optional[
            Iterable[str]
        ] = None,
    ) -> RecommendationResult:
        result = (
            RecommendationResult(
                request=(
                    request
                ),
                state="ACTIONABLE",
                action=(
                    candidate.direction
                ),
                candidate=(
                    candidate
                ),
                plan=(
                    plan
                ),
                market_snapshot=(
                    snapshot
                ),
                reason_codes=(
                    _dedupe(
                        reason_codes
                    )
                ),
                message=(
                    "Candidate 已确认，"
                    "Evidence 与执行计划均满足"
                    "当前 Swing 推荐要求。"
                ),
                generated_at=(
                    generated_at
                ),
                warnings=(
                    _dedupe(
                        warnings
                        or []
                    )
                ),
            )
        )

        return self._finalize(
            result
        )

    # ------------------------------------------------------------------
    # Candidate ranking
    # ------------------------------------------------------------------

    @staticmethod
    def _stage_rank(
        stage: str,
    ) -> int:
        ranking = {
            "CONFIRMED": 3,
            "DEVELOPING": 2,
            "DETECTED": 1,
            "INVALIDATED": 0,
            "EXPIRED": 0,
        }

        return ranking.get(
            str(
                stage
            ).upper(),
            0,
        )

    @staticmethod
    def _evidence_score(
        candidate: SwingCandidate,
    ) -> float:
        if (
            candidate.evidence
            is None
        ):
            return 0.0

        return _clamp(
            candidate
            .evidence
            .total_score
        )

    @staticmethod
    def _evidence_confidence(
        candidate: SwingCandidate,
    ) -> float:
        if (
            candidate.evidence
            is None
        ):
            return 0.0

        return _clamp(
            candidate
            .evidence
            .confidence
        )

    @classmethod
    def _candidate_rank(
        cls,
        candidate: SwingCandidate,
    ) -> tuple[
        int,
        float,
        float,
        str,
        str,
    ]:
        return (
            cls._stage_rank(
                candidate.stage
            ),
            cls._evidence_score(
                candidate
            ),
            cls._evidence_confidence(
                candidate
            ),
            str(
                candidate.updated_at
            ),
            str(
                candidate.candidate_id
            ),
        )

    @classmethod
    def _sort_candidates(
        cls,
        candidates: Iterable[
            SwingCandidate
        ],
    ) -> list[
        SwingCandidate
    ]:
        return sorted(
            candidates,
            key=(
                cls._candidate_rank
            ),
            reverse=True,
        )

    # ------------------------------------------------------------------
    # Candidate state mapping
    # ------------------------------------------------------------------

    def _evidence_reasons(
        self,
        candidate: SwingCandidate,
    ) -> list[str]:
        reasons: list[
            str
        ] = []

        evidence = (
            candidate.evidence
        )

        if evidence is None:
            return [
                "MISSING_EVIDENCE",
            ]

        if (
            evidence.total_score
            < self.minimum_swing_evidence_score
        ):
            reasons.append(
                "INSUFFICIENT_EVIDENCE"
            )

        if (
            evidence.confidence
            <= 0
        ):
            reasons.append(
                "EVIDENCE_CONTEXT_UNAVAILABLE"
            )

        return reasons

    @staticmethod
    def _candidate_lifecycle_reasons(
        candidate: SwingCandidate,
    ) -> list[str]:
        reasons = list(
            candidate.reason_codes
        )

        if (
            candidate.stage
            == "DETECTED"
            and not reasons
        ):
            if (
                candidate.playbook
                == "LIQUIDITY_RECLAIM"
            ):
                reasons.append(
                    "WAITING_RECLAIM"
                )
            else:
                reasons.append(
                    "WAITING_RETEST"
                )

        elif (
            candidate.stage
            == "DEVELOPING"
            and not reasons
        ):
            reasons.append(
                "WAITING_RECLAIM"
            )

        elif (
            candidate.stage
            == "CONFIRMED"
            and not reasons
        ):
            reasons.append(
                "CANDIDATE_CONFIRMED"
            )

        return (
            _dedupe(
                reasons
            )
        )

    # ------------------------------------------------------------------
    # Swing evaluation
    # ------------------------------------------------------------------

    def _evaluate_swing_candidate(
        self,
        *,
        request: RecommendationRequest,
        candidate: SwingCandidate,
        feature_bundle: Mapping[
            str,
            Any,
        ],
        generated_at: str,
    ) -> Dict[
        str,
        Any
    ]:
        """把一个 Candidate 映射为 Recommendation candidate outcome。

        这里只返回内部 outcome。
        最终 RecommendationResult 在选择最优 Candidate 后生成。
        """

        lifecycle_reasons = (
            self._candidate_lifecycle_reasons(
                candidate
            )
        )

        evidence_reasons = (
            self._evidence_reasons(
                candidate
            )
        )

        # --------------------------------------------------------------
        # DETECTED / DEVELOPING
        # --------------------------------------------------------------

        if (
            candidate.stage
            in {
                "DETECTED",
                "DEVELOPING",
            }
        ):
            return {
                "state": "WATCH",
                "candidate": (
                    candidate
                ),
                "plan": None,
                "reason_codes": (
                    _dedupe(
                        [
                            *lifecycle_reasons,
                            *evidence_reasons,
                        ]
                    )
                ),
                "message": (
                    "Swing Candidate 已存在，"
                    "但结构生命周期尚未完成。"
                ),
                "plan_result": None,
            }

        # --------------------------------------------------------------
        # Terminal state should normally not be returned by Screener,
        # but RecommendationEngine still fails safe.
        # --------------------------------------------------------------

        if (
            candidate.stage
            in {
                "INVALIDATED",
                "EXPIRED",
            }
        ):
            return {
                "state": "NO_TRADE",
                "candidate": (
                    candidate
                ),
                "plan": None,
                "reason_codes": (
                    _dedupe(
                        [
                            *lifecycle_reasons,
                            (
                                "STRUCTURE_INVALIDATED"
                                if candidate.stage
                                == "INVALIDATED"
                                else "EXPIRED"
                            ),
                        ]
                    )
                ),
                "message": (
                    "Swing Candidate 已进入终止状态。"
                ),
                "plan_result": None,
            }

        # --------------------------------------------------------------
        # CONFIRMED
        # --------------------------------------------------------------

        if (
            candidate.stage
            != "CONFIRMED"
        ):
            return {
                "state": "WATCH",
                "candidate": (
                    candidate
                ),
                "plan": None,
                "reason_codes": (
                    _dedupe(
                        [
                            *lifecycle_reasons,
                            "UNKNOWN_CANDIDATE_STAGE",
                        ]
                    )
                ),
                "message": (
                    "Candidate stage 无法映射到可执行状态。"
                ),
                "plan_result": None,
            }

        # Planner 必须被调用，即使 Evidence 暂时不足。
        #
        # 原因：
        # 我们需要知道 Candidate 是：
        #   证据不足
        # 还是
        #   Trade Geometry 不可执行
        #
        # 不能再让中间层的信息消失。
        plan_result = (
            self.swing_planner.build(
                candidate,
                feature_bundle=(
                    feature_bundle
                ),
                timestamp_str=(
                    generated_at
                ),
                account_equity=(
                    request
                    .account_equity
                ),
            )
        )

        plan_reasons = list(
            plan_result.reason_codes
        )

        all_reasons = (
            _dedupe(
                [
                    *lifecycle_reasons,
                    *evidence_reasons,
                    *plan_reasons,
                ]
            )
        )

        # --------------------------------------------------------------
        # No complete geometry
        # --------------------------------------------------------------

        if (
            plan_result.plan
            is None
        ):
            return {
                "state": "WATCH",
                "candidate": (
                    candidate
                ),
                "plan": None,
                "reason_codes": (
                    all_reasons
                ),
                "message": (
                    "Candidate 已确认，"
                    "但当前无法构造完整 TradePlan。"
                ),
                "plan_result": (
                    plan_result
                ),
            }

        # --------------------------------------------------------------
        # Evidence incomplete
        # --------------------------------------------------------------

        if evidence_reasons:
            return {
                "state": "WATCH",
                "candidate": (
                    candidate
                ),
                "plan": (
                    plan_result.plan
                ),
                "reason_codes": (
                    all_reasons
                ),
                "message": (
                    "TradePlan 已形成，"
                    "但 Evidence 尚未满足"
                    "当前 Swing 推荐要求。"
                ),
                "plan_result": (
                    plan_result
                ),
            }

        # --------------------------------------------------------------
        # Execution feasibility issue
        # --------------------------------------------------------------

        if plan_reasons:
            return {
                "state": "WATCH",
                "candidate": (
                    candidate
                ),
                "plan": (
                    plan_result.plan
                ),
                "reason_codes": (
                    all_reasons
                ),
                "message": (
                    "Candidate 与 Evidence 已确认，"
                    "但当前执行计划存在可行性限制。"
                ),
                "plan_result": (
                    plan_result
                ),
            }

        # --------------------------------------------------------------
        # Only here can ACTIONABLE be created.
        # --------------------------------------------------------------

        return {
            "state": "ACTIONABLE",
            "candidate": (
                candidate
            ),
            "plan": (
                plan_result.plan
            ),
            "reason_codes": (
                _dedupe(
                    [
                        *lifecycle_reasons,
                        "EVIDENCE_SUFFICIENT",
                        "PLAN_FEASIBLE",
                    ]
                )
            ),
            "message": (
                "Candidate、Evidence、"
                "Trade Geometry 与 Risk "
                "均满足执行要求。"
            ),
            "plan_result": (
                plan_result
            ),
        }

    # ------------------------------------------------------------------
    # Outcome ranking
    # ------------------------------------------------------------------

    @classmethod
    def _outcome_rank(
        cls,
        outcome: Mapping[
            str,
            Any,
        ],
    ) -> tuple[
        int,
        int,
        float,
        float,
        str,
    ]:
        state = str(
            outcome.get(
                "state"
            )
            or ""
        ).upper()

        state_rank = {
            "ACTIONABLE": 3,
            "WATCH": 2,
            "NO_TRADE": 1,
        }.get(
            state,
            0,
        )

        candidate = outcome.get(
            "candidate"
        )

        if not isinstance(
            candidate,
            SwingCandidate,
        ):
            return (
                state_rank,
                0,
                0.0,
                0.0,
                "",
            )

        return (
            state_rank,
            cls._stage_rank(
                candidate.stage
            ),
            cls._evidence_score(
                candidate
            ),
            cls._evidence_confidence(
                candidate
            ),
            str(
                candidate.updated_at
            ),
        )

    @classmethod
    def _select_outcome(
        cls,
        outcomes: Iterable[
            Mapping[
                str,
                Any,
            ]
        ],
    ) -> Optional[
        Mapping[
            str,
            Any,
        ]
    ]:
        values = list(
            outcomes
        )

        if not values:
            return None

        return max(
            values,
            key=(
                cls._outcome_rank
            ),
        )

    # ------------------------------------------------------------------
    # Public API - managed market data
    # ------------------------------------------------------------------

    def recommend(
        self,
        request: RecommendationRequest
        | Dict[
            str,
            Any,
        ],
    ) -> RecommendationResult:
        """实时/CLI/Web 统一入口。"""

        if not isinstance(
            request,
            RecommendationRequest,
        ):
            request = (
                RecommendationRequest
                .model_validate(
                    request
                )
            )

        # 当前不允许偷偷回退到旧 Intraday/Spot Pipeline。
        if (
            request.strategy_style
            != "SWING"
        ):
            as_of = (
                request.as_of
                or datetime.now(
                    timezone.utc
                ).isoformat()
            )

            snapshot = (
                MarketSnapshot(
                    symbol=(
                        request.symbol
                    ),
                    as_of=(
                        as_of
                    ),
                    data_status="READY",
                )
            )

            return self._no_trade(
                request=(
                    request
                ),
                snapshot=(
                    snapshot
                ),
                generated_at=(
                    as_of
                ),
                reason_codes=[
                    (
                        "STRATEGY_NOT_MIGRATED_"
                        "TO_UNIFIED_ENGINE"
                    ),
                ],
                message=(
                    f"{request.strategy_style} "
                    "尚未迁移到最新统一 Recommendation 架构，"
                    "拒绝回退到旧交易逻辑。"
                ),
            )

        timeframes = (
            self.TIMEFRAMES[
                request.strategy_style
            ]
        )

        try:
            self._prepare_market_provider(
                request.market_type
            )

            # Native daily zones require historical prewarming from their origin.
            # Keep the previous 4H execution window unchanged. Custom injected
            # managers without this optional contract retain their own behavior.
            snapshot_window_options = {}
            if getattr(self.swing_screener, "native_1d_zone_mode", None) == "NATIVE_1D":
                parameters = inspect.signature(self.data_manager.ensure_snapshot).parameters
                if (
                    "window_bars_by_timeframe" in parameters
                    or any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())
                ):
                    snapshot_window_options["window_bars_by_timeframe"] = {"1d": None, "4h": 120}

            snapshot_result = (
                self.data_manager
                .ensure_snapshot(
                    request.symbol,
                    timeframes,
                    as_of=(
                        request.as_of
                    ),
                    refresh=(
                        request.refresh_data
                    ),
                    market_type=(
                        request.market_type
                    ),
                    **snapshot_window_options,
                )
            )

        except Exception as exc:
            as_of = (
                request.as_of
                or datetime.now(
                    timezone.utc
                ).isoformat()
            )

            snapshot = (
                MarketSnapshot(
                    symbol=(
                        request.symbol
                    ),
                    as_of=(
                        as_of
                    ),
                    data_status=(
                        "UNAVAILABLE"
                    ),
                    warnings=[
                        (
                            "DATA_REQUEST_ERROR:"
                            f"{type(exc).__name__}:"
                            f"{exc}"
                        )
                    ],
                )
            )

            return self._no_trade(
                request=(
                    request
                ),
                snapshot=(
                    snapshot
                ),
                generated_at=(
                    as_of
                ),
                reason_codes=[
                    "DATA_REQUEST_ERROR",
                ],
                message=(
                    "市场数据请求失败，"
                    "没有生成交易推荐。"
                ),
                warnings=(
                    snapshot.warnings
                ),
            )

        snapshot = (
            snapshot_result
            .snapshot
        )

        frames = (
            snapshot_result
            .frames
        )

        generated_at = (
            self._resolve_as_of(
                request=(
                    request
                ),
                frames=(
                    frames
                ),
                snapshot=(
                    snapshot
                ),
            )
        )

        snapshot = (
            self._ensure_snapshot(
                request,
                snapshot=(
                    snapshot
                ),
                as_of=(
                    generated_at
                ),
            )
        )

        data_status = str(
            snapshot.data_status
            or ""
        ).upper()

        if data_status in {
            "UNAVAILABLE",
            "STALE",
        }:
            return self._no_trade(
                request=(
                    request
                ),
                snapshot=(
                    snapshot
                ),
                generated_at=(
                    generated_at
                ),
                reason_codes=[
                    (
                        "DATA_"
                        + data_status
                    ),
                ],
                message=(
                    "行情数据状态不允许生成交易推荐。"
                ),
                warnings=(
                    snapshot.warnings
                ),
            )

        return (
            self.recommend_from_frames(
                request,
                frames,
                snapshot=(
                    snapshot
                ),
            )
        )

    # ------------------------------------------------------------------
    # Public API - already prepared frames
    # ------------------------------------------------------------------

    def recommend_from_frames(
        self,
        request: RecommendationRequest
        | Dict[
            str,
            Any,
        ],
        frames: Dict[
            str,
            Any,
        ],
        *,
        snapshot: Optional[
            MarketSnapshot
        ] = None,
    ) -> RecommendationResult:
        """Backtest / Diagnose / Runtime 的唯一历史数据入口。

        调用方必须保证：

        frames 只包含 decision time 以前已经关闭的 Candle。

        本方法不会：
        - 请求网络；
        - 修改行情缓存；
        - 调用旧 Screener；
        - 调用 Brain 生成交易参数；
        - 接收 include_watch；
        - 从 dict 重建旧 setup。
        """

        if not isinstance(
            request,
            RecommendationRequest,
        ):
            request = (
                RecommendationRequest
                .model_validate(
                    request
                )
            )

        generated_at = (
            self._resolve_as_of(
                request=(
                    request
                ),
                frames=(
                    frames
                ),
                snapshot=(
                    snapshot
                ),
            )
        )

        market_snapshot = (
            self._ensure_snapshot(
                request,
                snapshot=(
                    snapshot
                ),
                as_of=(
                    generated_at
                ),
            )
        )

        # --------------------------------------------------------------
        # Strictly no legacy fallback.
        # --------------------------------------------------------------

        if (
            request.strategy_style
            != "SWING"
        ):
            return self._no_trade(
                request=(
                    request
                ),
                snapshot=(
                    market_snapshot
                ),
                generated_at=(
                    generated_at
                ),
                reason_codes=[
                    (
                        "STRATEGY_NOT_MIGRATED_"
                        "TO_UNIFIED_ENGINE"
                    ),
                ],
                message=(
                    f"{request.strategy_style} "
                    "尚未迁移到最新统一架构；"
                    "本引擎不会调用旧逻辑。"
                ),
                warnings=(
                    market_snapshot
                    .warnings
                ),
            )

        # --------------------------------------------------------------
        # 1. Candidate Engine
        # --------------------------------------------------------------

        #
        # 重要：
        # 不捕获 SwingScreener 的编程异常。
        #
        # ImportError / AttributeError / TypeError /
        # schema mismatch 等开发错误必须 fail fast，
        # 不能伪装成 NO_TRADE。
        #
        candidates = (
            self.swing_screener
            .screen_candidates(
                frames,
                symbol=(
                    request.symbol
                ),
                market_type=(
                    request.market_type
                ),
            )
        )

        if not candidates:
            # The screener can signal insufficient native daily prewarm without
            # raising. This must not be mislabeled as a valid no-candidate result.
            native_error = str(
                (getattr(self.swing_screener, "last_diagnostics", {}) or {}).get("native_1d_data_error") or ""
            )
            if native_error:
                return self._no_trade(
                    request=request,
                    snapshot=market_snapshot,
                    generated_at=generated_at,
                    reason_codes=["DATA_PREWARM_REQUIRED", native_error],
                    message="Historical daily prewarm is incomplete; Swing screening did not finish.",
                    warnings=[*market_snapshot.warnings, native_error],
                )
            terminal_candidates = [
                candidate
                for candidate
                in (
                    self.swing_screener
                    .last_candidates
                )
                if candidate.stage
                in {
                    "INVALIDATED",
                    "EXPIRED",
                }
            ]

            if terminal_candidates:
                terminal = max(
                    terminal_candidates,
                    key=(
                        self._candidate_rank
                    ),
                )

                terminal_reasons = (
                    self
                    ._candidate_lifecycle_reasons(
                        terminal
                    )
                )

                return self._no_trade(
                    request=(
                        request
                    ),
                    snapshot=(
                        market_snapshot
                    ),
                    generated_at=(
                        generated_at
                    ),
                    reason_codes=(
                        terminal_reasons
                    ),
                    message=(
                        "当前没有 Active Swing Candidate；"
                        "最近候选已失效或过期。"
                    ),
                    warnings=(
                        market_snapshot
                        .warnings
                    ),
                )

            return self._no_trade(
                request=(
                    request
                ),
                snapshot=(
                    market_snapshot
                ),
                generated_at=(
                    generated_at
                ),
                reason_codes=[
                    "NO_ACTIVE_CANDIDATE",
                ],
                message=(
                    "当前没有有效 Swing Candidate。"
                ),
                warnings=(
                    market_snapshot
                    .warnings
                ),
            )

        candidates = (
            self._sort_candidates(
                candidates
            )
        )

        # --------------------------------------------------------------
        # 2. Feature Layer for Planner
        # --------------------------------------------------------------

        #
        # Screener 内部也使用同一 Feature Layer。
        #
        # 这里重新构建一次只是为了明确 Planner 的输入依赖：
        # Planner 不应该去访问 Screener 的内部 context。
        #
        # 之后可以把 FeatureBundle 提升为正式 Schema，
        # 再由 RecommendationEngine 只计算一次。
        #
        feature_bundle = (
            build_swing_features(
                daily_df=(
                    frames.get(
                        "1d"
                    )
                ),
                h4_df=(
                    frames.get(
                        "4h"
                    )
                ),
                config=(
                    self
                    .swing_screener
                    .feature_config
                ),
            )
        )

        # --------------------------------------------------------------
        # 3. Evaluate every active Candidate
        # --------------------------------------------------------------

        outcomes: list[
            Dict[
                str,
                Any,
            ]
        ] = []

        for candidate in (
            candidates
        ):
            outcome = (
                self._evaluate_swing_candidate(
                    request=(
                        request
                    ),
                    candidate=(
                        candidate
                    ),
                    feature_bundle=(
                        feature_bundle
                    ),
                    generated_at=(
                        generated_at
                    ),
                )
            )

            outcomes.append(
                outcome
            )

        # --------------------------------------------------------------
        # 4. Select final opportunity
        #
        # Priority:
        #
        # ACTIONABLE
        #     >
        # WATCH
        #     >
        # NO_TRADE
        #
        # 同状态再按：
        # lifecycle
        # evidence
        # confidence
        # recency
        #
        # --------------------------------------------------------------

        selected = (
            self._select_outcome(
                outcomes
            )
        )

        if selected is None:
            return self._no_trade(
                request=(
                    request
                ),
                snapshot=(
                    market_snapshot
                ),
                generated_at=(
                    generated_at
                ),
                reason_codes=[
                    "NO_RECOMMENDATION_OUTCOME",
                ],
                message=(
                    "没有可返回的 Swing Recommendation。"
                ),
                warnings=(
                    market_snapshot
                    .warnings
                ),
            )

        state = str(
            selected[
                "state"
            ]
        ).upper()

        candidate = selected.get(
            "candidate"
        )

        plan = selected.get(
            "plan"
        )

        reason_codes = (
            selected.get(
                "reason_codes"
            )
            or []
        )

        message = str(
            selected.get(
                "message"
            )
            or ""
        )

        # --------------------------------------------------------------
        # 5. Recommendation State Authority
        # --------------------------------------------------------------

        if (
            state
            == "ACTIONABLE"
        ):
            if not isinstance(
                candidate,
                SwingCandidate,
            ):
                raise RuntimeError(
                    "ACTIONABLE outcome "
                    "missing SwingCandidate"
                )

            if not isinstance(
                plan,
                TradePlan,
            ):
                raise RuntimeError(
                    "ACTIONABLE outcome "
                    "missing TradePlan"
                )

            # 最终 fail-safe：
            # 绝不允许缺失 state 默认 ACTIONABLE。
            if (
                candidate.stage
                != "CONFIRMED"
            ):
                raise RuntimeError(
                    "ACTIONABLE Candidate "
                    "must be CONFIRMED"
                )

            if (
                candidate.evidence
                is None
            ):
                raise RuntimeError(
                    "ACTIONABLE Candidate "
                    "missing EvidenceSnapshot"
                )

            if (
                candidate
                .evidence
                .total_score
                < self
                .minimum_swing_evidence_score
            ):
                raise RuntimeError(
                    "ACTIONABLE Candidate "
                    "below evidence threshold"
                )

            return self._actionable(
                request=(
                    request
                ),
                snapshot=(
                    market_snapshot
                ),
                generated_at=(
                    generated_at
                ),
                candidate=(
                    candidate
                ),
                plan=(
                    plan
                ),
                reason_codes=(
                    reason_codes
                ),
                warnings=(
                    market_snapshot
                    .warnings
                ),
            )

        if (
            state
            == "WATCH"
        ):
            if not isinstance(
                candidate,
                SwingCandidate,
            ):
                raise RuntimeError(
                    "WATCH outcome "
                    "missing SwingCandidate"
                )

            return self._watch(
                request=(
                    request
                ),
                snapshot=(
                    market_snapshot
                ),
                generated_at=(
                    generated_at
                ),
                candidate=(
                    candidate
                ),
                plan=(
                    plan
                    if isinstance(
                        plan,
                        TradePlan,
                    )
                    else None
                ),
                reason_codes=(
                    reason_codes
                ),
                message=(
                    message
                    or (
                        "当前存在有效 Swing Candidate，"
                        "但尚未满足可执行条件。"
                    )
                ),
                warnings=(
                    market_snapshot
                    .warnings
                ),
            )

        # Candidate terminal outcome 不会作为 WATCH 返回。
        return self._no_trade(
            request=(
                request
            ),
            snapshot=(
                market_snapshot
            ),
            generated_at=(
                generated_at
            ),
            reason_codes=(
                reason_codes
                or [
                    "NO_ACTIONABLE_OPPORTUNITY",
                ]
            ),
            message=(
                message
                or (
                    "当前没有可执行或可持续观察的 Swing Candidate。"
                )
            ),
            warnings=(
                market_snapshot
                .warnings
            ),
        )


__all__ = [
    "RECOMMENDATION_ENGINE_VERSION",
    "RecommendationEngine",
]