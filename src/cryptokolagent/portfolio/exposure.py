# engine/portfolio/allocator.py

"""Portfolio-level allocation for authoritative Recommendations.

统一架构：

RecommendationEngine
    ↓
RecommendationResult
    ↓
PortfolioAllocator
    ↓
AllocationDecision

PortfolioAllocator 位于 RecommendationEngine 之后。

它只回答：

    “已经被 RecommendationEngine 判定为 ACTIONABLE 的机会，
    哪些可以同时进入当前 Portfolio？”

允许：

- 多币种排序；
- symbol / strategy / market 去重；
- 方向集中度限制；
- 总 Portfolio risk 限制；
- 最大同时分配数量限制；
- 返回组合层 rejection reason。

严格禁止：

- 创建 Candidate；
- 修改 Candidate；
- 修改 Evidence；
- 创建 TradePlan；
- 修改 Entry / Stop / Target；
- 修改 RR；
- 修改 leverage；
- 修改 position size；
- 修改 Recommendation.state；
- 将 WATCH 升级为 ACTIONABLE；
- 将 ACTIONABLE 降级为 WATCH；
- 调用 Screener；
- 调用 Planner；
- 调用 RecommendationEngine。

重要：

    Recommendation state != Portfolio allocation state

例如：

    Recommendation.state = ACTIONABLE

但：

    PortfolioAllocator rejection =
        TOTAL_PORTFOLIO_RISK_LIMIT

该 Recommendation 仍然是 ACTIONABLE。
它只是当前组合没有批准执行。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from agent.schemas import (
    RecommendationResult,
    SwingCandidate,
)


# ---------------------------------------------------------------------------
# Helpers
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


def _text(
    value: Any,
) -> str:
    return str(
        value
        or ""
    ).strip()


# ---------------------------------------------------------------------------
# Public allocation contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AllocationRejection:
    """组合层 rejection。

    recommendation 始终引用原始 RecommendationResult。
    """

    recommendation: RecommendationResult

    reason: str


@dataclass(frozen=True)
class AllocationDecision:
    """组合层最终分配结果。

    selected:
        Portfolio 当前批准的 ACTIONABLE Recommendations。

    rejected:
        没有被 Portfolio 批准的 Recommendations。

    total_risk_pct:
        selected 的总账户风险比例。

    direction_counts:
        selected 中 LONG / SHORT 数量。

    注意：

        selected 和 rejected 中的 RecommendationResult
        都是 RecommendationEngine 原始对象。

        Allocator 不创建修改版 Recommendation。
    """

    selected: list[
        RecommendationResult
    ]

    rejected: list[
        AllocationRejection
    ]

    total_risk_pct: float

    direction_counts: dict[
        str,
        int,
    ]


# ---------------------------------------------------------------------------
# Internal immutable ranking record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _AllocationCandidate:
    recommendation: RecommendationResult

    candidate: Any

    direction: str

    evidence_score: float

    evidence_confidence: float

    net_rr: float

    gross_rr: float

    risk_pct: float

    updated_at: str

    candidate_id: str


# ---------------------------------------------------------------------------
# Allocator
# ---------------------------------------------------------------------------


class PortfolioAllocator:
    """Portfolio-level approval and ranking.

    RecommendationEngine 已经负责：

        NO_TRADE
        WATCH
        ACTIONABLE

    PortfolioAllocator 只给 ACTIONABLE 分配组合风险。
    """

    def __init__(
        self,
        *,
        max_recommendations: int = 5,
        max_same_direction: int = 3,
        max_total_risk_pct: float = 0.03,
    ) -> None:
        max_recommendations = int(
            max_recommendations
        )

        max_same_direction = int(
            max_same_direction
        )

        max_total_risk_pct = _finite(
            max_total_risk_pct,
            0.0,
        )

        if max_recommendations <= 0:
            raise ValueError(
                "max_recommendations 必须大于0"
            )

        if max_same_direction <= 0:
            raise ValueError(
                "max_same_direction 必须大于0"
            )

        if not (
            0.0
            <= max_total_risk_pct
            <= 1.0
        ):
            raise ValueError(
                "max_total_risk_pct 必须位于 0~1"
            )

        self.max_recommendations = (
            max_recommendations
        )

        self.max_same_direction = (
            max_same_direction
        )

        self.max_total_risk_pct = (
            max_total_risk_pct
        )

    # ------------------------------------------------------------------
    # Recommendation contract validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_actionable(
        result: RecommendationResult,
    ) -> Optional[str]:
        """验证进入 Portfolio 的最低结构契约。

        这里不重新判断机会质量。

        RecommendationEngine 已经判定 ACTIONABLE，
        Allocator 只检查对象是否完整。
        """

        if result.state != "ACTIONABLE":
            return "NOT_ACTIONABLE"

        candidate = (
            result.candidate
        )

        if candidate is None:
            return "MISSING_CANDIDATE"

        plan = (
            result.plan
        )

        if plan is None:
            return "MISSING_TRADE_PLAN"

        candidate_direction = _text(
            getattr(
                candidate,
                "direction",
                "",
            )
        ).upper()

        if candidate_direction not in {
            "LONG",
            "SHORT",
        }:
            return "INVALID_CANDIDATE_DIRECTION"

        recommendation_direction = _text(
            result.action
        ).upper()

        if (
            recommendation_direction
            != candidate_direction
        ):
            return (
                "RECOMMENDATION_DIRECTION_MISMATCH"
            )

        plan_direction = _text(
            plan.plan.action
        ).upper()

        if (
            plan_direction
            != candidate_direction
        ):
            return "PLAN_DIRECTION_MISMATCH"

        candidate_id = _text(
            getattr(
                candidate,
                "candidate_id",
                "",
            )
        )

        plan_candidate_id = _text(
            plan.candidate_id
        )

        if (
            candidate_id
            and plan_candidate_id
            and candidate_id
            != plan_candidate_id
        ):
            return "PLAN_CANDIDATE_MISMATCH"

        if (
            plan.risk_metrics
            is None
        ):
            return "MISSING_RISK_METRICS"

        return None

    # ------------------------------------------------------------------
    # Read-only ranking inputs
    # ------------------------------------------------------------------

    @staticmethod
    def _evidence_score(
        candidate: Any,
    ) -> float:
        """读取 Candidate 已有 Evidence。

        SwingCandidate:
            candidate.evidence.total_score

        其他未来 Candidate 类型如果同样使用 EvidenceSnapshot，
        也可以自动兼容。

        如果该策略没有 EvidenceSnapshot，
        排序值为 0，而不是拒绝 Recommendation。
        """

        evidence = getattr(
            candidate,
            "evidence",
            None,
        )

        if evidence is None:
            return 0.0

        total_score = getattr(
            evidence,
            "total_score",
            None,
        )

        if total_score is not None:
            return _clamp(
                total_score
            )

        # 兼容未来 generic candidate
        # 如果 evidence 本身不是 EvidenceSnapshot，
        # 不从中推导交易状态。
        return 0.0

    @staticmethod
    def _evidence_confidence(
        candidate: Any,
    ) -> float:
        evidence = getattr(
            candidate,
            "evidence",
            None,
        )

        if evidence is None:
            return 0.0

        confidence = getattr(
            evidence,
            "confidence",
            None,
        )

        if confidence is None:
            return 0.0

        return _clamp(
            confidence
        )

    @staticmethod
    def _net_rr(
        result: RecommendationResult,
    ) -> float:
        plan = (
            result.plan
        )

        if plan is None:
            return 0.0

        return max(
            _finite(
                plan.metrics.net_rr
            ),
            0.0,
        )

    @staticmethod
    def _gross_rr(
        result: RecommendationResult,
    ) -> float:
        plan = (
            result.plan
        )

        if plan is None:
            return 0.0

        return max(
            _finite(
                plan.metrics.gross_rr
            ),
            0.0,
        )

    @staticmethod
    def _risk_pct(
        result: RecommendationResult,
    ) -> float:
        """读取 Planner/RiskManager 已确定的风险比例。

        Allocator 不允许创造 default risk。
        """

        plan = (
            result.plan
        )

        if (
            plan is None
            or plan.risk_metrics
            is None
        ):
            return 0.0

        return max(
            _finite(
                plan.risk_metrics.risk_pct
            ),
            0.0,
        )

    @staticmethod
    def _candidate_id(
        candidate: Any,
    ) -> str:
        value = _text(
            getattr(
                candidate,
                "candidate_id",
                "",
            )
        )

        if value:
            return value

        # Generic candidate 如果没有 candidate_id，
        # 这里只用于 deterministic tie-break。
        #
        # 不把旧 event_id 重新作为业务 Candidate identity。
        return ""

    @staticmethod
    def _updated_at(
        candidate: Any,
    ) -> str:
        return _text(
            getattr(
                candidate,
                "updated_at",
                None,
            )
            or getattr(
                candidate,
                "created_at",
                None,
            )
            or getattr(
                candidate,
                "data_as_of",
                None,
            )
        )

    # ------------------------------------------------------------------
    # Portfolio identity
    # ------------------------------------------------------------------

    @staticmethod
    def _identity(
        result: RecommendationResult,
    ) -> tuple[
        str,
        str,
        str,
    ]:
        request = (
            result.request
        )

        return (
            _text(
                request.symbol
            ).upper(),
            _text(
                request.strategy_style
            ).upper(),
            _text(
                request.market_type
            ).upper(),
        )

    # ------------------------------------------------------------------
    # Adapter
    # ------------------------------------------------------------------

    def _allocation_candidate(
        self,
        result: RecommendationResult,
    ) -> tuple[
        Optional[
            _AllocationCandidate
        ],
        Optional[str],
    ]:
        violation = (
            self._validate_actionable(
                result
            )
        )

        if violation is not None:
            return (
                None,
                violation,
            )

        candidate = (
            result.candidate
        )

        if candidate is None:
            return (
                None,
                "MISSING_CANDIDATE",
            )

        direction = _text(
            getattr(
                candidate,
                "direction",
                "",
            )
        ).upper()

        risk_pct = (
            self._risk_pct(
                result
            )
        )

        if risk_pct <= 0:
            return (
                None,
                "ZERO_RISK_ALLOCATION",
            )

        return (
            _AllocationCandidate(
                recommendation=(
                    result
                ),
                candidate=(
                    candidate
                ),
                direction=(
                    direction
                ),
                evidence_score=(
                    self._evidence_score(
                        candidate
                    )
                ),
                evidence_confidence=(
                    self._evidence_confidence(
                        candidate
                    )
                ),
                net_rr=(
                    self._net_rr(
                        result
                    )
                ),
                gross_rr=(
                    self._gross_rr(
                        result
                    )
                ),
                risk_pct=(
                    risk_pct
                ),
                updated_at=(
                    self._updated_at(
                        candidate
                    )
                ),
                candidate_id=(
                    self._candidate_id(
                        candidate
                    )
                ),
            ),
            None,
        )

    # ------------------------------------------------------------------
    # Ranking
    # ------------------------------------------------------------------

    @staticmethod
    def _rank_key(
        item: _AllocationCandidate,
    ) -> tuple[
        float,
        float,
        float,
        float,
        str,
        str,
    ]:
        """Portfolio priority only.

        排序优先级：

        1. Evidence score
        2. Net RR
        3. Evidence confidence
        4. Gross RR
        5. Candidate update time
        6. Candidate ID

        这不是 Recommendation decision。
        """

        return (
            item.evidence_score,
            item.net_rr,
            item.evidence_confidence,
            item.gross_rr,
            item.updated_at,
            item.candidate_id,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def allocate(
        self,
        results: Iterable[
            RecommendationResult
        ],
    ) -> AllocationDecision:
        """Allocate Portfolio risk across ACTIONABLE Recommendations."""

        raw_results = list(
            results
        )

        allocatable: list[
            _AllocationCandidate
        ] = []

        rejected: list[
            AllocationRejection
        ] = []

        # ----------------------------------------------------------
        # 1. Adapt authoritative Recommendations
        # ----------------------------------------------------------

        for result in raw_results:
            if not isinstance(
                result,
                RecommendationResult,
            ):
                raise TypeError(
                    "PortfolioAllocator "
                    "只接受 RecommendationResult"
                )

            (
                item,
                rejection_reason,
            ) = (
                self._allocation_candidate(
                    result
                )
            )

            if item is None:
                rejected.append(
                    AllocationRejection(
                        recommendation=(
                            result
                        ),
                        reason=(
                            rejection_reason
                            or "NOT_ALLOCATABLE"
                        ),
                    )
                )

                continue

            allocatable.append(
                item
            )

        # ----------------------------------------------------------
        # 2. Rank
        # ----------------------------------------------------------

        allocatable.sort(
            key=(
                self._rank_key
            ),
            reverse=True,
        )

        # ----------------------------------------------------------
        # 3. Portfolio constraints
        # ----------------------------------------------------------

        selected: list[
            RecommendationResult
        ] = []

        selected_object_ids: set[
            int
        ] = set()

        seen_markets: set[
            tuple[
                str,
                str,
                str,
            ]
        ] = set()

        direction_counts: dict[
            str,
            int,
        ] = {
            "LONG": 0,
            "SHORT": 0,
        }

        total_risk_pct = 0.0

        for item in allocatable:
            result = (
                item.recommendation
            )

            identity = (
                self._identity(
                    result
                )
            )

            # ------------------------------------------------------
            # Duplicate symbol / strategy / market
            # ------------------------------------------------------

            if identity in seen_markets:
                rejected.append(
                    AllocationRejection(
                        recommendation=(
                            result
                        ),
                        reason=(
                            "DUPLICATE_SYMBOL_"
                            "STRATEGY_MARKET"
                        ),
                    )
                )

                continue

            # ------------------------------------------------------
            # Direction concentration
            # ------------------------------------------------------

            direction = (
                item.direction
            )

            if direction not in {
                "LONG",
                "SHORT",
            }:
                rejected.append(
                    AllocationRejection(
                        recommendation=(
                            result
                        ),
                        reason=(
                            "INVALID_DIRECTION"
                        ),
                    )
                )

                continue

            if (
                direction_counts.get(
                    direction,
                    0,
                )
                >= self.max_same_direction
            ):
                rejected.append(
                    AllocationRejection(
                        recommendation=(
                            result
                        ),
                        reason=(
                            "DIRECTION_"
                            "CONCENTRATION_LIMIT"
                        ),
                    )
                )

                continue

            # ------------------------------------------------------
            # Portfolio risk limit
            # ------------------------------------------------------

            proposed_risk = (
                total_risk_pct
                + item.risk_pct
            )

            if (
                proposed_risk
                > self.max_total_risk_pct
                + 1e-12
            ):
                rejected.append(
                    AllocationRejection(
                        recommendation=(
                            result
                        ),
                        reason=(
                            "TOTAL_PORTFOLIO_"
                            "RISK_LIMIT"
                        ),
                    )
                )

                continue

            # ------------------------------------------------------
            # Max recommendations
            # ------------------------------------------------------

            if (
                len(
                    selected
                )
                >= self.max_recommendations
            ):
                rejected.append(
                    AllocationRejection(
                        recommendation=(
                            result
                        ),
                        reason=(
                            "MAX_RECOMMENDATIONS_"
                            "REACHED"
                        ),
                    )
                )

                continue

            # ------------------------------------------------------
            # Select original Recommendation object
            # ------------------------------------------------------

            object_id = id(
                result
            )

            if (
                object_id
                in selected_object_ids
            ):
                raise RuntimeError(
                    "同一 Recommendation "
                    "被重复加入 Portfolio"
                )

            selected.append(
                result
            )

            selected_object_ids.add(
                object_id
            )

            seen_markets.add(
                identity
            )

            direction_counts[
                direction
            ] = (
                direction_counts.get(
                    direction,
                    0,
                )
                + 1
            )

            total_risk_pct = (
                proposed_risk
            )

        # ----------------------------------------------------------
        # 4. Immutability / provenance checks
        # ----------------------------------------------------------

        source_object_ids = {
            id(
                result
            )
            for result
            in raw_results
        }

        for result in selected:
            if (
                id(
                    result
                )
                not in source_object_ids
            ):
                raise RuntimeError(
                    "PortfolioAllocator "
                    "不得创建新的 RecommendationResult"
                )

        for rejection in rejected:
            if (
                id(
                    rejection.recommendation
                )
                not in source_object_ids
            ):
                raise RuntimeError(
                    "PortfolioAllocator "
                    "不得创建新的 rejected Recommendation"
                )

        return AllocationDecision(
            selected=(
                selected
            ),
            rejected=(
                rejected
            ),
            total_risk_pct=round(
                total_risk_pct,
                10,
            ),
            direction_counts={
                "LONG": int(
                    direction_counts.get(
                        "LONG",
                        0,
                    )
                ),
                "SHORT": int(
                    direction_counts.get(
                        "SHORT",
                        0,
                    )
                ),
            },
        )


__all__ = [
    "AllocationRejection",
    "AllocationDecision",
    "PortfolioAllocator",
]