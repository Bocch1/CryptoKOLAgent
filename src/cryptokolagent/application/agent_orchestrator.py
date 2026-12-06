# engine/runtime/runner.py

"""Realtime multi-symbol Recommendation runner.

统一实时调用链：

    Symbols
        ↓
    RecommendationRequest
        ↓
    RecommendationEngine
        ↓
    RecommendationResult
        ↓
    PortfolioAllocator
        ↓
    Publication / Runtime State Store

职责：

RecommendationEngine
    唯一 Recommendation 决策权威。
    决定：
        NO_TRADE
        WATCH
        ACTIONABLE

PortfolioAllocator
    只决定哪些已经 ACTIONABLE 的 Recommendation
    可以进入当前 Portfolio。

RecommendationRunner
    只负责：
        - 周期调度；
        - 多 symbol 调用；
        - Recommendation contract 检查；
        - Portfolio allocation；
        - 生命周期变化检测；
        - publication；
        - runtime state persistence。

RecommendationStateStore
    只保存最后发布状态。

严格禁止 Runner：

- 调用 Screener；
- 调用 Evidence Scorer；
- 调用 Planner；
- 调用 RiskManager；
- 调用 Brain 重新决策；
- 计算 Entry / Stop / Target；
- 计算 RR；
- 修改 Recommendation.state；
- 将 Portfolio rejection 改写为 WATCH / NO_TRADE；
- 使用 structure_event_id 作为 Recommendation identity；
- 使用旧 include_watch；
- 使用旧 signal_state。

Candidate lifecycle identity：

    candidate_id

不再使用：

    event_id
    structure_event_id
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event
from typing import Callable, Iterable, Optional

from agent.schemas import (
    RecommendationRequest,
    RecommendationResult,
)
from engine.portfolio.allocator import (
    AllocationDecision,
    AllocationRejection,
    PortfolioAllocator,
)
from engine.recommendation_engine import (
    RecommendationEngine,
)
from engine.runtime.state_store import (
    RecommendationStateStore,
)


RecommendationPublisher = Callable[
    [RecommendationResult],
    None,
]


NO_CANDIDATE_ID = "NO_CANDIDATE"

VALID_RECOMMENDATION_STATES = frozenset(
    {
        "NO_TRADE",
        "WATCH",
        "ACTIONABLE",
    }
)

VALID_STRATEGY_STYLES = frozenset(
    {
        "SWING",
        "INTRADAY",
        "SPOT",
    }
)

VALID_MARKET_TYPES = frozenset(
    {
        "SPOT",
        "PERPETUAL",
        "OPTION",
        "CFD",
    }
)


# ---------------------------------------------------------------------------
# Runtime result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuntimeCycle:
    """一次完整的实时多币种扫描结果。

    results:
        RecommendationEngine 对所有 symbol
        生成的原始 RecommendationResult。

    allocation:
        PortfolioAllocator 的组合级审批结果。

    注意：

        allocation 不修改 results。

        一个 ACTIONABLE 即使没有进入 allocation.selected，
        它仍然保持 ACTIONABLE。
    """

    results: list[
        RecommendationResult
    ]

    allocation: AllocationDecision


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class RecommendationRunner:
    """Realtime Recommendation orchestration layer."""

    def __init__(
        self,
        engine: RecommendationEngine,
        symbols: Iterable[str],
        *,
        strategy_style: str = "SWING",
        market_type: Optional[str] = None,
        account_equity: Optional[float] = None,
        interval_seconds: int = 15,
        allocator: Optional[
            PortfolioAllocator
        ] = None,
        publisher: Optional[
            RecommendationPublisher
        ] = None,
        state_store: Optional[
            RecommendationStateStore
        ] = None,
    ) -> None:
        if not isinstance(
            engine,
            RecommendationEngine,
        ):
            raise TypeError(
                "engine 必须是 RecommendationEngine"
            )

        normalized_style = str(
            strategy_style
            or "SWING"
        ).upper().strip()

        if (
            normalized_style
            not in VALID_STRATEGY_STYLES
        ):
            raise ValueError(
                "strategy_style 必须为 "
                "SWING / INTRADAY / SPOT"
            )

        normalized_market = (
            str(
                market_type
            ).upper().strip()
            if market_type
            else None
        )

        if (
            normalized_market
            == "FUTURES"
        ):
            normalized_market = (
                "PERPETUAL"
            )

        if (
            normalized_market
            is not None
            and normalized_market
            not in VALID_MARKET_TYPES
        ):
            raise ValueError(
                "market_type 必须为 "
                "SPOT / PERPETUAL / OPTION / CFD"
            )

        normalized_equity: Optional[
            float
        ]

        if account_equity is None:
            normalized_equity = None

        else:
            normalized_equity = float(
                account_equity
            )

            if (
                normalized_equity
                <= 0.0
            ):
                raise ValueError(
                    "account_equity 必须大于0"
                )

        normalized_interval = int(
            interval_seconds
        )

        if normalized_interval <= 0:
            raise ValueError(
                "interval_seconds 必须大于0"
            )

        normalized_symbols = (
            self._normalize_symbols(
                symbols
            )
        )

        if not normalized_symbols:
            raise ValueError(
                "至少需要一个有效 symbol"
            )

        self.engine = engine

        self.symbols = (
            normalized_symbols
        )

        self.strategy_style = (
            normalized_style
        )

        self.market_type = (
            normalized_market
        )

        self.account_equity = (
            normalized_equity
        )

        self.interval_seconds = (
            normalized_interval
        )

        self.allocator = (
            allocator
            or PortfolioAllocator()
        )

        self.publisher = publisher

        self.state_store = (
            state_store
            or RecommendationStateStore()
        )

    # ------------------------------------------------------------------
    # Symbol normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_symbol(
        value: str,
    ) -> str:
        symbol = str(
            value
            or ""
        ).upper().strip()

        if not symbol:
            return ""

        symbol = (
            symbol
            .replace(
                "-",
                "/",
            )
            .replace(
                ":",
                "/",
            )
            .replace(
                "_",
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
                    and len(
                        symbol
                    )
                    > len(
                        quote
                    )
                ):
                    symbol = (
                        f"{symbol[:-len(quote)]}"
                        f"/{quote}"
                    )

                    break

        return symbol

    @classmethod
    def _normalize_symbols(
        cls,
        symbols: Iterable[str],
    ) -> list[str]:
        if isinstance(
            symbols,
            str,
        ):
            symbols = [
                symbols
            ]

        normalized: list[str] = []

        seen: set[str] = set()

        for raw_symbol in symbols:
            symbol = (
                cls._normalize_symbol(
                    raw_symbol
                )
            )

            if not symbol:
                continue

            if symbol in seen:
                continue

            seen.add(
                symbol
            )

            normalized.append(
                symbol
            )

        return normalized

    # ------------------------------------------------------------------
    # Recommendation identity
    # ------------------------------------------------------------------

    @staticmethod
    def _candidate_id(
        result: RecommendationResult,
    ) -> str:
        """Return Candidate lifecycle identity.

        WATCH / ACTIONABLE 必须有真实 candidate_id。

        NO_TRADE 没有 Candidate 时，
        使用内部 sentinel：

            NO_CANDIDATE

        不允许回退到：
            event_id
            structure_event_id
        """

        candidate = (
            result.candidate
        )

        if candidate is None:
            if (
                result.state
                == "NO_TRADE"
            ):
                return (
                    NO_CANDIDATE_ID
                )

            raise RuntimeError(
                f"{result.state} "
                "Recommendation 缺少 Candidate"
            )

        candidate_id = str(
            getattr(
                candidate,
                "candidate_id",
                "",
            )
            or ""
        ).strip()

        if candidate_id:
            return (
                candidate_id
            )

        if (
            result.state
            == "NO_TRADE"
        ):
            return (
                NO_CANDIDATE_ID
            )

        raise RuntimeError(
            f"{result.state} Candidate "
            "缺少 candidate_id"
        )

    @staticmethod
    def _data_as_of(
        result: RecommendationResult,
    ) -> Optional[str]:
        """Return the market-data timestamp used by this result."""

        snapshot = (
            result.market_snapshot
        )

        if (
            snapshot is not None
            and snapshot.as_of
        ):
            value = str(
                snapshot.as_of
            ).strip()

            if value:
                return value

        candidate = (
            result.candidate
        )

        if candidate is not None:
            value = str(
                getattr(
                    candidate,
                    "data_as_of",
                    "",
                )
                or ""
            ).strip()

            if value:
                return value

        return None

    # ------------------------------------------------------------------
    # Recommendation contract
    # ------------------------------------------------------------------

    @classmethod
    def _validate_result(
        cls,
        result: RecommendationResult,
    ) -> None:
        """Validate structural invariants only.

        这里不重新做交易决策。
        """

        if not isinstance(
            result,
            RecommendationResult,
        ):
            raise TypeError(
                "RecommendationEngine.recommend() "
                "必须返回 RecommendationResult"
            )

        state = str(
            result.state
        ).upper().strip()

        if (
            state
            not in VALID_RECOMMENDATION_STATES
        ):
            raise RuntimeError(
                "未知 Recommendation state: "
                f"{state!r}"
            )

        candidate = (
            result.candidate
        )

        plan = (
            result.plan
        )

        # ----------------------------------------------------------
        # NO_TRADE
        # ----------------------------------------------------------

        if state == "NO_TRADE":
            if (
                result.action
                != "WAIT"
            ):
                raise RuntimeError(
                    "NO_TRADE.action 必须为 WAIT"
                )

            if plan is not None:
                raise RuntimeError(
                    "NO_TRADE 不得携带 TradePlan"
                )

            return

        # ----------------------------------------------------------
        # WATCH / ACTIONABLE require Candidate
        # ----------------------------------------------------------

        if candidate is None:
            raise RuntimeError(
                f"{state} 必须携带 Candidate"
            )

        candidate_direction = str(
            getattr(
                candidate,
                "direction",
                "",
            )
            or ""
        ).upper().strip()

        if (
            candidate_direction
            not in {
                "LONG",
                "SHORT",
            }
        ):
            raise RuntimeError(
                f"{state} Candidate direction 无效"
            )

        if (
            str(
                result.action
            ).upper()
            != candidate_direction
        ):
            raise RuntimeError(
                f"{state} action 与 Candidate "
                "direction 不一致"
            )

        candidate_stage = str(
            getattr(
                candidate,
                "stage",
                "",
            )
            or ""
        ).upper().strip()

        # ----------------------------------------------------------
        # WATCH
        # ----------------------------------------------------------

        if state == "WATCH":
            if (
                candidate_stage
                in {
                    "INVALIDATED",
                    "EXPIRED",
                }
            ):
                raise RuntimeError(
                    "WATCH 不得携带 "
                    "terminal Candidate"
                )

            # WATCH 可以有 Planner 输出。
            #
            # 例如：
            # Candidate CONFIRMED，
            # 但 net RR 不足，
            # RecommendationEngine 可以返回：
            #
            # WATCH + TradePlan
            if plan is not None:
                plan_candidate_id = str(
                    plan.candidate_id
                    or ""
                ).strip()

                candidate_id = (
                    cls._candidate_id(
                        result
                    )
                )

                if (
                    plan_candidate_id
                    != candidate_id
                ):
                    raise RuntimeError(
                        "WATCH TradePlan "
                        "与 Candidate 不一致"
                    )

                plan_direction = str(
                    plan.plan.action
                ).upper().strip()

                if (
                    plan_direction
                    != candidate_direction
                ):
                    raise RuntimeError(
                        "WATCH TradePlan direction "
                        "与 Candidate 不一致"
                    )

            return

        # ----------------------------------------------------------
        # ACTIONABLE
        # ----------------------------------------------------------

        if (
            candidate_stage
            != "CONFIRMED"
        ):
            raise RuntimeError(
                "ACTIONABLE Candidate "
                "必须为 CONFIRMED"
            )

        if plan is None:
            raise RuntimeError(
                "ACTIONABLE 必须携带 TradePlan"
            )

        candidate_id = (
            cls._candidate_id(
                result
            )
        )

        if (
            str(
                plan.candidate_id
                or ""
            ).strip()
            != candidate_id
        ):
            raise RuntimeError(
                "ACTIONABLE TradePlan "
                "与 Candidate 不一致"
            )

        if (
            str(
                plan.plan.action
            ).upper().strip()
            != candidate_direction
        ):
            raise RuntimeError(
                "ACTIONABLE TradePlan direction "
                "与 Candidate 不一致"
            )

    # ------------------------------------------------------------------
    # Request construction
    # ------------------------------------------------------------------

    def _build_request(
        self,
        symbol: str,
    ) -> RecommendationRequest:
        payload: dict[
            str,
            object,
        ] = {
            "symbol": (
                symbol
            ),
            "strategy_style": (
                self.strategy_style
            ),
            "refresh_data": True,
        }

        if (
            self.market_type
            is not None
        ):
            payload[
                "market_type"
            ] = (
                self.market_type
            )

        if (
            self.account_equity
            is not None
        ):
            payload[
                "account_equity"
            ] = (
                self.account_equity
            )

        # 不再存在：
        #
        # include_watch
        #
        # WATCH 是 RecommendationEngine 的正式状态，
        # 不是请求开关。

        return (
            RecommendationRequest
            .model_validate(
                payload
            )
        )

    # ------------------------------------------------------------------
    # State comparison
    # ------------------------------------------------------------------

    def _publication_changed(
        self,
        result: RecommendationResult,
    ) -> bool:
        """Determine whether this Recommendation should be published.

        变化条件：

        - 第一次出现；
        - Recommendation state 变化；
        - candidate_id 变化；
        - data_as_of 变化。

        同一 Candidate、同一状态、同一已收盘数据
        不重复广播。
        """

        candidate_id = (
            self._candidate_id(
                result
            )
        )

        data_as_of = (
            self._data_as_of(
                result
            )
        )

        previous = (
            self.state_store
            .get_active_record(
                result.request.symbol,
                result.request.strategy_style,
                result.request.market_type,
            )
        )

        if previous is None:
            return True

        previous_state = str(
            previous.get(
                "state",
                "",
            )
            or ""
        ).upper().strip()

        previous_candidate_id = str(
            previous.get(
                "candidate_id",
                "",
            )
            or ""
        ).strip()

        previous_data_as_of = (
            str(
                previous.get(
                    "data_as_of"
                )
            )
            if previous.get(
                "data_as_of"
            )
            is not None
            else None
        )

        return any(
            (
                previous_state
                != str(
                    result.state
                ).upper().strip(),

                previous_candidate_id
                != candidate_id,

                previous_data_as_of
                != data_as_of,
            )
        )

    # ------------------------------------------------------------------
    # State persistence
    # ------------------------------------------------------------------

    def _persist_result(
        self,
        result: RecommendationResult,
    ) -> None:
        """Persist Candidate-level and active Recommendation state."""

        candidate_id = (
            self._candidate_id(
                result
            )
        )

        data_as_of = (
            self._data_as_of(
                result
            )
        )

        state = str(
            result.state
        ).upper().strip()

        # ----------------------------------------------------------
        # Candidate-level history
        # ----------------------------------------------------------

        self.state_store.set_state(
            result.request.symbol,
            result.request.strategy_style,
            candidate_id,
            state,
            market_type=(
                result.request.market_type
            ),
            data_as_of=(
                data_as_of
            ),
        )

        # ----------------------------------------------------------
        # Current active lifecycle
        # ----------------------------------------------------------

        self.state_store.set_active_state(
            result.request.symbol,
            result.request.strategy_style,
            state,
            market_type=(
                result.request.market_type
            ),
            candidate_id=(
                candidate_id
            ),
            data_as_of=(
                data_as_of
            ),
        )

    # ------------------------------------------------------------------
    # Publication
    # ------------------------------------------------------------------

    def _publish_if_changed(
        self,
        result: RecommendationResult,
    ) -> bool:
        """Publish and persist lifecycle changes.

        返回：

            True
                发生了 publication lifecycle change。

            False
                与上次发布完全相同。

        当 publisher 存在时：

            publisher 成功
                ↓
            persist

        publisher 失败时不更新 state store，
        这样下一轮仍会重试，而不是永久漏报。
        """

        self._validate_result(
            result
        )

        changed = (
            self._publication_changed(
                result
            )
        )

        if not changed:
            return False

        if self.publisher is not None:
            self.publisher(
                result
            )

        self._persist_result(
            result
        )

        return True

    # ------------------------------------------------------------------
    # Allocation contract
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_allocation(
        *,
        results: list[
            RecommendationResult
        ],
        allocation: AllocationDecision,
    ) -> None:
        """Validate allocator provenance.

        PortfolioAllocator 不允许：
        - 创建新的 RecommendationResult；
        - 重复 select 同一个对象；
        - 返回未知 rejected object。
        """

        if not isinstance(
            allocation,
            AllocationDecision,
        ):
            raise TypeError(
                "PortfolioAllocator.allocate() "
                "必须返回 AllocationDecision"
            )

        source_ids = {
            id(
                result
            )
            for result
            in results
        }

        selected_ids: set[int] = set()

        for result in (
            allocation.selected
        ):
            result_id = id(
                result
            )

            if (
                result_id
                not in source_ids
            ):
                raise RuntimeError(
                    "PortfolioAllocator.selected "
                    "包含输入之外的 Recommendation"
                )

            if (
                result_id
                in selected_ids
            ):
                raise RuntimeError(
                    "PortfolioAllocator.selected "
                    "重复包含同一个 Recommendation"
                )

            if (
                result.state
                != "ACTIONABLE"
            ):
                raise RuntimeError(
                    "PortfolioAllocator "
                    "只能 select ACTIONABLE Recommendation"
                )

            selected_ids.add(
                result_id
            )

        for rejection in (
            allocation.rejected
        ):
            if not isinstance(
                rejection,
                AllocationRejection,
            ):
                raise RuntimeError(
                    "PortfolioAllocator.rejected "
                    "必须使用 AllocationRejection"
                )

            if (
                id(
                    rejection
                    .recommendation
                )
                not in source_ids
            ):
                raise RuntimeError(
                    "PortfolioAllocator.rejected "
                    "包含输入之外的 Recommendation"
                )

            if not str(
                rejection.reason
                or ""
            ).strip():
                raise RuntimeError(
                    "AllocationRejection.reason "
                    "不能为空"
                )

        if (
            allocation.total_risk_pct
            < -1e-12
        ):
            raise RuntimeError(
                "allocation.total_risk_pct "
                "不能为负"
            )

        if (
            set(
                allocation
                .direction_counts
                .keys()
            )
            - {
                "LONG",
                "SHORT",
            }
        ):
            raise RuntimeError(
                "allocation.direction_counts "
                "包含未知方向"
            )

    # ------------------------------------------------------------------
    # Cycle
    # ------------------------------------------------------------------

    def run_cycle(
        self,
    ) -> RuntimeCycle:
        """Run one complete multi-symbol Recommendation cycle.

        顺序：

        1. 对所有 symbols 调 RecommendationEngine；
        2. 检查 Recommendation contract；
        3. PortfolioAllocator 审批；
        4. 检查 allocation provenance；
        5. 发布所有发生 lifecycle change 的 Recommendation；
        6. 返回完整 RuntimeCycle。

        重要：

        publication 不依赖 allocation.selected。

        原因：

        Portfolio rejection != Recommendation downgrade

        Web/Realtime consumer 必须仍然能看到：

            ACTIONABLE

        即使当前 Portfolio 因风险限制没有选它。
        """

        results: list[
            RecommendationResult
        ] = []

        # ----------------------------------------------------------
        # 1. Authoritative Recommendations
        # ----------------------------------------------------------

        for symbol in (
            self.symbols
        ):
            request = (
                self._build_request(
                    symbol
                )
            )

            result = (
                self.engine.recommend(
                    request
                )
            )

            self._validate_result(
                result
            )

            results.append(
                result
            )

        # ----------------------------------------------------------
        # 2. Portfolio allocation
        # ----------------------------------------------------------

        allocation = (
            self.allocator.allocate(
                results
            )
        )

        self._validate_allocation(
            results=(
                results
            ),
            allocation=(
                allocation
            ),
        )

        # ----------------------------------------------------------
        # 3. Publication lifecycle
        # ----------------------------------------------------------

        for result in results:
            self._publish_if_changed(
                result
            )

        return RuntimeCycle(
            results=(
                results
            ),
            allocation=(
                allocation
            ),
        )

    # ------------------------------------------------------------------
    # Continuous loop
    # ------------------------------------------------------------------

    def run_forever(
        self,
        *,
        stop_event: Optional[
            Event
        ] = None,
    ) -> None:
        """Continuously run Recommendation cycles.

        Runner 本身不创建线程。

        调用方可以：

            stop_event.set()

        安全停止循环。
        """

        event = (
            stop_event
            or Event()
        )

        while not event.is_set():
            self.run_cycle()

            event.wait(
                self.interval_seconds
            )


__all__ = [
    "RecommendationPublisher",
    "RuntimeCycle",
    "RecommendationRunner",
]