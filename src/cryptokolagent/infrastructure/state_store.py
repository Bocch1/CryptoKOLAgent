# engine/runtime/state_store.py

"""Persistent runtime Recommendation state store.

最新实时状态语义：

RecommendationEngine
    ↓
RecommendationResult
    ↓
RecommendationRunner
    ↓
RecommendationStateStore

State Store 只负责持久化：

- symbol；
- strategy_style；
- market_type；
- candidate_id；
- Recommendation state；
- data_as_of；
- 当前 active Candidate。

严格禁止 State Store：

- 判断 Candidate；
- 判断 Recommendation State；
- 修改 WATCH / ACTIONABLE / NO_TRADE；
- 保存 Entry / Stop / Target；
- 保存 RR；
- 保存 Evidence score；
- 保存 Planner decision；
- 根据历史失败交易屏蔽 Candidate；
- 使用旧 structure event 作为公开 Recommendation identity。

Candidate 是最新架构中的机会生命周期实体。

因此实时状态主键为：

    symbol
    + strategy_style
    + market_type
    + candidate_id

而不是旧的：

    symbol
    + strategy_style
    + event_id
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional


STATE_STORE_VERSION = "recommendation-state-2026-10-v2"

ACTIVE_CANDIDATE_KEY = "__ACTIVE__"

VALID_RECOMMENDATION_STATES = {
    "NO_TRADE",
    "WATCH",
    "ACTIONABLE",
}


class RecommendationStateStore:
    """Recommendation lifecycle 的轻量持久化层."""

    def __init__(
        self,
        path: str = (
            "data/runtime/"
            "recommendation_state.json"
        ),
    ) -> None:
        self.path = Path(
            path
        )

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._states: dict[
            str,
            dict[str, Any],
        ] = self._load()

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _symbol_key(
        symbol: str,
    ) -> str:
        value = str(
            symbol
            or ""
        ).upper().strip()

        value = (
            value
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

        if "/" not in value:
            for quote in (
                "USDT",
                "USDC",
                "BUSD",
                "USD",
            ):
                if (
                    value.endswith(
                        quote
                    )
                    and len(
                        value
                    )
                    > len(
                        quote
                    )
                ):
                    value = (
                        f"{value[:-len(quote)]}"
                        f"/{quote}"
                    )

                    break

        if not value:
            raise ValueError(
                "symbol 不能为空"
            )

        return value

    @staticmethod
    def _strategy_key(
        strategy_style: str,
    ) -> str:
        value = str(
            strategy_style
            or ""
        ).upper().strip()

        if value not in {
            "SWING",
            "INTRADAY",
            "SPOT",
        }:
            raise ValueError(
                "strategy_style 必须为 "
                "SWING / INTRADAY / SPOT"
            )

        return value

    @staticmethod
    def _market_key(
        market_type: Optional[str],
    ) -> str:
        value = str(
            market_type
            or "PERPETUAL"
        ).upper().strip()

        if value == "FUTURES":
            value = "PERPETUAL"

        if value not in {
            "SPOT",
            "PERPETUAL",
            "OPTION",
            "CFD",
        }:
            raise ValueError(
                "market_type 不受支持"
            )

        return value

    @staticmethod
    def _candidate_key(
        candidate_id: str,
    ) -> str:
        value = str(
            candidate_id
            or ""
        ).strip()

        if not value:
            raise ValueError(
                "candidate_id 不能为空"
            )

        return value

    @staticmethod
    def _state(
        state: str,
    ) -> str:
        value = str(
            state
            or ""
        ).upper().strip()

        if (
            value
            not in VALID_RECOMMENDATION_STATES
        ):
            raise ValueError(
                "Recommendation state "
                "必须为 "
                "NO_TRADE / WATCH / ACTIONABLE"
            )

        return value

    # ------------------------------------------------------------------
    # Key construction
    # ------------------------------------------------------------------

    @classmethod
    def key(
        cls,
        symbol: str,
        strategy_style: str,
        candidate_id: str,
        market_type: Optional[str] = None,
    ) -> str:
        """构造 Candidate-level Recommendation identity."""

        return "|".join(
            (
                cls._symbol_key(
                    symbol
                ),
                cls._strategy_key(
                    strategy_style
                ),
                cls._market_key(
                    market_type
                ),
                cls._candidate_key(
                    candidate_id
                ),
            )
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(
        self,
    ) -> dict[
        str,
        dict[str, Any],
    ]:
        if not self.path.exists():
            return {}

        try:
            payload = json.loads(
                self.path.read_text(
                    encoding="utf-8"
                )
            )

        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            TypeError,
            ValueError,
        ):
            # Runtime state 不是策略事实来源。
            #
            # 状态文件损坏时不允许影响
            # RecommendationEngine 的决策。
            return {}

        if not isinstance(
            payload,
            dict,
        ):
            return {}

        # ----------------------------------------------------------
        # Latest format
        # ----------------------------------------------------------

        if (
            payload.get(
                "version"
            )
            == STATE_STORE_VERSION
        ):
            records = payload.get(
                "records"
            )

            if not isinstance(
                records,
                dict,
            ):
                return {}

            return {
                str(
                    key
                ): dict(
                    value
                )
                for (
                    key,
                    value,
                ) in records.items()
                if isinstance(
                    value,
                    dict,
                )
            }

        # ----------------------------------------------------------
        # Old runtime state is intentionally not migrated.
        #
        # 旧文件使用 event_id identity。
        #
        # 把它映射为 candidate_id 会制造错误的 Candidate
        # 生命周期，因此直接丢弃。
        # ----------------------------------------------------------

        return {}

    def _save(
        self,
    ) -> None:
        payload = {
            "version": (
                STATE_STORE_VERSION
            ),
            "records": (
                self._states
            ),
        }

        temporary = (
            self.path.with_suffix(
                self.path.suffix
                + ".tmp"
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
            self.path
        )

    # ------------------------------------------------------------------
    # Candidate-level records
    # ------------------------------------------------------------------

    def get_state(
        self,
        symbol: str,
        strategy_style: str,
        candidate_id: str,
        market_type: Optional[str] = None,
    ) -> Optional[str]:
        record = (
            self.get_record(
                symbol,
                strategy_style,
                candidate_id,
                market_type,
            )
        )

        if record is None:
            return None

        value = str(
            record.get(
                "state"
            )
            or ""
        ).upper().strip()

        return (
            value
            if value
            in VALID_RECOMMENDATION_STATES
            else None
        )

    def get_record(
        self,
        symbol: str,
        strategy_style: str,
        candidate_id: str,
        market_type: Optional[str] = None,
    ) -> Optional[
        dict[str, Any]
    ]:
        key = self.key(
            symbol,
            strategy_style,
            candidate_id,
            market_type,
        )

        record = (
            self._states.get(
                key
            )
        )

        if not isinstance(
            record,
            dict,
        ):
            return None

        return dict(
            record
        )

    def set_state(
        self,
        symbol: str,
        strategy_style: str,
        candidate_id: str,
        state: str,
        *,
        market_type: Optional[str] = None,
        data_as_of: Optional[str] = None,
    ) -> None:
        """保存一个 Candidate 的 Recommendation state.

        Candidate-level record 是历史状态记录，
        不代表该 Candidate 当前仍是 active。
        """

        symbol_key = (
            self._symbol_key(
                symbol
            )
        )

        style_key = (
            self._strategy_key(
                strategy_style
            )
        )

        market_key = (
            self._market_key(
                market_type
            )
        )

        candidate_key = (
            self._candidate_key(
                candidate_id
            )
        )

        state_key = (
            self._state(
                state
            )
        )

        key = self.key(
            symbol_key,
            style_key,
            candidate_key,
            market_key,
        )

        self._states[
            key
        ] = {
            "symbol": (
                symbol_key
            ),
            "strategy_style": (
                style_key
            ),
            "market_type": (
                market_key
            ),
            "candidate_id": (
                candidate_key
            ),
            "state": (
                state_key
            ),
            "data_as_of": (
                str(
                    data_as_of
                )
                if data_as_of
                is not None
                else None
            ),
        }

        self._save()

    # ------------------------------------------------------------------
    # Active Recommendation record
    # ------------------------------------------------------------------

    def get_active_record(
        self,
        symbol: str,
        strategy_style: str,
        market_type: Optional[str] = None,
    ) -> Optional[
        dict[str, Any]
    ]:
        """读取 symbol/style/market 当前公开状态."""

        return self.get_record(
            symbol,
            strategy_style,
            ACTIVE_CANDIDATE_KEY,
            market_type,
        )

    def get_active_state(
        self,
        symbol: str,
        strategy_style: str,
        market_type: Optional[str] = None,
    ) -> Optional[str]:
        record = (
            self.get_active_record(
                symbol,
                strategy_style,
                market_type,
            )
        )

        if record is None:
            return None

        value = str(
            record.get(
                "state"
            )
            or ""
        ).upper().strip()

        return (
            value
            if value
            in VALID_RECOMMENDATION_STATES
            else None
        )

    def set_active_state(
        self,
        symbol: str,
        strategy_style: str,
        state: str,
        *,
        market_type: Optional[str] = None,
        candidate_id: str = "",
        data_as_of: Optional[str] = None,
    ) -> None:
        """保存当前 symbol-level Recommendation lifecycle.

        对于：

            WATCH
            ACTIONABLE

        必须提供真实 candidate_id。

        对于：

            NO_TRADE

        active record 使用：
            candidate_id = NO_CANDIDATE

        __ACTIVE__ 只是 State Store 内部索引键，
        不是业务 Candidate ID。
        """

        symbol_key = (
            self._symbol_key(
                symbol
            )
        )

        style_key = (
            self._strategy_key(
                strategy_style
            )
        )

        market_key = (
            self._market_key(
                market_type
            )
        )

        state_key = (
            self._state(
                state
            )
        )

        normalized_candidate_id = str(
            candidate_id
            or ""
        ).strip()

        if (
            state_key
            in {
                "WATCH",
                "ACTIONABLE",
            }
            and not normalized_candidate_id
        ):
            raise ValueError(
                f"{state_key} active state "
                "必须提供 candidate_id"
            )

        if not normalized_candidate_id:
            normalized_candidate_id = (
                "NO_CANDIDATE"
            )

        key = self.key(
            symbol_key,
            style_key,
            ACTIVE_CANDIDATE_KEY,
            market_key,
        )

        self._states[
            key
        ] = {
            "symbol": (
                symbol_key
            ),
            "strategy_style": (
                style_key
            ),
            "market_type": (
                market_key
            ),
            "state": (
                state_key
            ),
            "candidate_id": (
                normalized_candidate_id
            ),
            "data_as_of": (
                str(
                    data_as_of
                )
                if data_as_of
                is not None
                else None
            ),
        }

        self._save()

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def clear(
        self,
    ) -> None:
        """清空 Runtime publication state.

        只影响实时去重/发布状态，
        不影响：
        - Market Data cache；
        - Candidate detection；
        - Recommendation；
        - Backtest。
        """

        self._states = {}

        self._save()

    def snapshot(
        self,
    ) -> dict[
        str,
        dict[str, Any],
    ]:
        """返回当前内存状态的只读副本."""

        return {
            key: dict(
                value
            )
            for (
                key,
                value,
            ) in self._states.items()
        }


__all__ = [
    "STATE_STORE_VERSION",
    "ACTIVE_CANDIDATE_KEY",
    "RecommendationStateStore",
]