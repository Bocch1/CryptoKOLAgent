# engine/screeners/swing.py

"""Swing Market State / Structure Event / Candidate Engine.

最新架构职责：

Market Data
    ↓
Minimal Causal Features
    ↓
Structure-role S/R Evidence Map
    ↓
Structure Facts (audit/wake only)
    ↓
S/R Interaction
    ↓
SwingCandidate Lifecycle
    ↓
Evidence Scorer

本模块只负责：

1. 使用已确认、无未来数据的结构点识别 Structure Event；
2. 将 BOS / MSS / BREAKOUT / LIQUIDITY_SWEEP 仅保留为因果市场事实；
3. 围绕选定的 S/R zone 记录 SR_TOUCH / SR_CONFIRMATION；
4. 创建并维护统一 SR_INTERACTION SwingCandidate；
5. 推进 Candidate 生命周期。现有 Schema 的 CONFIRMED 兼容表示 SETUP_READY；
   PASSIVE_LIMIT_READY 继续表示原结构 entry geometry 已就绪（兼容 reason code），
   v23.32 正式执行契约为 PASSIVE_LIMIT：在价格首次触碰区域以前，
   根据已收盘行情发出限价挂单；未来首次触价即可成交，不等待确认；
   SR_CONFIRMATION 仍只保留为观察事实，不构成追价入场理由；
6. 记录 candle-derived Support/Resistance evidence map；
7. 调用最小化 SwingEvidenceScorer 生成兼容 EvidenceSnapshot。

严格禁止本模块：

- 计算 Entry
- 计算 Stop
- 计算 Target
- 计算 RR
- 读取 minimum RR
- 判断 WATCH
- 判断 ACTIONABLE
- 判断 NO_TRADE
- 因 Evidence 分数低而删除 Candidate
- 因 Daily 方向不一致而删除 Candidate
- 使用 RSI / MACD / ADX / FVG / OB / 动能衰退等低稳定性指标提升置信度
- 因目标空间不足而删除 Candidate
- 根据历史交易输赢屏蔽价格区域
- 根据 include_watch 决定是否返回 Candidate

Candidate 是否可交易属于 Planner + RecommendationEngine。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, get_args

import pandas as pd

from agent.schemas import (
    MarketStateSnapshot,
    StructureEvent,
    SwingCandidate,
)
from cryptokolagent.analysis.indicators.swing_features import (
    SwingFeatureConfig,
    atr_series,
    confirmed_swing_points,
    normalize_ohlcv,
)
from engine.scorers.swing import (
    SwingEvidenceScorer,
)
from market_structure import (
    CausalOHLCVHistory,
    SR_ENGINE_VERSION,
    SupportResistanceEngine,
)

from cryptokolagent.analysis.market_structure.daily_candidate import NativeDailyZoneTape


class SwingScreener:
    """Swing Structure Event 与 Candidate Lifecycle Engine."""

    MIN_DAILY_BARS = 60
    MIN_H4_BARS = 80

    # Candidate lifecycle 参数。
    # 这是机会生命周期窗口，不是交易松紧阈值。
    MAX_CANDIDATE_BARS = 24

    # S/R-native interaction thresholds. These describe closed-bar behavior
    # around an already-known zone; they are not directional confidence scores.
    SR_TOUCH_TOLERANCE_ATR = 0.12
    SR_CONFIRM_MIN_BODY_ATR = 0.20
    SR_CONFIRM_MIN_CLOSE_LOCATION = 0.58
    SR_CONFIRM_MIN_REJECTION_WICK = 0.18
    SR_CONFIRM_MAX_ENTRY_OFFSET_ATR = 0.30

    CANDIDATE_WAKE_EVENTS = {"BOS", "MSS", "BREAKOUT"}
    CANDIDATE_FAMILY = "SR_INTERACTION"
    SCHEMA_CONTRACT_VERSION = "swing-schema-2026-10-v23.13-sr-interaction-only"

    # Recent liquidity sweeps are supporting facts only.
    SWEEP_LOOKBACK_BARS = 4


    def __init__(
        self,
        feature_config: Optional[
            SwingFeatureConfig
        ] = None,
        native_1d_zone_mode: str = "NATIVE_1D",
    ) -> None:
        # v23.12.2: fail at startup when a focused patch was applied over
        # an older shared agent/schemas.py.  Previously this mismatch surfaced
        # only when the first candidate was instantiated.
        playbook_field = SwingCandidate.model_fields.get("playbook")
        annotation = getattr(playbook_field, "annotation", None)

        def _literal_values(value: Any) -> set[str]:
            values: set[str] = set()
            for arg in get_args(value):
                if isinstance(arg, str):
                    values.add(arg)
                else:
                    values.update(_literal_values(arg))
            return values

        allowed_playbooks = _literal_values(annotation)
        if allowed_playbooks != {self.CANDIDATE_FAMILY}:
            raise RuntimeError(
                "SWING_SCHEMA_CONTRACT_MISMATCH: "
                "agent.schemas.SwingCandidate.playbook must accept only "
                f"{self.CANDIDATE_FAMILY!r}, got {sorted(allowed_playbooks)!r}. "
                "Run: python scripts/apply_v23_13_remove_legacy_playbooks.py"
            )

        event_field = StructureEvent.model_fields.get("event_type")
        allowed_events = _literal_values(
            getattr(event_field, "annotation", None)
        )
        required_sr_events = {
            "SR_TOUCH",
            "SR_CONFIRMATION",
            "SR_INVALIDATION",
        }
        missing_sr_events = required_sr_events - allowed_events
        if missing_sr_events:
            raise RuntimeError(
                "SWING_SCHEMA_CONTRACT_MISMATCH: "
                "agent.schemas.StructureEvent.event_type is missing "
                f"{sorted(missing_sr_events)!r}. "
                "Run: python scripts/apply_v23_12_4_schema_fix.py"
            )

        mode = str(native_1d_zone_mode).upper().strip()
        if mode not in {"NATIVE_1D", "LEGACY"}:
            raise ValueError("native_1d_zone_mode must be NATIVE_1D or LEGACY")
        self.native_1d_zone_mode = mode
        self.native_1d_tape = NativeDailyZoneTape()

        self.feature_config = (
            feature_config
            or SwingFeatureConfig(
                swing_left=3,
                swing_right=2,
                min_swing_prominence_atr=0.5,
            )
        )

        self.evidence_scorer = (
            SwingEvidenceScorer()
        )
        self.sr_history = CausalOHLCVHistory()
        self.sr_engine = SupportResistanceEngine(history=self.sr_history)

        # v23.9: S/R facts are immutable at candidate birth, while the generic
        # market-structure history grows causally across snapshots.
        # The same historical candidate is rebuilt on many later backtest
        # snapshots, so recomputing Daily pivots / EMA / Fib / reactions each
        # time is pure duplicate work.  Cache by causal birth identity.
        self._structure_zone_cache: Dict[tuple, Optional[Dict[str, Any]]] = {}
        self._structure_zone_cache_max_entries = 10000
        self._structure_zone_cache_scope: Optional[tuple[str, str]] = None

        # v23.12 append-only interaction state. The same candidate is rebuilt
        # on many historical snapshots; inspect only newly closed bars.
        self._sr_interaction_cache: Dict[tuple, Dict[str, Any]] = {}
        self._sr_interaction_cache_max_entries = 20000

        self.last_diagnostics: Dict[
            str,
            int,
        ] = {}

        self.last_events: List[
            StructureEvent
        ] = []

        self.last_candidates: List[
            SwingCandidate
        ] = []

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------

    @staticmethod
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

    @staticmethod
    def _snapshot_frame(frame: Optional[pd.DataFrame], min_bars: int) -> Optional[pd.DataFrame]:
        """Zero-copy fast path for already-normalized OHLCV snapshots."""
        if frame is None or len(frame) < int(min_bars):
            return None
        required = {"datetime", "close_time", "open", "high", "low", "close"}
        if required.issubset(frame.columns):
            numeric_ok = all(
                pd.api.types.is_numeric_dtype(frame[col].dtype)
                for col in ("open", "high", "low", "close")
            )
            times = frame["close_time"]
            time_ok = (
                pd.api.types.is_datetime64_any_dtype(times.dtype)
                and times.is_monotonic_increasing
            )
            if numeric_ok and time_ok:
                return frame
        return normalize_ohlcv(frame, min_bars)

    @staticmethod
    def _clamp(
        value: Any,
        lower: float = 0.0,
        upper: float = 1.0,
    ) -> float:
        number = (
            SwingScreener._finite(
                value,
                lower,
            )
        )

        return min(
            max(
                number,
                lower,
            ),
            upper,
        )

    @staticmethod
    def _time(
        value: Any,
    ) -> pd.Timestamp:
        parsed = pd.to_datetime(
            value,
            errors="coerce",
            utc=True,
        )

        if pd.isna(
            parsed
        ):
            return pd.Timestamp.min

        return (
            pd.Timestamp(
                parsed
            )
            .tz_convert(
                None
            )
        )

    @classmethod
    def _time_string(
        cls,
        value: Any,
    ) -> str:
        timestamp = cls._time(
            value
        )

        if (
            timestamp
            == pd.Timestamp.min
        ):
            return ""

        return timestamp.isoformat()

    @staticmethod
    def _symbol_key(
        symbol: str,
    ) -> str:
        value = str(
            symbol
            or "UNKNOWN"
        ).upper().strip()

        return (
            value
            .replace(
                "/",
                ""
            )
            .replace(
                "-",
                ""
            )
            .replace(
                ":",
                ""
            )
            .replace(
                "_",
                ""
            )
        )

    @staticmethod
    def _market_type(
        value: Any,
    ) -> str:
        normalized = str(
            value
            or "PERPETUAL"
        ).upper().strip()

        if normalized == "FUTURES":
            normalized = (
                "PERPETUAL"
            )

        if normalized not in {
            "SPOT",
            "PERPETUAL",
            "OPTION",
            "CFD",
        }:
            normalized = (
                "PERPETUAL"
            )

        return normalized

    @staticmethod
    def _empty_diagnostics(
    ) -> Dict[str, int]:
        """Candidate lifecycle diagnostics.

        所有字段使用相同统计单位：
        Structure Event 或 Candidate。

        不再将：
            target level 数
            RR pass 数
            score pass 数
        混入 Candidate funnel。
        """

        return {
            "input_valid": 0,
            "structure_events": 0,
            "bos_events": 0,
            "mss_events": 0,
            "breakout_events": 0,
            "liquidity_sweeps": 0,
            "liquidity_sweeps_evidence_only": 0,
            "liquidity_only_candidates_suppressed": 0,
            "sr_touch_events": 0,
            "sr_confirmation_events": 0,
            "sr_invalidation_events": 0,
            "retest_events": 0,  # deprecated alias
            "reclaim_events": 0,  # deprecated alias
            "confluence_fact_candidates": 0,
            "passive_ready_candidates": 0,
            "price_confirmed_candidates": 0,
            "momentum_detected_candidates": 0,
            "candidates_created": 0,
            "candidates_detected": 0,
            "candidates_developing": 0,
            "candidates_setup_ready": 0,
            "candidates_confirmed": 0,  # compatibility alias for SETUP_READY
            "candidates_invalidated": 0,
            "candidates_expired": 0,
            "active_candidates": 0,
            "returned_candidates": 0,
        }

    @staticmethod
    def _bar_time(
        frame: pd.DataFrame,
        index: int,
    ) -> str:
        row = frame.iloc[
            index
        ]

        value = row.get(
            "close_time",
            row.get(
                "datetime"
            ),
        )

        return (
            SwingScreener
            ._time_string(
                value
            )
        )

    def _pivots(
        self,
        frame: pd.DataFrame,
    ) -> tuple[
        List[Dict[str, Any]],
        List[Dict[str, Any]],
    ]:
        return (
            confirmed_swing_points(
                frame,
                left=(
                    self
                    .feature_config
                    .swing_left
                ),
                right=(
                    self
                    .feature_config
                    .swing_right
                ),
                min_prominence_atr=(
                    self
                    .feature_config
                    .min_swing_prominence_atr
                ),
                atr_period=(
                    self
                    .feature_config
                    .atr_period
                ),
            )
        )

    # ------------------------------------------------------------------
    # Market State adapter
    # ------------------------------------------------------------------

    @classmethod
    def _market_state_snapshot(
        cls,
        raw: Any,
        *,
        timeframe: str,
        as_of: str,
    ) -> MarketStateSnapshot:
        """将 Feature Layer 当前 Market State 转为统一 Schema.

        本函数只做字段适配，不做方向 veto。
        """

        state = (
            dict(
                raw
            )
            if isinstance(
                raw,
                Mapping,
            )
            else {}
        )

        valid = bool(
            state.get(
                "valid",
                bool(state),
            )
        )

        raw_direction = str(
            state.get(
                "direction"
            )
            or state.get(
                "bias"
            )
            or "NEUTRAL"
        ).upper().strip()

        if raw_direction in {
            "UP",
            "BULLISH",
            "BULL",
        }:
            direction = "LONG"

        elif raw_direction in {
            "DOWN",
            "BEARISH",
            "BEAR",
        }:
            direction = "SHORT"

        elif raw_direction in {
            "LONG",
            "SHORT",
        }:
            direction = (
                raw_direction
            )

        else:
            direction = (
                "NEUTRAL"
            )

        raw_regime = str(
            state.get(
                "structure_regime"
            )
            or state.get(
                "regime"
            )
            or state.get(
                "trend"
            )
            or "UNKNOWN"
        ).upper().strip()

        if raw_regime in {
            "UP",
            "DOWN",
            "TREND",
            "TRENDING",
        }:
            structure_regime = (
                "TREND"
            )

        elif raw_regime in {
            "RANGE",
            "RANGING",
        }:
            structure_regime = (
                "RANGE"
            )

        elif raw_regime in {
            "TRANSITION",
            "MIXED",
        }:
            structure_regime = (
                "TRANSITION"
            )

        else:
            structure_regime = (
                "UNKNOWN"
            )

        raw_volatility = str(
            state.get(
                "volatility_regime"
            )
            or state.get(
                "volatility"
            )
            or "UNKNOWN"
        ).upper().strip()

        if raw_volatility in {
            "LOW",
            "NORMAL",
            "HIGH",
        }:
            volatility_regime = (
                raw_volatility
            )
        else:
            volatility_regime = (
                "UNKNOWN"
            )

        trend_strength = (
            state.get(
                "trend_strength"
            )
        )

        if trend_strength is None:
            trend_strength = (
                state.get(
                    "trend_score"
                )
            )

        if trend_strength is None:
            trend_strength = (
                state.get(
                    "directional_efficiency"
                )
            )

        range_strength = (
            state.get(
                "range_strength"
            )
        )

        if range_strength is None:
            range_strength = (
                state.get(
                    "range_score"
                )
            )

        transition_score = (
            state.get(
                "transition_score"
            )
        )

        if transition_score is None:
            transition_score = (
                1.0
                if structure_regime
                == "TRANSITION"
                else 0.0
            )

        confidence = state.get(
            "confidence"
        )

        if confidence is None:
            confidence = (
                state.get(
                    "state_confidence"
                )
            )

        if confidence is None:
            confidence = (
                1.0
                if valid
                else 0.0
            )

        return MarketStateSnapshot(
            timeframe=(
                timeframe
            ),
            as_of=(
                as_of
            ),
            structure_regime=(
                structure_regime
            ),
            direction=(
                direction
            ),
            trend_strength=(
                cls._clamp(
                    trend_strength
                    if trend_strength
                    is not None
                    else 0.5
                )
            ),
            range_strength=(
                cls._clamp(
                    range_strength
                    if range_strength
                    is not None
                    else 0.5
                )
            ),
            volatility_regime=(
                volatility_regime
            ),
            volatility_percentile=(
                cls._clamp(
                    state.get(
                        "volatility_percentile",
                        0.5,
                    )
                )
            ),
            compression_score=(
                cls._clamp(
                    state.get(
                        "compression_score",
                        0.5,
                    )
                )
            ),
            expansion_score=(
                cls._clamp(
                    state.get(
                        "expansion_score",
                        0.5,
                    )
                )
            ),
            transition_score=(
                cls._clamp(
                    transition_score
                )
            ),
            confidence=(
                cls._clamp(
                    confidence
                )
            ),
            insufficient_context=(
                not valid
            ),
            diagnostics={
                key: value
                for (
                    key,
                    value,
                ) in state.items()
                if key not in {
                    "valid",
                    "direction",
                    "bias",
                    "structure_regime",
                    "regime",
                    "trend",
                    "volatility_regime",
                    "volatility",
                    "trend_strength",
                    "trend_score",
                    "directional_efficiency",
                    "range_strength",
                    "range_score",
                    "transition_score",
                    "confidence",
                    "state_confidence",
                    "volatility_percentile",
                    "compression_score",
                    "expansion_score",
                }
            },
        )

    # ------------------------------------------------------------------
    # Structure helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _known_pivots(
        pivots: List[
            Dict[str, Any]
        ],
        bar_index: int,
    ) -> List[
        Dict[str, Any]
    ]:
        """返回在该 Bar 收盘前已经确认的 pivots."""

        return [
            pivot
            for pivot in pivots
            if int(
                pivot.get(
                    "confirmed_at_index",
                    -1,
                )
            )
            < bar_index
        ]

    @staticmethod
    def _structure_direction(
        highs: List[
            Dict[str, Any]
        ],
        lows: List[
            Dict[str, Any]
        ],
    ) -> str:
        """根据当时已经确认的 HH/HL 或 LH/LL 描述结构方向。

        返回：
            LONG
            SHORT
            NEUTRAL

        这里只描述事实，不决定是否允许事件存在。
        """

        if (
            len(highs) < 2
            or len(lows) < 2
        ):
            return "NEUTRAL"

        last_high = float(
            highs[-1][
                "price"
            ]
        )

        prev_high = float(
            highs[-2][
                "price"
            ]
        )

        last_low = float(
            lows[-1][
                "price"
            ]
        )

        prev_low = float(
            lows[-2][
                "price"
            ]
        )

        if (
            last_high > prev_high
            and last_low > prev_low
        ):
            return "LONG"

        if (
            last_high < prev_high
            and last_low < prev_low
        ):
            return "SHORT"

        return "NEUTRAL"

    @staticmethod
    def _latest_opposite_pivot(
        *,
        direction: str,
        highs: List[
            Dict[str, Any]
        ],
        lows: List[
            Dict[str, Any]
        ],
    ) -> Optional[
        Dict[str, Any]
    ]:
        if direction == "LONG":
            return (
                lows[-1]
                if lows
                else None
            )

        return (
            highs[-1]
            if highs
            else None
        )

    @classmethod
    def _event_id(
        cls,
        *,
        symbol: str,
        event_type: str,
        direction: str,
        occurred_at: str,
        anchor_time: str = "",
    ) -> str:
        return ":".join(
            (
                cls._symbol_key(
                    symbol
                ),
                "4H",
                str(
                    event_type
                ).upper(),
                str(
                    direction
                ).upper(),
                str(
                    occurred_at
                ),
                str(
                    anchor_time
                    or "NA"
                ),
            )
        )

    # ------------------------------------------------------------------
    # Base event detection
    # ------------------------------------------------------------------

    def _detect_base_events(
        self,
        *,
        frame: pd.DataFrame,
        swing_highs: List[
            Dict[str, Any]
        ],
        swing_lows: List[
            Dict[str, Any]
        ],
        atr: pd.Series,
        symbol: str,
    ) -> List[
        StructureEvent
    ]:
        """识别 BOS / MSS / BREAKOUT / LIQUIDITY_SWEEP.

        核心原则：

        BOS:
            在已有趋势结构中，顺趋势突破已确认 structural swing。

        MSS:
            在已有趋势结构中，反方向突破 meaningful swing。

        BREAKOUT:
            在结构尚未形成明确趋势时突破 confirmed boundary。

        LIQUIDITY_SWEEP:
            Wick 穿越 confirmed swing，但收盘重新回到该水平内侧。

        不使用：
            RR
            Daily direction
            target space
            Evidence threshold
        """

        events: List[
            StructureEvent
        ] = []

        consumed_breaks: set[
            tuple[str, str]
        ] = set()

        consumed_sweeps: set[
            tuple[str, str]
        ] = set()

        last_index = len(
            frame
        ) - 1

        for index in range(
            1,
            last_index + 1,
        ):
            known_highs = (
                self._known_pivots(
                    swing_highs,
                    index,
                )
            )

            known_lows = (
                self._known_pivots(
                    swing_lows,
                    index,
                )
            )

            if (
                not known_highs
                or not known_lows
            ):
                continue

            previous = (
                frame.iloc[
                    index - 1
                ]
            )

            current = (
                frame.iloc[
                    index
                ]
            )

            previous_close = (
                self._finite(
                    previous[
                        "close"
                    ]
                )
            )

            current_open = (
                self._finite(
                    current[
                        "open"
                    ]
                )
            )

            current_high = (
                self._finite(
                    current[
                        "high"
                    ]
                )
            )

            current_low = (
                self._finite(
                    current[
                        "low"
                    ]
                )
            )

            current_close = (
                self._finite(
                    current[
                        "close"
                    ]
                )
            )

            if current_close <= 0:
                continue

            current_atr = (
                self._finite(
                    atr.iloc[
                        max(
                            index - 1,
                            0,
                        )
                    ]
                )
            )

            candle_range = max(
                current_high
                - current_low,
                1e-12,
            )

            body_size = abs(
                current_close
                - current_open
            )

            body_ratio = (
                body_size
                / candle_range
            )

            structure_before = (
                self._structure_direction(
                    known_highs,
                    known_lows,
                )
            )

            occurred_at = (
                self._bar_time(
                    frame,
                    index,
                )
            )

            # ----------------------------------------------------------
            # Upside structural level
            # ----------------------------------------------------------

            latest_high = (
                known_highs[-1]
            )

            high_level = (
                self._finite(
                    latest_high[
                        "price"
                    ]
                )
            )

            high_time = str(
                latest_high.get(
                    "datetime"
                )
                or ""
            )

            high_key = (
                "UP",
                high_time,
            )

            if high_level > 0:
                # Liquidity sweep above confirmed high.
                swept_high = (
                    current_high
                    > high_level
                    and current_close
                    < high_level
                )

                if (
                    swept_high
                    and high_key
                    not in consumed_sweeps
                ):
                    sweep_distance = (
                        current_high
                        - high_level
                    )

                    penetration_atr = (
                        sweep_distance
                        / max(
                            current_atr,
                            1e-12,
                        )
                        if current_atr > 0
                        else 0.0
                    )

                    rejection_distance = (
                        high_level
                        - current_close
                    )

                    rejection_score = (
                        self._clamp(
                            rejection_distance
                            / max(
                                candle_range,
                                1e-12,
                            )
                        )
                    )

                    event_id = (
                        self._event_id(
                            symbol=symbol,
                            event_type=(
                                "LIQUIDITY_SWEEP"
                            ),
                            direction=(
                                "SHORT"
                            ),
                            occurred_at=(
                                occurred_at
                            ),
                            anchor_time=(
                                high_time
                            ),
                        )
                    )

                    events.append(
                        StructureEvent(
                            event_id=(
                                event_id
                            ),
                            event_type=(
                                "LIQUIDITY_SWEEP"
                            ),
                            symbol=(
                                symbol
                            ),
                            timeframe="4H",
                            direction=(
                                "SHORT"
                            ),
                            occurred_at=(
                                occurred_at
                            ),
                            level=(
                                high_level
                            ),
                            anchor_time=(
                                high_time
                            ),
                            anchor_level=(
                                high_level
                            ),
                            invalidation_level=(
                                current_high
                            ),
                            metrics={
                                "atr": (
                                    current_atr
                                ),
                                "sweep_penetration_atr": (
                                    penetration_atr
                                ),
                                "sweep_penetration_score": (
                                    self._clamp(
                                        penetration_atr
                                        / 0.75
                                    )
                                ),
                                "rejection_score": (
                                    rejection_score
                                ),
                                "liquidity_prominence_atr": (
                                    self._finite(
                                        latest_high.get("prominence"),
                                        0.0,
                                    )
                                    / max(
                                        self._finite(latest_high.get("atr"), 0.0),
                                        1e-12,
                                    )
                                ),
                                "liquidity_importance": (
                                    self._clamp(
                                        (
                                            self._finite(latest_high.get("prominence"), 0.0)
                                            / max(
                                                self._finite(latest_high.get("atr"), 0.0),
                                                1e-12,
                                            )
                                        )
                                        / 2.0
                                    )
                                ),
                                "body_ratio": (
                                    body_ratio
                                ),
                            },
                            details={
                                "bar_index": (
                                    index
                                ),
                                "pivot_kind": (
                                    "SWING_HIGH"
                                ),
                            },
                        )
                    )

                    consumed_sweeps.add(
                        high_key
                    )

                # Close-confirmed break above swing high.
                crossed_up = (
                    previous_close
                    <= high_level
                    and current_close
                    > high_level
                )

                if (
                    crossed_up
                    and high_key
                    not in consumed_breaks
                ):
                    if (
                        structure_before
                        == "LONG"
                    ):
                        event_type = (
                            "BOS"
                        )

                    elif (
                        structure_before
                        == "SHORT"
                    ):
                        event_type = (
                            "MSS"
                        )

                    else:
                        event_type = (
                            "BREAKOUT"
                        )

                    protected = (
                        self._latest_opposite_pivot(
                            direction=(
                                "LONG"
                            ),
                            highs=(
                                known_highs
                            ),
                            lows=(
                                known_lows
                            ),
                        )
                    )

                    protected_price = (
                        self._finite(
                            protected.get(
                                "price"
                            )
                        )
                        if protected
                        is not None
                        else current_low
                    )

                    break_distance = (
                        current_close
                        - high_level
                    )

                    break_distance_atr = (
                        break_distance
                        / max(
                            current_atr,
                            1e-12,
                        )
                        if current_atr > 0
                        else 0.0
                    )

                    event_id = (
                        self._event_id(
                            symbol=symbol,
                            event_type=(
                                event_type
                            ),
                            direction=(
                                "LONG"
                            ),
                            occurred_at=(
                                occurred_at
                            ),
                            anchor_time=(
                                high_time
                            ),
                        )
                    )

                    events.append(
                        StructureEvent(
                            event_id=(
                                event_id
                            ),
                            event_type=(
                                event_type
                            ),
                            symbol=(
                                symbol
                            ),
                            timeframe="4H",
                            direction="LONG",
                            occurred_at=(
                                occurred_at
                            ),
                            level=(
                                high_level
                            ),
                            anchor_time=(
                                high_time
                            ),
                            anchor_level=(
                                high_level
                            ),
                            invalidation_level=(
                                protected_price
                                if protected_price
                                > 0
                                else None
                            ),
                            metrics={
                                "atr": (
                                    current_atr
                                ),
                                "body_ratio": (
                                    body_ratio
                                ),
                                "break_distance_atr": (
                                    break_distance_atr
                                ),
                                "displacement_atr": (
                                    body_size
                                    / max(
                                        current_atr,
                                        1e-12,
                                    )
                                    if current_atr > 0
                                    else 0.0
                                ),
                                "close_penetration_score": (
                                    self._clamp(
                                        break_distance
                                        / max(
                                            candle_range,
                                            1e-12,
                                        )
                                    )
                                ),
                                "wick_quality": (
                                    self._clamp(
                                        (
                                            current_close
                                            - high_level
                                        )
                                        / max(
                                            current_high
                                            - high_level,
                                            1e-12,
                                        )
                                    )
                                ),
                            },
                            details={
                                "bar_index": (
                                    index
                                ),
                                "structure_before": (
                                    structure_before
                                ),
                                "pivot_kind": (
                                    "SWING_HIGH"
                                ),
                                "protected_level": (
                                    protected_price
                                ),
                            },
                        )
                    )

                    consumed_breaks.add(
                        high_key
                    )

            # ----------------------------------------------------------
            # Downside structural level
            # ----------------------------------------------------------

            latest_low = (
                known_lows[-1]
            )

            low_level = (
                self._finite(
                    latest_low[
                        "price"
                    ]
                )
            )

            low_time = str(
                latest_low.get(
                    "datetime"
                )
                or ""
            )

            low_key = (
                "DOWN",
                low_time,
            )

            if low_level > 0:
                # Liquidity sweep below confirmed low.
                swept_low = (
                    current_low
                    < low_level
                    and current_close
                    > low_level
                )

                if (
                    swept_low
                    and low_key
                    not in consumed_sweeps
                ):
                    sweep_distance = (
                        low_level
                        - current_low
                    )

                    penetration_atr = (
                        sweep_distance
                        / max(
                            current_atr,
                            1e-12,
                        )
                        if current_atr > 0
                        else 0.0
                    )

                    rejection_distance = (
                        current_close
                        - low_level
                    )

                    rejection_score = (
                        self._clamp(
                            rejection_distance
                            / max(
                                candle_range,
                                1e-12,
                            )
                        )
                    )

                    event_id = (
                        self._event_id(
                            symbol=symbol,
                            event_type=(
                                "LIQUIDITY_SWEEP"
                            ),
                            direction=(
                                "LONG"
                            ),
                            occurred_at=(
                                occurred_at
                            ),
                            anchor_time=(
                                low_time
                            ),
                        )
                    )

                    events.append(
                        StructureEvent(
                            event_id=(
                                event_id
                            ),
                            event_type=(
                                "LIQUIDITY_SWEEP"
                            ),
                            symbol=(
                                symbol
                            ),
                            timeframe="4H",
                            direction="LONG",
                            occurred_at=(
                                occurred_at
                            ),
                            level=(
                                low_level
                            ),
                            anchor_time=(
                                low_time
                            ),
                            anchor_level=(
                                low_level
                            ),
                            invalidation_level=(
                                current_low
                            ),
                            metrics={
                                "atr": (
                                    current_atr
                                ),
                                "sweep_penetration_atr": (
                                    penetration_atr
                                ),
                                "sweep_penetration_score": (
                                    self._clamp(
                                        penetration_atr
                                        / 0.75
                                    )
                                ),
                                "rejection_score": (
                                    rejection_score
                                ),
                                "liquidity_prominence_atr": (
                                    self._finite(
                                        latest_low.get("prominence"),
                                        0.0,
                                    )
                                    / max(
                                        self._finite(latest_low.get("atr"), 0.0),
                                        1e-12,
                                    )
                                ),
                                "liquidity_importance": (
                                    self._clamp(
                                        (
                                            self._finite(latest_low.get("prominence"), 0.0)
                                            / max(
                                                self._finite(latest_low.get("atr"), 0.0),
                                                1e-12,
                                            )
                                        )
                                        / 2.0
                                    )
                                ),
                                "body_ratio": (
                                    body_ratio
                                ),
                            },
                            details={
                                "bar_index": (
                                    index
                                ),
                                "pivot_kind": (
                                    "SWING_LOW"
                                ),
                            },
                        )
                    )

                    consumed_sweeps.add(
                        low_key
                    )

                crossed_down = (
                    previous_close
                    >= low_level
                    and current_close
                    < low_level
                )

                if (
                    crossed_down
                    and low_key
                    not in consumed_breaks
                ):
                    if (
                        structure_before
                        == "SHORT"
                    ):
                        event_type = (
                            "BOS"
                        )

                    elif (
                        structure_before
                        == "LONG"
                    ):
                        event_type = (
                            "MSS"
                        )

                    else:
                        event_type = (
                            "BREAKOUT"
                        )

                    protected = (
                        self._latest_opposite_pivot(
                            direction=(
                                "SHORT"
                            ),
                            highs=(
                                known_highs
                            ),
                            lows=(
                                known_lows
                            ),
                        )
                    )

                    protected_price = (
                        self._finite(
                            protected.get(
                                "price"
                            )
                        )
                        if protected
                        is not None
                        else current_high
                    )

                    break_distance = (
                        low_level
                        - current_close
                    )

                    break_distance_atr = (
                        break_distance
                        / max(
                            current_atr,
                            1e-12,
                        )
                        if current_atr > 0
                        else 0.0
                    )

                    event_id = (
                        self._event_id(
                            symbol=symbol,
                            event_type=(
                                event_type
                            ),
                            direction=(
                                "SHORT"
                            ),
                            occurred_at=(
                                occurred_at
                            ),
                            anchor_time=(
                                low_time
                            ),
                        )
                    )

                    events.append(
                        StructureEvent(
                            event_id=(
                                event_id
                            ),
                            event_type=(
                                event_type
                            ),
                            symbol=(
                                symbol
                            ),
                            timeframe="4H",
                            direction="SHORT",
                            occurred_at=(
                                occurred_at
                            ),
                            level=(
                                low_level
                            ),
                            anchor_time=(
                                low_time
                            ),
                            anchor_level=(
                                low_level
                            ),
                            invalidation_level=(
                                protected_price
                                if protected_price
                                > 0
                                else None
                            ),
                            metrics={
                                "atr": (
                                    current_atr
                                ),
                                "body_ratio": (
                                    body_ratio
                                ),
                                "break_distance_atr": (
                                    break_distance_atr
                                ),
                                "displacement_atr": (
                                    body_size
                                    / max(
                                        current_atr,
                                        1e-12,
                                    )
                                    if current_atr > 0
                                    else 0.0
                                ),
                                "close_penetration_score": (
                                    self._clamp(
                                        break_distance
                                        / max(
                                            candle_range,
                                            1e-12,
                                        )
                                    )
                                ),
                                "wick_quality": (
                                    self._clamp(
                                        (
                                            low_level
                                            - current_close
                                        )
                                        / max(
                                            low_level
                                            - current_low,
                                            1e-12,
                                        )
                                    )
                                ),
                            },
                            details={
                                "bar_index": (
                                    index
                                ),
                                "structure_before": (
                                    structure_before
                                ),
                                "pivot_kind": (
                                    "SWING_LOW"
                                ),
                                "protected_level": (
                                    protected_price
                                ),
                            },
                        )
                    )

                    consumed_breaks.add(
                        low_key
                    )

        events.sort(
            key=lambda event: (
                self._time(
                    event.occurred_at
                ),
                event.event_id,
            )
        )

        return events

    # ------------------------------------------------------------------
    # Follow-up event detection
    # ------------------------------------------------------------------

    def _sr_follow_up_events(
        self,
        *,
        base_event: StructureEvent,
        frame: pd.DataFrame,
        atr: pd.Series,
        zone_low: float,
        zone_high: float,
        zone_center: float,
        invalidation_level: Optional[float] = None,
    ) -> List[StructureEvent]:
        """Incrementally record closed-bar interaction with the selected S/R zone.

        Confirmation is native to the zone. BOS/MSS/BREAKOUT only timestamp a
        causal wake fact and never choose a confirmation path.
        """
        base_index = int((base_event.details or {}).get("bar_index", -1))
        if base_index < 0 or base_index >= len(frame):
            return []

        low_bound = self._finite(zone_low, 0.0)
        high_bound = self._finite(zone_high, 0.0)
        center = self._finite(zone_center, 0.0)
        if min(low_bound, high_bound, center) <= 0 or low_bound >= high_bound:
            return []

        event_atr = self._finite((base_event.metrics or {}).get("atr"), 0.0)
        if event_atr <= 0 and len(atr):
            event_atr = self._finite(atr.iloc[min(base_index, len(atr)-1)], 0.0)
        if event_atr <= 0:
            return []

        direction = str(base_event.direction or "").upper()
        if direction not in {"LONG", "SHORT"}:
            return []
        sign = 1 if direction == "LONG" else -1
        defended_edge = high_bound if direction == "LONG" else low_bound
        tolerance = event_atr * self.SR_TOUCH_TOLERANCE_ATR
        invalidation = self._finite(invalidation_level, 0.0)

        key = (
            str(base_event.symbol).upper(),
            str(base_event.occurred_at),
            direction,
            round(low_bound, 10),
            round(high_bound, 10),
            "SR_NATIVE_V23_12",
        )
        state = self._sr_interaction_cache.get(key)
        if state is None:
            state = {
                "processed_through": str(base_event.occurred_at),
                "touch_time": None,
                "defended_level": None,
                "events": [],
                "confirmed": False,
                "invalidated": False,
            }
            if len(self._sr_interaction_cache) >= self._sr_interaction_cache_max_entries:
                self._sr_interaction_cache.clear()
            self._sr_interaction_cache[key] = state

        current_ts = self._time(self._bar_time(frame, len(frame)-1))
        processed_ts = self._time(state.get("processed_through") or base_event.occurred_at)
        if current_ts < processed_ts:
            state.update({
                "processed_through": str(base_event.occurred_at),
                "touch_time": None,
                "defended_level": None,
                "events": [],
                "confirmed": False,
                "invalidated": False,
            })
            processed_ts = self._time(base_event.occurred_at)

        expiry = self._time(base_event.occurred_at) + pd.Timedelta(hours=4*self.MAX_CANDIDATE_BARS)

        for index in range(base_index+1, len(frame)):
            occurred_at = self._bar_time(frame, index)
            occurred_ts = self._time(occurred_at)
            if occurred_ts <= processed_ts:
                continue
            if occurred_ts > expiry:
                break

            row = frame.iloc[index]
            open_price = self._finite(row.get("open"), 0.0)
            high = self._finite(row.get("high"), 0.0)
            low = self._finite(row.get("low"), 0.0)
            close = self._finite(row.get("close"), 0.0)
            if min(open_price, high, low, close) <= 0:
                state["processed_through"] = occurred_at
                processed_ts = occurred_ts
                continue

            invalidated_now = bool(
                invalidation > 0 and (
                    close <= invalidation if direction == "LONG" else close >= invalidation
                )
            )
            if invalidated_now and not state.get("confirmed"):
                state["events"].append(StructureEvent(
                    event_id=f"{base_event.event_id}:SR_INVALIDATION:{occurred_at}",
                    event_type="SR_INVALIDATION",
                    symbol=base_event.symbol, timeframe="4H", direction=direction,
                    occurred_at=occurred_at, level=center,
                    anchor_time=base_event.occurred_at, anchor_level=center,
                    invalidation_level=invalidation, metrics={"atr": event_atr},
                    details={
                        "bar_index": index, "base_event_id": base_event.event_id,
                        "zone_low": low_bound, "zone_high": high_bound,
                        "zone_center": center, "invalidation_close": close,
                    },
                ))
                state["invalidated"] = True
                state["processed_through"] = occurred_at
                processed_ts = occurred_ts
                break

            candle_range = max(high-low, 1e-12)
            body_atr = abs(close-open_price)/max(event_atr, 1e-12)
            close_location = (close-low)/candle_range if direction == "LONG" else (high-close)/candle_range
            rejection_wick = (
                (min(open_price, close)-low)/candle_range
                if direction == "LONG"
                else (high-max(open_price, close))/candle_range
            )
            directional_body = close > open_price if direction == "LONG" else close < open_price
            touched = low <= high_bound+tolerance and high >= low_bound-tolerance

            if state.get("touch_time") is None and touched:
                state["touch_time"] = occurred_at
                state["defended_level"] = low if direction == "LONG" else high
                state["events"].append(StructureEvent(
                    event_id=f"{base_event.event_id}:SR_TOUCH:{occurred_at}",
                    event_type="SR_TOUCH", symbol=base_event.symbol, timeframe="4H",
                    direction=direction, occurred_at=occurred_at, level=center,
                    anchor_time=base_event.occurred_at, anchor_level=center,
                    invalidation_level=invalidation,
                    metrics={
                        "atr": event_atr, "body_atr": body_atr,
                        "close_location": self._clamp(close_location),
                        "rejection_wick": self._clamp(rejection_wick),
                    },
                    details={
                        "bar_index": index, "base_event_id": base_event.event_id,
                        "zone_low": low_bound, "zone_high": high_bound,
                        "zone_center": center, "bar_open": open_price,
                        "bar_high": high, "bar_low": low, "bar_close": close,
                    },
                ))

            if state.get("touch_time") is not None:
                if direction == "LONG":
                    state["defended_level"] = min(self._finite(state.get("defended_level"), low), low)
                else:
                    state["defended_level"] = max(self._finite(state.get("defended_level"), high), high)

            if state.get("touch_time") is not None and not state.get("confirmed"):
                beyond_edge_atr = sign*(close-defended_edge)/max(event_atr, 1e-12)
                rejection = bool(
                    touched
                    and sign*(close-defended_edge) >= 0
                    and close_location >= self.SR_CONFIRM_MIN_CLOSE_LOCATION
                    and rejection_wick >= self.SR_CONFIRM_MIN_REJECTION_WICK
                )
                reclaim = bool(
                    sign*(close-defended_edge) > 0
                    and directional_body
                    and body_atr >= self.SR_CONFIRM_MIN_BODY_ATR
                    and close_location >= self.SR_CONFIRM_MIN_CLOSE_LOCATION
                )
                structure_retake = False
                if index > 0:
                    prev = frame.iloc[index-1]
                    prev_high = self._finite(prev.get("high"), 0.0)
                    prev_low = self._finite(prev.get("low"), 0.0)
                    if direction == "LONG":
                        structure_retake = bool(low > prev_low and close > prev_high and close >= high_bound)
                    else:
                        structure_retake = bool(high < prev_high and close < prev_low and close <= low_bound)

                kind = None
                if rejection:
                    kind = "REJECTION"
                elif reclaim:
                    kind = "RECLAIM"
                elif structure_retake:
                    kind = "HIGHER_LOW_RETAKE" if direction == "LONG" else "LOWER_HIGH_RETAKE"

                if kind is not None:
                    midpoint = (defended_edge+close)/2.0
                    cap = event_atr*self.SR_CONFIRM_MAX_ENTRY_OFFSET_ATR
                    entry_reference = (
                        min(midpoint, defended_edge+cap, close)
                        if direction == "LONG"
                        else max(midpoint, defended_edge-cap, close)
                    )
                    state["events"].append(StructureEvent(
                        event_id=f"{base_event.event_id}:SR_CONFIRMATION:{occurred_at}",
                        event_type="SR_CONFIRMATION", symbol=base_event.symbol,
                        timeframe="4H", direction=direction, occurred_at=occurred_at,
                        level=center, anchor_time=base_event.occurred_at,
                        anchor_level=center, invalidation_level=invalidation,
                        metrics={
                            "atr": event_atr, "body_atr": body_atr,
                            "close_location": self._clamp(close_location),
                            "rejection_wick": self._clamp(rejection_wick),
                            "acceptance_beyond_zone_atr": float(beyond_edge_atr),
                        },
                        details={
                            "bar_index": index, "base_event_id": base_event.event_id,
                            "interaction_type": kind, "touch_time": state.get("touch_time"),
                            "zone_low": low_bound, "zone_high": high_bound,
                            "zone_center": center, "reference_level": defended_edge,
                            "entry_reference": float(entry_reference),
                            "confirmation_open": open_price, "confirmation_high": high,
                            "confirmation_low": low, "confirmation_close": close,
                            "defended_level": self._finite(state.get("defended_level"), 0.0),
                        },
                    ))
                    state["confirmed"] = True

            state["processed_through"] = occurred_at
            processed_ts = occurred_ts
            if state.get("confirmed") or state.get("invalidated"):
                break

        return [event.model_copy(deep=False) for event in state.get("events", [])]

    # ------------------------------------------------------------------
    # Candidate wake facts (not entry classifications)
    # ------------------------------------------------------------------

    @classmethod
    def _candidate_family_for(cls, event: StructureEvent) -> Optional[str]:
        event_type = str(event.event_type or "").upper()
        if event_type in cls.CANDIDATE_WAKE_EVENTS:
            return cls.CANDIDATE_FAMILY
        if event_type == "LIQUIDITY_SWEEP":
            return None
        raise ValueError(f"Unsupported structure fact: {event.event_type}")

    @staticmethod
    def _candidate_id(base_event: StructureEvent) -> str:
        return f"{base_event.event_id}:SR_INTERACTION"

    def _recent_matching_sweep(
        self,
        *,
        base_event: StructureEvent,
        all_events: List[
            StructureEvent
        ],
    ) -> Optional[
        StructureEvent
    ]:
        """Attach a recent same-direction sweep as supporting interaction evidence."""

        base_index = int(
            base_event.details.get(
                "bar_index",
                -1,
            )
        )

        if base_index < 0:
            return None

        candidates: list[
            StructureEvent
        ] = []

        for event in all_events:
            if (
                event.event_type
                != "LIQUIDITY_SWEEP"
            ):
                continue

            if (
                event.direction
                != base_event.direction
            ):
                continue

            event_index = int(
                event.details.get(
                    "bar_index",
                    -1,
                )
            )

            distance = (
                base_index
                - event_index
            )

            if (
                0
                <= distance
                <= self.SWEEP_LOOKBACK_BARS
            ):
                candidates.append(
                    event
                )

        if not candidates:
            return None

        return candidates[-1]


    def _candidate_invalidated(
        self,
        *,
        base_event: StructureEvent,
        frame: pd.DataFrame,
    ) -> bool:
        invalidation = (
            self._finite(
                base_event
                .invalidation_level
            )
        )

        if invalidation <= 0:
            return False

        base_index = int(
            base_event.details.get(
                "bar_index",
                -1,
            )
        )

        if base_index < 0:
            return False

        sign = (
            1
            if base_event.direction
            == "LONG"
            else -1
        )

        # 结构 Candidate 使用 close invalidation。
        # Stop execution 属于 Planner/Evaluator，
        # 不在这里使用 wick 模拟成交。
        for index in range(
            base_index + 1,
            len(frame),
        ):
            close = (
                self._finite(
                    frame.iloc[
                        index
                    ][
                        "close"
                    ]
                )
            )

            if (
                sign
                * (
                    close
                    - invalidation
                )
                <= 0
            ):
                return True

        return False

    # ------------------------------------------------------------------
    # Closed-bar confluence / passive-limit facts
    # ------------------------------------------------------------------

    @staticmethod
    def _closed_bar_contract(frame: pd.DataFrame) -> bool:
        """Fail closed when the signal frame cannot prove candle closure.

        Swing recommendation may observe a live price elsewhere, but structure,
        confluence and candidate creation only consume rows with explicit
        ``close_time``.  Historical backtests satisfy the same contract.
        """

        if frame is None or frame.empty or "close_time" not in frame.columns:
            return False

        values = pd.to_datetime(
            frame["close_time"],
            errors="coerce",
            utc=True,
        )

        if values.isna().any():
            return False

        if not bool(values.is_monotonic_increasing):
            return False

        # A provider may expose the currently-forming candle with a future
        # close_time.  Such a row is not allowed to create Swing structure,
        # confluence, evidence, or a new recommendation.
        now_utc = pd.Timestamp.now(tz="UTC")
        if values.iloc[-1] > now_utc:
            return False

        return True

    @classmethod
    def _daily_reference_levels_as_of(
        cls,
        daily_frame: pd.DataFrame,
        *,
        event_time: str,
    ) -> list[dict[str, Any]]:
        """Return causal daily/weekly/Monday reference levels.

        These are structure references, not order-book liquidity claims.
        """

        if daily_frame is None or daily_frame.empty:
            return []

        time_col = "close_time" if "close_time" in daily_frame.columns else None
        if time_col is None:
            return []

        times = pd.to_datetime(
            daily_frame[time_col],
            errors="coerce",
            utc=True,
        ).dt.tz_convert(None)

        cutoff = cls._time(event_time)
        valid = daily_frame.loc[
            times <= cutoff
        ].copy()

        if valid.empty:
            return []

        valid["_close_time"] = pd.to_datetime(
            valid[time_col],
            errors="coerce",
            utc=True,
        ).dt.tz_convert(None)

        result: list[dict[str, Any]] = []

        def add(price: Any, source: str, category: str) -> None:
            value = cls._finite(price)
            if value > 0:
                result.append({
                    "price": float(value),
                    "source": source,
                    "category": category,
                })

        previous_day = valid.iloc[-1]
        add(previous_day.get("high"), "PREVIOUS_DAY_HIGH", "DAILY_LEVEL")
        add(previous_day.get("low"), "PREVIOUS_DAY_LOW", "DAILY_LEVEL")

        event_ts = cutoff
        event_iso = event_ts.isocalendar()
        current_week_key = (int(event_iso.year), int(event_iso.week))

        week_keys = valid["_close_time"].map(
            lambda value: (
                int(value.isocalendar().year),
                int(value.isocalendar().week),
            )
        )

        prior_week_mask = week_keys.map(
            lambda key: key < current_week_key
        )

        prior_weeks = valid.loc[prior_week_mask].copy()
        if not prior_weeks.empty:
            prior_week_keys = prior_weeks["_close_time"].map(
                lambda value: (
                    int(value.isocalendar().year),
                    int(value.isocalendar().week),
                )
            )
            last_key = prior_week_keys.iloc[-1]
            last_week = prior_weeks.loc[
                prior_week_keys == last_key
            ]
            if not last_week.empty:
                add(last_week["high"].max(), "PREVIOUS_WEEK_HIGH", "WEEKLY_LEVEL")
                add(last_week["low"].min(), "PREVIOUS_WEEK_LOW", "WEEKLY_LEVEL")

        same_week = valid.loc[
            week_keys == current_week_key
        ]
        monday = same_week.loc[
            same_week["_close_time"].dt.weekday == 0
        ]
        if not monday.empty:
            add(monday["high"].max(), "MONDAY_HIGH", "MONDAY_LEVEL")
            add(monday["low"].min(), "MONDAY_LOW", "MONDAY_LEVEL")

        return result

    def _structure_zone_facts(
        self,
        *,
        base_event: StructureEvent,
        frame: pd.DataFrame,
        daily_frame: pd.DataFrame,
        swing_highs: List[Dict[str, Any]],
        swing_lows: List[Dict[str, Any]],
        atr: pd.Series,
    ) -> Optional[Dict[str, Any]]:
        """Cached wrapper around the causal v23.9 market-structure S/R map.

        S/R facts for a candidate are defined strictly at the base-event bar.
        Appending later candles cannot change those facts, therefore backtest
        snapshots may safely reuse the same result.  This is a performance
        optimization only; it does not change the strategy contract.
        """
        base_index = int(base_event.details.get("bar_index", -1))
        if base_index < 0 or base_index >= len(frame):
            return None

        event_close = self._finite(frame.iloc[base_index].get("close"), 0.0)
        # Sliding backtest snapshots change the local bar index and the first
        # row of the 120-bar window.  Neither is part of candidate identity.
        # Once the event is first observed, its birth S/R facts must remain
        # fixed instead of being recomputed from a later shifted window.
        cache_key = (
            str(base_event.symbol),
            str(base_event.occurred_at),
            round(event_close, 10),
            ("NATIVE_1D_V23_51" if self.native_1d_zone_mode == "NATIVE_1D" else SR_ENGINE_VERSION),
        )
        if cache_key in self._structure_zone_cache:
            return self._structure_zone_cache[cache_key]

        if self.native_1d_zone_mode == "NATIVE_1D":
            event_atr = self._finite((base_event.metrics or {}).get("atr"), 0.0)
            result = self.native_1d_tape.facts(
                as_of=base_event.occurred_at,
                close_price=event_close,
                atr_for_distance=event_atr,
            ) if event_atr > 0 else None
        else:
            result = self._structure_zone_facts_uncached(
                base_event=base_event,
                frame=frame,
                daily_frame=daily_frame,
                swing_highs=swing_highs,
                swing_lows=swing_lows,
                atr=atr,
            )
        if len(self._structure_zone_cache) >= self._structure_zone_cache_max_entries:
            self._structure_zone_cache.clear()
        self._structure_zone_cache[cache_key] = result
        return result

    def _structure_zone_facts_uncached(
        self,
        *,
        base_event: StructureEvent,
        frame: pd.DataFrame,
        daily_frame: pd.DataFrame,
        swing_highs: List[Dict[str, Any]],
        swing_lows: List[Dict[str, Any]],
        atr: pd.Series,
    ) -> Optional[Dict[str, Any]]:
        """Build the causal S/R map and select the nearest structural decision area.

        v23.16 keeps structure-role-first selection and tightens passive admission: the wake event has no directional
        authority and EMA no longer chooses LONG/SHORT.  A selected SUPPORT
        produces a LONG candidate; a selected RESISTANCE produces a SHORT
        candidate.  Former opposite-role structure may be watched for a real
        role reversal, but cannot become a passive entry merely because price
        moved to the other side of it.

        Raw evidence is preserved for an AI reviewer; no probability score is
        introduced here.
        """
        base_index = int(base_event.details.get("bar_index", -1))
        if base_index < 0 or base_index >= len(frame):
            return None

        event_atr = self._finite(base_event.metrics.get("atr"), 0.0)
        if event_atr <= 0 and len(atr):
            event_atr = self._finite(atr.iloc[min(base_index, len(atr) - 1)], 0.0)
        if event_atr <= 0:
            return None

        birth_frame = frame.iloc[: base_index + 1].copy()

        sr_map = self.sr_engine.build_map(
            frame=frame,
            daily_frame=daily_frame,
            as_of_index=base_index,
            event_time=base_event.occurred_at,
            swing_highs=swing_highs,
            swing_lows=swing_lows,
            current_atr=event_atr,
        )
        entry_supports = list(sr_map.get("entry_supports") or [])
        entry_resistances = list(sr_map.get("entry_resistances") or [])
        target_supports = list(sr_map.get("target_supports") or [])
        target_resistances = list(sr_map.get("target_resistances") or [])

        entry_candidates = list(entry_supports) + list(entry_resistances)
        if self.sr_engine.config.construction_mode.upper() == "STRUCTURE_FIRST":
            # Defense in depth: the screener must not resurrect a challenged
            # or invalidated original role even if an upstream map regresses.
            entry_candidates = [z for z in entry_candidates
                                if z.get("role_status") in ("INTACT", "REESTABLISHED")
                                and z.get("side") == z.get("origin_role")
                                and bool(z.get("entry_eligible"))]
        if not entry_candidates:
            return None

        # v23.37: a nearby single, untested pivot may NOT crowd out a
        # slightly more distant established base. Qualify structure and role
        # first; use distance only as a local reachability constraint.
        if self.sr_engine.config.construction_mode.upper() == "STRUCTURE_FIRST":
            qualified = [z for z in entry_candidates if z.get("passive_eligible")]
            pool = qualified if qualified else entry_candidates
            closest = min(self._finite(z.get("distance_atr"), 999.0) for z in pool)
            nearby = [z for z in pool if
                      self._finite(z.get("distance_atr"), 999.0) <=
                      closest + float(self.sr_engine.config.entry_selection_band_atr)]
            rank = {"PRIMARY": 0, "STRONG": 1, "NORMAL": 2, "WEAK": 3}
            entry_zone = min(nearby, key=lambda z: (
                rank.get(str(z.get("grade") or "WEAK"), 4),
                -int(z.get("distinct_structural_episodes") or 0),
                -int(z.get("formation_wick_and_departure") or 0),
                -int(z.get("formation_confirmed_departures") or 0),
                self._finite(z.get("distance_atr"), 999.0),
                str(z.get("zone_id") or ""),
            ))
        else:
            entry_zone = min(entry_candidates, key=lambda z: self._finite(z.get("distance_atr"), 999.0))
        entry_side = str(entry_zone.get("side") or "").upper()
        if entry_side == "SUPPORT":
            trade_direction = "LONG"
            opposing_candidates = target_resistances
        elif entry_side == "RESISTANCE":
            trade_direction = "SHORT"
            opposing_candidates = target_supports
        else:
            return None
        if not opposing_candidates:
            return None
        opposing_zone = opposing_candidates[0]

        entry_center = self._finite(entry_zone.get("center"), 0.0)
        opposite_center = self._finite(opposing_zone.get("center"), 0.0)
        # v23.39: trading interval is the actually observed BODY reaction
        # core. Long wick extremes remain factual structural risk levels, but
        # may not masquerade as an equally tradeable multi-ATR price band.
        structure_first = self.sr_engine.config.construction_mode.upper() == "STRUCTURE_FIRST"
        if structure_first:
            zone_low = self._finite(entry_zone.get("core_low"), 0.0)
            zone_high = self._finite(entry_zone.get("core_high"), 0.0)
        else:
            zone_low = self._finite(entry_zone.get("zone_low"), 0.0)
            zone_high = self._finite(entry_zone.get("zone_high"), 0.0)
        if min(entry_center, opposite_center, zone_low, zone_high) <= 0 or zone_low >= zone_high:
            return None
        if trade_direction == "LONG" and opposite_center <= entry_center:
            return None
        if trade_direction == "SHORT" and opposite_center >= entry_center:
            return None

        interval_width_atr = abs(opposite_center - entry_center) / max(event_atr, 1e-12)
        # SL structural reference remains the *actual* outer wick extreme,
        # not the body entry band. Planner can reject excessive risk/RR.
        outer_low = self._finite(entry_zone.get("extreme_low"), zone_low)
        outer_high = self._finite(entry_zone.get("extreme_high"), zone_high)
        structural_invalidation = (
            outer_low - event_atr * 0.10
            if trade_direction == "LONG"
            else outer_high + event_atr * 0.10
        )
        entry_grade = str(entry_zone.get("grade") or "WEAK").upper()
        entry_kind = str(entry_zone.get("zone_kind") or "WEAK_REFERENCE").upper()
        location_qualified = bool(entry_zone.get("entry_eligible"))
        passive_eligible = bool(entry_zone.get("passive_eligible"))

        def selected_evidence(zone: Mapping[str, Any]) -> list[dict[str, Any]]:
            result: list[dict[str, Any]] = []
            for ref in list(zone.get("references") or []):
                result.append({
                    key: ref.get(key)
                    for key in (
                        "price", "method", "timeframe", "source",
                        "evidence_key", "independence_key", "prominence_atr", "relative_volume",
                        "fib_kind", "ratio", "anchor", "span", "age_bars", "is_projection",
                        "pivot_kind", "pivot_time", "known_time",
                    )
                    if ref.get(key) is not None
                })
            return result

        def compact_target(zone: Mapping[str, Any]) -> dict[str, Any]:
            # Historical wick is an extreme probe, not the whole resistance/
            # support acceptance band for TP/target-space decisions.
            target_core = self.sr_engine.config.construction_mode.upper() == "STRUCTURE_FIRST"
            return {
                "side": zone.get("side"),
                "center": self._finite(zone.get("center"), 0.0),
                "zone_low": self._finite(zone.get("core_low" if target_core else "zone_low"), 0.0),
                "zone_high": self._finite(zone.get("core_high" if target_core else "zone_high"), 0.0),
                "extreme_low": self._finite(zone.get("extreme_low"), 0.0),
                "extreme_high": self._finite(zone.get("extreme_high"), 0.0),
                "distance_atr": self._finite(zone.get("distance_atr"), 0.0),
                "grade": str(zone.get("grade") or "WEAK"),
                "zone_kind": str(zone.get("zone_kind") or "WEAK_REFERENCE"),
                "historical_validated": bool(zone.get("historical_validated")),
                "reaction_quality": str(zone.get("reaction_quality") or "NONE"),
                "meaningful_reaction_count": int(zone.get("meaningful_reaction_count") or 0),
                "reaction_rate": self._finite(zone.get("reaction_rate"), 0.0),
                "median_reaction_atr": self._finite(zone.get("median_reaction_atr"), 0.0),
                "sources": list(zone.get("sources") or []),
                "methods": list(zone.get("methods") or []),
                "timeframes": list(zone.get("timeframes") or []),
                "contains_projection": bool(zone.get("contains_projection")),
                "projection_only": bool(zone.get("projection_only")),
                "priority_score": self._finite(zone.get("priority_score"), 0.0),
                "target_tier": str(zone.get("target_tier") or "REFERENCE"),
                "hard_obstacle": bool(zone.get("hard_obstacle")),
                "structural_significance": str(zone.get("structural_significance") or "MINOR"),
                "significance_evidence": list(zone.get("significance_evidence") or []),
            }

        sr_market_state = dict(sr_map.get("market_state") or {})
        ai_context = dict(sr_map.get("ai_context") or {})
        ai_context.update({
            "selected_entry_zone": {
                "side": entry_zone.get("side"), "center": entry_center,
                "zone_low": zone_low, "zone_high": zone_high,
                "full_wick_zone_low": entry_zone.get("zone_low"),
                "full_wick_zone_high": entry_zone.get("zone_high"),
                "origin_algorithm": entry_zone.get("origin_algorithm"),
                "zone_id": entry_zone.get("zone_id"),
                "formed_at": entry_zone.get("formed_at"), "known_at": entry_zone.get("known_at"),
                "core_low": entry_zone.get("core_low"), "core_high": entry_zone.get("core_high"),
                "extreme_low": entry_zone.get("extreme_low"), "extreme_high": entry_zone.get("extreme_high"),
                "current_relevance": entry_zone.get("current_relevance"),
                "role_status": entry_zone.get("role_status"),
                "current_observed_role": entry_zone.get("current_observed_role"),
                "role_reversal_observed": entry_zone.get("role_reversal_observed"),
                "last_role_flip_at": entry_zone.get("last_role_flip_at"),
                "formation_facts": entry_zone.get("formation_facts", []),
                "core_width_atr": entry_zone.get("core_width_atr"),
                "core_has_observed_width": entry_zone.get("core_has_observed_width"),
                "core_geometry_type": entry_zone.get("core_geometry_type"),
                "full_wick_width_atr": entry_zone.get("full_wick_width_atr"),
                "last_extreme_break_at": entry_zone.get("last_extreme_break_at"),
                "opposite_role_retest_count": entry_zone.get("opposite_role_retest_count"),
                "distinct_structural_episodes": entry_zone.get("distinct_structural_episodes"),
                "interaction_completed_episodes": entry_zone.get("interaction_completed_episodes", []),
                "formed_age_days": entry_zone.get("formed_age_days"),
                "last_interaction_age_days": entry_zone.get("last_interaction_age_days"),
                "historical_interactions": entry_zone.get("interactions", []),
                "grade": entry_grade, "zone_kind": entry_kind,
                "historical_validated": bool(entry_zone.get("historical_validated")),
                "reaction_quality": entry_zone.get("reaction_quality"),
                "priority_score": entry_zone.get("priority_score"),
                "priority_score_is_probability": False,
                "structural_significance": entry_zone.get("structural_significance"),
                "significance_is_probability": False,
                "significance_evidence": list(entry_zone.get("significance_evidence") or []),
                "touch_count": entry_zone.get("touch_count"),
                "meaningful_reaction_count": entry_zone.get("meaningful_reaction_count"),
                "reaction_rate": entry_zone.get("reaction_rate"),
                "median_reaction_atr": entry_zone.get("median_reaction_atr"),
                "fresh": entry_zone.get("fresh"),
                "overtested": entry_zone.get("overtested"),
                "role_reversal_observed": entry_zone.get("role_reversal_observed"),
                "entry_role": entry_zone.get("entry_role"),
                "entry_role_proven": entry_zone.get("entry_role_proven"),
                "entry_role_confirmation_required": entry_zone.get("entry_role_confirmation_required"),
                "entry_role_reaction_count": entry_zone.get("entry_role_reaction_count"),
                "opposite_role_reaction_count": entry_zone.get("opposite_role_reaction_count"),
                "entry_role_anchor_count": entry_zone.get("entry_role_anchor_count"),
                "opposite_role_anchor_count": entry_zone.get("opposite_role_anchor_count"),
                "entry_role_structural_anchor_present": entry_zone.get("entry_role_structural_anchor_present"),
                "entry_role_anchor_not_opposed": entry_zone.get("entry_role_anchor_not_opposed"),
                "multi_timeframe_same_method": entry_zone.get("multi_timeframe_same_method"),
                "evidence": selected_evidence(entry_zone),
            },
            "selected_opposing_zone": compact_target(opposing_zone),
        })

        return {
            "location_qualified": location_qualified,
            "location_contract": "STRUCTURE_ROLE_FIRST_SR_MAP",
            "trade_direction": trade_direction,
            "sr_engine_version": SR_ENGINE_VERSION,
            "strength_semantics": "HISTORY_FIRST_MAJOR_MINOR_SIGNIFICANCE_NOT_WIN_PROBABILITY",
            "entry_zone_side": str(entry_zone.get("side") or ""),
            "entry_zone_id": str(entry_zone.get("zone_id") or ""),
            "entry_zone_known_at": entry_zone.get("known_at"),
            "entry_zone_current_relevance": entry_zone.get("current_relevance"),
            "entry_zone_role_status": entry_zone.get("role_status"),
            "entry_zone_current_observed_role": entry_zone.get("current_observed_role"),
            "entry_zone_core_geometry_type": entry_zone.get("core_geometry_type"),
            "entry_zone_last_extreme_break_at": entry_zone.get("last_extreme_break_at"),
            "entry_zone_distinct_structure_episodes": int(entry_zone.get("distinct_structural_episodes") or 0),
            "entry_zone_formation_wick_reclaims": int(entry_zone.get("formation_wick_reclaims") or 0),
            "entry_zone_formation_confirmed_departures": int(entry_zone.get("formation_confirmed_departures") or 0),
            "entry_zone_class": entry_grade,
            "entry_zone_kind": entry_kind,
            "entry_zone_historical_validated": bool(entry_zone.get("historical_validated")),
            "entry_zone_reaction_quality": str(entry_zone.get("reaction_quality") or "NONE"),
            "entry_zone_structural_significance": str(entry_zone.get("structural_significance") or "MINOR"),
            "entry_zone_significance_evidence": list(entry_zone.get("significance_evidence") or []),
            "entry_zone_reaction_rate": self._finite(entry_zone.get("reaction_rate"), 0.0),
            "zone_low": zone_low,
            "zone_high": zone_high,
            "zone_midpoint": (zone_low + zone_high) / 2.0,
            "entry_zone_center": entry_center,
            "entry_zone_sources": list(entry_zone.get("sources") or []),
            "entry_zone_methods": list(entry_zone.get("methods") or []),
            "entry_zone_timeframes": list(entry_zone.get("timeframes") or []),
            "entry_zone_evidence_count": int(entry_zone.get("evidence_count") or 0),
            "entry_zone_independent_evidence_count": int(entry_zone.get("independent_evidence_count") or 0),
            "entry_zone_multi_anchor_fibonacci_confluence": bool(entry_zone.get("multi_anchor_fibonacci_confluence")),
            "entry_zone_multi_timeframe_ema_confluence": bool(entry_zone.get("multi_timeframe_ema_confluence")),
            "entry_zone_priority_score": self._finite(entry_zone.get("priority_score"), 0.0),
            "entry_zone_touch_count": int(entry_zone.get("touch_count") or 0),
            "entry_zone_reaction_count": int(entry_zone.get("meaningful_reaction_count") or 0),
            "entry_zone_median_reaction_atr": self._finite(entry_zone.get("median_reaction_atr"), 0.0),
            "entry_zone_role": str(entry_zone.get("entry_role") or ""),
            "entry_zone_role_proven": bool(entry_zone.get("entry_role_proven")),
            "entry_zone_role_confirmation_required": bool(entry_zone.get("entry_role_confirmation_required")),
            "entry_zone_role_reaction_count": int(entry_zone.get("entry_role_reaction_count") or 0),
            "entry_zone_opposite_role_reaction_count": int(entry_zone.get("opposite_role_reaction_count") or 0),
            "entry_zone_role_anchor_count": int(entry_zone.get("entry_role_anchor_count") or 0),
            "entry_zone_opposite_role_anchor_count": int(entry_zone.get("opposite_role_anchor_count") or 0),
            "entry_zone_role_structural_anchor_present": bool(
                entry_zone.get("entry_role_structural_anchor_present")
            ),
            "entry_zone_role_anchor_not_opposed": bool(
                entry_zone.get("entry_role_anchor_not_opposed")
            ),
            "entry_zone_fresh": bool(entry_zone.get("fresh")),
            "entry_zone_overtested": bool(entry_zone.get("overtested")),
            "entry_zone_role_reversal": bool(entry_zone.get("role_reversal_observed")),
            "entry_zone_multi_timeframe_same_method": bool(entry_zone.get("multi_timeframe_same_method")),
            "opposing_zone_side": str(opposing_zone.get("side") or ""),
            "opposing_zone_class": str(opposing_zone.get("grade") or ""),
            "opposing_zone_kind": str(opposing_zone.get("zone_kind") or ""),
            "opposing_zone_historical_validated": bool(opposing_zone.get("historical_validated")),
            "opposing_zone_structural_significance": str(opposing_zone.get("structural_significance") or "MINOR"),
            "opposing_zone_significance_evidence": list(opposing_zone.get("significance_evidence") or []),
            "opposing_zone_center": opposite_center,
            "opposing_zone_low": self._finite(opposing_zone.get("core_low" if structure_first else "zone_low"), 0.0),
            "opposing_zone_high": self._finite(opposing_zone.get("core_high" if structure_first else "zone_high"), 0.0),
            "opposing_zone_sources": list(opposing_zone.get("sources") or []),
            "trade_interval_low": min(entry_center, opposite_center),
            "trade_interval_high": max(entry_center, opposite_center),
            "trade_interval_width_atr": interval_width_atr,
            "structural_invalidation": structural_invalidation,
            "passive_eligible": passive_eligible,
            "sr_market_state": sr_market_state,
            "price_discovery_mode": bool(
                sr_market_state.get("price_discovery_above")
                if trade_direction == "LONG"
                else sr_market_state.get("price_discovery_below")
            ),
            "structure_vacuum_ahead": bool(
                sr_market_state.get("structure_vacuum_above")
                if trade_direction == "LONG"
                else sr_market_state.get("structure_vacuum_below")
            ),
            "sr_target_zones": [
                compact_target(zone)
                for zone in opposing_candidates[:10]
            ],
            "ai_sr_context": ai_context,
            "created_from_closed_bars": True,
            "decision_reference_close": self._finite(birth_frame.iloc[-1].get("close"), 0.0),
        }

    def _passive_confluence_facts(
        self,
        *,
        structure_zone_facts: Optional[Mapping[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Compact pre-touch LIMIT contract for a validated entry zone."""
        if not isinstance(structure_zone_facts, Mapping):
            return None
        if not bool(structure_zone_facts.get("passive_eligible")):
            return None
        result = {
            "entry_policy": "PASSIVE_LIMIT",
            "zone_low": self._finite(structure_zone_facts.get("zone_low"), 0.0),
            "zone_high": self._finite(structure_zone_facts.get("zone_high"), 0.0),
            "zone_midpoint": self._finite(structure_zone_facts.get("zone_midpoint"), 0.0),
            "entry_zone_center": self._finite(structure_zone_facts.get("entry_zone_center"), 0.0),
            "entry_zone_class": str(structure_zone_facts.get("entry_zone_class") or ""),
            "entry_zone_kind": str(structure_zone_facts.get("entry_zone_kind") or ""),
            "entry_zone_structural_significance": str(
                structure_zone_facts.get("entry_zone_structural_significance") or "MINOR"
            ),
            "confluence_score": 0.0,
            "confluence_score_semantics": "DEPRECATED_NOT_A_PROBABILITY",
            "confluence_sources": list(structure_zone_facts.get("entry_zone_sources") or []),
            "confluence_categories": list(structure_zone_facts.get("entry_zone_methods") or []),
            "confluence_admission": "ROLE_PROVEN_WITH_SAME_ROLE_STRUCTURAL_ANCHOR_NOT_OPPOSED_BY_MORE_OPPOSITE_ANCHORS",
            "created_from_closed_bars": bool(structure_zone_facts.get("created_from_closed_bars")),
        }
        native = structure_zone_facts.get("native_1d_zone")
        if isinstance(native, Mapping) and native:
            result.update({
                "zone_id": str(structure_zone_facts["entry_zone_id"]),
                "sr_algorithm": str(native["algorithm"]),
                "native_1d_zone_required": True,
                "native_1d_zone": dict(native),
                "stop_buffer_price": float(structure_zone_facts["native_stop_buffer_price"]),
            })
        return result

    def _momentum_facts(
        self,
        *,
        base_event: StructureEvent,
    ) -> Optional[Dict[str, Any]]:
        """Momentum continuation is disabled in v23.6.

        The independent fact audit did not show stable directional follow-through
        for BOS/BREAKOUT labels.  Until a separate large-sample contract proves
        incremental edge, a close-through-structure event cannot create a market
        entry by itself.
        """
        return None

    def _participation_facts(
        self,
        *,
        frame: pd.DataFrame,
        event: StructureEvent,
    ) -> Dict[str, Any]:
        """Relative-volume + price-response facts, never order-book inference."""

        index = int(event.details.get("bar_index", -1))
        if index < 0 or index >= len(frame) or "volume" not in frame.columns:
            return {"available": False, "reason": "VOLUME_UNAVAILABLE"}

        row = frame.iloc[index]
        current_volume = self._finite(row.get("volume"), 0.0)
        start = max(0, index - 20)
        history = pd.to_numeric(
            frame.iloc[start:index].get("volume"),
            errors="coerce",
        ).dropna()
        history = history.loc[history > 0]
        if current_volume <= 0 or history.empty:
            return {"available": False, "reason": "VOLUME_HISTORY_INSUFFICIENT"}

        median_volume = float(history.median())
        if median_volume <= 0:
            return {"available": False, "reason": "VOLUME_MEDIAN_INVALID"}

        open_price = self._finite(row.get("open"), 0.0)
        high = self._finite(row.get("high"), 0.0)
        low = self._finite(row.get("low"), 0.0)
        close = self._finite(row.get("close"), 0.0)
        candle_range = max(high - low, 1e-12)
        direction = str(event.direction).upper()
        directional_body = (
            close > open_price
            if direction == "LONG"
            else close < open_price
        )
        rejection_ratio = (
            (min(open_price, close) - low) / candle_range
            if direction == "LONG"
            else (high - max(open_price, close)) / candle_range
        )
        directional_close_location = (
            (close - low) / candle_range
            if direction == "LONG"
            else (high - close) / candle_range
        )

        return {
            "available": True,
            "rvol": float(current_volume / median_volume),
            "median_volume": float(median_volume),
            "directional_body": bool(directional_body),
            "rejection_ratio": float(self._clamp(rejection_ratio)),
            "directional_close_location": float(self._clamp(directional_close_location)),
            "interpretation": "PARTICIPATION_WITH_PRICE_RESPONSE",
        }

    def _candidate_stage(
        self,
        *,
        base_event: StructureEvent,
        follow_ups: List[StructureEvent],
        current_index: int,
        invalidated: bool,
        passive_ready: bool = False,
        location_ready: bool = False,
        location_reasons: Optional[List[str]] = None,
    ) -> tuple[str, list[str], str]:
        """Advance the single S/R-interaction lifecycle."""
        types = {str(event.event_type or "").upper() for event in follow_ups}
        if invalidated or "SR_INVALIDATION" in types:
            return "INVALIDATED", ["STRUCTURE_INVALIDATED"], "STRUCTURE_INVALIDATED"

        base_index = int((base_event.details or {}).get("bar_index", current_index))
        bars_alive = max(current_index-base_index, 0)
        if bars_alive > self.MAX_CANDIDATE_BARS:
            return "EXPIRED", ["EXPIRED"], "CANDIDATE_EXPIRED"

        has_touch = "SR_TOUCH" in types
        has_confirmation = "SR_CONFIRMATION" in types
        if has_confirmation:
            if not location_ready:
                return "DEVELOPING", list(location_reasons or ["STRUCTURE_ZONE_NOT_QUALIFIED"]), ""
            # A late 4H confirmation is NOT an entry trigger.  For the
            # first-touch LIMIT strategy the order must already have been
            # issued from pre-touch, closed-bar S/R facts.  No retroactive
            # order may be placed after price has interacted with the zone.
            return "DEVELOPING", [
                "PRICE_ACTION_CONFIRMED",
                "WAITING_SR_HOLD_AFTER_CONFIRMATION",
            ], ""

        if passive_ready and not has_touch:
            return "CONFIRMED", [
                "SETUP_READY", "STRUCTURE_RANGE_READY",
                "PASSIVE_LIMIT_READY", "PASSIVE_LIMIT_ARMED",
                "LOCATION_CONFLUENCE_READY",
            ], ""

        if has_touch:
            return "DEVELOPING", ["WAITING_SR_CONFIRMATION"], ""
        return "DETECTED", ["WAITING_SR_TOUCH"], ""

    # ------------------------------------------------------------------
    # Scorer features adapter
    # ------------------------------------------------------------------

    @staticmethod
    def _scorer_features(
        feature_bundle: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Do not forward generic technical indicators into trade confidence.

        v23.7 intentionally prevents RSI/MACD/ADX/volume/FVG/OB and other
        feature-layer signals from leaking into Swing evidence.  The caller
        explicitly injects only structure-zone facts below.
        """
        return {}

    # ------------------------------------------------------------------
    # Candidate creation
    # ------------------------------------------------------------------

    def _build_candidate(
        self,
        *,
        base_event: StructureEvent,
        all_events: List[
            StructureEvent
        ],
        frame: pd.DataFrame,
        daily_frame: pd.DataFrame,
        swing_highs: List[Dict[str, Any]],
        swing_lows: List[Dict[str, Any]],
        atr: pd.Series,
        market_states: Dict[
            str,
            MarketStateSnapshot,
        ],
        feature_bundle: Mapping[
            str,
            Any,
        ],
        market_type: str,
        current_time: str,
    ) -> SwingCandidate:
        candidate_family = self._candidate_family_for(base_event)
        if candidate_family is None:
            raise ValueError("LIQUIDITY_SWEEP is evidence-only and cannot build a standalone Candidate")

        structure_zone_facts = self._structure_zone_facts(
            base_event=base_event,
            frame=frame,
            daily_frame=daily_frame,
            swing_highs=swing_highs,
            swing_lows=swing_lows,
            atr=atr,
        )
        passive_facts = self._passive_confluence_facts(
            structure_zone_facts=structure_zone_facts,
        )
        momentum_facts = None

        # The legacy structure event only wakes up the lifecycle.  v23.16
        # derives trade direction from the selected S/R role itself; the wake
        # event label/direction carries no predictive authority.
        enriched_details = dict(base_event.details or {})
        enriched_details["candidate_trigger"] = True
        enriched_details["trigger_event_type"] = str(base_event.event_type)
        enriched_details["trigger_event_direction"] = str(base_event.direction)
        enriched_details["candidate_family"] = self.CANDIDATE_FAMILY
        if structure_zone_facts is not None:
            enriched_details["structure_zone_facts"] = dict(structure_zone_facts)
        if passive_facts is not None:
            enriched_details["setup_facts"] = dict(passive_facts)
        event_update = {"details": enriched_details}
        if structure_zone_facts is not None:
            trade_direction = str(structure_zone_facts.get("trade_direction") or "").upper()
            if trade_direction in {"LONG", "SHORT"}:
                event_update["direction"] = trade_direction
        base_event = base_event.model_copy(update=event_update, deep=False)

        follow_ups: List[StructureEvent] = []
        if structure_zone_facts is not None:
            follow_ups = self._sr_follow_up_events(
                base_event=base_event, frame=frame, atr=atr,
                zone_low=self._finite(structure_zone_facts.get("zone_low"), 0.0),
                zone_high=self._finite(structure_zone_facts.get("zone_high"), 0.0),
                zone_center=self._finite(structure_zone_facts.get("entry_zone_center"), 0.0),
                invalidation_level=self._finite(structure_zone_facts.get("structural_invalidation"), 0.0),
            )

        events: List[
            StructureEvent
        ] = []

        prior_sweep = (
            self._recent_matching_sweep(
                base_event=(
                    base_event
                ),
                all_events=(
                    all_events
                ),
            )
        )

        if (
            prior_sweep
            is not None
        ):
            events.append(
                prior_sweep
            )

        events.append(base_event)
        events.extend(follow_ups)

        invalidated = False
        if structure_zone_facts:
            structural_invalidation = self._finite(
                structure_zone_facts.get("structural_invalidation"), 0.0
            )
            current_close = self._finite(frame.iloc[-1].get("close"), 0.0)
            if structural_invalidation > 0 and current_close > 0:
                invalidated = bool(
                    current_close <= structural_invalidation
                    if str(base_event.direction).upper() == "LONG"
                    else current_close >= structural_invalidation
                )

        (
            stage,
            reason_codes,
            invalidation_reason,
        ) = self._candidate_stage(
            base_event=(
                base_event
            ),
            follow_ups=(
                follow_ups
            ),
            current_index=(
                len(frame)
                - 1
            ),
            invalidated=(
                invalidated
            ),
            passive_ready=(passive_facts is not None),
            location_ready=bool(
                structure_zone_facts
                and structure_zone_facts.get("location_qualified")
            ),
            location_reasons=["STRUCTURE_ZONE_NOT_QUALIFIED"],
        )

        created_at = (
            base_event
            .occurred_at
        )

        created_timestamp = (
            self._time(
                created_at
            )
        )

        expires_at = (
            created_timestamp
            + pd.Timedelta(
                hours=(
                    4
                    * self.MAX_CANDIDATE_BARS
                )
            )
        ).isoformat()

        candidate = (
            SwingCandidate(
                candidate_id=(
                    self._candidate_id(base_event)
                ),
                symbol=(
                    base_event.symbol
                ),
                strategy_style="SWING",
                market_type=(
                    market_type
                ),
                direction=(
                    base_event.direction
                ),
                stage=(
                    stage
                ),
                created_at=(
                    created_at
                ),
                updated_at=(
                    current_time
                ),
                expires_at=(
                    expires_at
                ),
                playbook=self.CANDIDATE_FAMILY,
                anchor_level=(
                    structure_zone_facts.get("entry_zone_center")
                    if structure_zone_facts
                    else base_event.level
                ),
                invalidation_level=(
                    structure_zone_facts.get("structural_invalidation")
                    if structure_zone_facts
                    else base_event.invalidation_level
                ),
                market_state={},
                events=(
                    events
                ),
                reason_codes=(
                    reason_codes
                ),
                invalidation_reason=(
                    invalidation_reason
                ),
                strategy_version=(
                    "swing-candidate-2026-10-v23.21-confirmed-retest-active"
                ),
                data_as_of=(
                    current_time
                ),
            )
        )

        scorer_features = self._scorer_features(feature_bundle)
        scorer_features["setup_facts"] = passive_facts or {}
        scorer_features["structure_zone_facts"] = structure_zone_facts or {}
        # No generic indicator / participation confidence enters the scorer.

        evidence = self.evidence_scorer.score(
            candidate,
            features=scorer_features,
            scored_at=current_time,
        )

        return (
            candidate.model_copy(
                update={
                    "evidence": (
                        evidence
                    )
                },
                deep=False,
            )
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def screen_candidates(
        self,
        snapshots: Dict[
            str,
            pd.DataFrame,
        ],
        *,
        symbol: str,
        market_type: str = (
            "PERPETUAL"
        ),
    ) -> List[
        SwingCandidate
    ]:
        """返回当前时刻所有 Active Swing Candidates.

        Active:
            DETECTED
            DEVELOPING
            CONFIRMED

        Terminal Candidates:
            INVALIDATED
            EXPIRED

        Terminal Candidate 仍记录在：
            self.last_candidates
            self.last_diagnostics

        但不会作为当前机会返回。

        注意：
            CONFIRMED 是兼容字段，语义为 SETUP_READY；
            不代表一定发生了回踩确认，也不代表 ACTIONABLE。
        """

        diagnostics = (
            self._empty_diagnostics()
        )

        self.last_diagnostics = (
            diagnostics
        )

        self.last_events = []
        self.last_candidates = []

        daily = self._snapshot_frame(snapshots.get("1d"), self.MIN_DAILY_BARS)
        h4 = self._snapshot_frame(snapshots.get("4h"), self.MIN_H4_BARS)

        if (
            daily is None
            or h4 is None
        ):
            return []

        if (
            "datetime"
            not in daily.columns
            or "datetime"
            not in h4.columns
        ):
            return []

        # Structure/recommendation must never consume an unfinished signal bar.
        # The data layer is expected to supply closed candles and this contract
        # is verified here by requiring explicit monotonic close_time fields.
        if (
            not self._closed_bar_contract(daily)
            or not self._closed_bar_contract(h4)
        ):
            return []

        diagnostics[
            "input_valid"
        ] = 1

        current_time = (
            self._bar_time(
                h4,
                len(h4) - 1,
            )
        )

        normalized_market_type = (
            self._market_type(
                market_type
            )
        )

        cache_scope = (str(symbol).upper(), str(normalized_market_type).upper())
        if self._structure_zone_cache_scope != cache_scope:
            self._structure_zone_cache.clear()
            self._sr_interaction_cache.clear()
            self.sr_history.clear()
            self.native_1d_tape = NativeDailyZoneTape()
            self._structure_zone_cache_scope = cache_scope

        # The generic S/R layer remembers only already-supplied closed candles.
        # This restores deep historical reaction context even though historical
        # backtest snapshots themselves are sliding windows.
        self.sr_history.update("4H", h4)
        self.sr_history.update("1D", daily)
        if self.native_1d_zone_mode == "NATIVE_1D":
            # Only closed daily bars <= the H4 decision time are ingested.
            try:
                self.native_1d_tape.append(daily, through=current_time)
                # BTC v23.48 research starts on 2020-01-01. Native LONG
                # fractal origin indices and pre-existing zones cannot be
                # reproduced from a shorter first sliding-window snapshot.
                if self._symbol_key(symbol) == "BTCUSDT":
                    first = self.native_1d_tape.first_close
                    if first is None or first.date() > pd.Timestamp("2020-01-01").date():
                        raise ValueError("NATIVE_1D_BTC_2020_PREWARM_REQUIRED")
            except ValueError as exc:
                self.last_diagnostics["native_1d_data_error"] = str(exc)
                return []

        # --------------------------------------------------------------
        # Minimal causal feature path
        # --------------------------------------------------------------
        # v23.7+ deliberately removed generic indicator confidence from Swing.
        # _scorer_features() returns {}, therefore constructing the old full
        # RSI/MACD/ADX/FVG/OB feature bundle on every 4H decision was pure
        # duplicate CPU work.  Keep only the features that the structure engine
        # actually consumes below: confirmed pivots + ATR + EMA inside S/R.
        feature_bundle: Mapping[str, Any] = {}
        market_states: Dict[str, MarketStateSnapshot] = {}

        # --------------------------------------------------------------
        # Causal confirmed pivots
        # --------------------------------------------------------------

        (
            h4_highs,
            h4_lows,
        ) = self._pivots(
            h4
        )

        atr = atr_series(
            h4,
            self.feature_config.atr_period,
        )

        # --------------------------------------------------------------
        # Structure Events
        # --------------------------------------------------------------

        base_events = (
            self._detect_base_events(
                frame=(
                    h4
                ),
                swing_highs=(
                    h4_highs
                ),
                swing_lows=(
                    h4_lows
                ),
                atr=(
                    atr
                ),
                symbol=(
                    symbol
                ),
            )
        )

        self.last_events = list(
            base_events
        )

        diagnostics[
            "structure_events"
        ] = len(
            base_events
        )

        for event in (
            base_events
        ):
            if (
                event.event_type
                == "BOS"
            ):
                diagnostics[
                    "bos_events"
                ] += 1

            elif (
                event.event_type
                == "MSS"
            ):
                diagnostics[
                    "mss_events"
                ] += 1

            elif (
                event.event_type
                == "BREAKOUT"
            ):
                diagnostics[
                    "breakout_events"
                ] += 1

            elif (
                event.event_type
                == "LIQUIDITY_SWEEP"
            ):
                diagnostics[
                    "liquidity_sweeps"
                ] += 1

        # --------------------------------------------------------------
        # Candidate Lifecycle
        # --------------------------------------------------------------

        candidates: List[
            SwingCandidate
        ] = []

        for base_event in (
            base_events
        ):
            candidate_family = self._candidate_family_for(base_event)

            if candidate_family is None:
                # Keep sweep in last_events for evidence / MSS context, but do
                # not let it create a standalone liquidity-only Candidate.
                diagnostics["liquidity_sweeps_evidence_only"] += 1
                diagnostics["liquidity_only_candidates_suppressed"] += 1
                continue

            candidate = (
                self._build_candidate(
                    base_event=(
                        base_event
                    ),
                    all_events=(
                        base_events
                    ),
                    frame=(
                        h4
                    ),
                    daily_frame=(
                        daily
                    ),
                    swing_highs=(
                        h4_highs
                    ),
                    swing_lows=(
                        h4_lows
                    ),
                    atr=(
                        atr
                    ),
                    market_states=(
                        market_states
                    ),
                    feature_bundle=(
                        feature_bundle
                    ),
                    market_type=(
                        normalized_market_type
                    ),
                    current_time=(
                        current_time
                    ),
                )
            )

            candidates.append(
                candidate
            )

            diagnostics[
                "candidates_created"
            ] += 1

            diagnostics["sr_touch_events"] += sum(
                1 for event in candidate.events if event.event_type == "SR_TOUCH"
            )
            diagnostics["sr_confirmation_events"] += sum(
                1 for event in candidate.events if event.event_type == "SR_CONFIRMATION"
            )
            diagnostics["sr_invalidation_events"] += sum(
                1 for event in candidate.events if event.event_type == "SR_INVALIDATION"
            )

            if "LOCATION_CONFLUENCE_READY" in candidate.reason_codes:
                diagnostics["confluence_fact_candidates"] += 1

            if "PASSIVE_LIMIT_READY" in candidate.reason_codes:
                diagnostics["passive_ready_candidates"] += 1

            if "PRICE_ACTION_CONFIRMED" in candidate.reason_codes:
                diagnostics["price_confirmed_candidates"] += 1

            if (
                candidate.stage
                == "DETECTED"
            ):
                diagnostics[
                    "candidates_detected"
                ] += 1

            elif (
                candidate.stage
                == "DEVELOPING"
            ):
                diagnostics[
                    "candidates_developing"
                ] += 1

            elif (
                candidate.stage
                == "CONFIRMED"
            ):
                diagnostics[
                    "candidates_setup_ready"
                ] += 1
                diagnostics[
                    "candidates_confirmed"
                ] += 1

            elif (
                candidate.stage
                == "INVALIDATED"
            ):
                diagnostics[
                    "candidates_invalidated"
                ] += 1

            elif (
                candidate.stage
                == "EXPIRED"
            ):
                diagnostics[
                    "candidates_expired"
                ] += 1

        self.last_candidates = (
            candidates
        )

        active = [
            candidate
            for candidate in candidates
            if candidate.stage
            in {
                "DETECTED",
                "DEVELOPING",
                "CONFIRMED",
            }
        ]

        # 新 Candidate 优先。
        active.sort(
            key=lambda candidate: (
                self._time(
                    candidate.created_at
                ),
                candidate.candidate_id,
            ),
            reverse=True,
        )

        diagnostics[
            "active_candidates"
        ] = len(
            active
        )

        diagnostics[
            "returned_candidates"
        ] = len(
            active
        )

        return active

    def screen(
        self,
        snapshots: Dict[
            str,
            pd.DataFrame,
        ],
        *,
        symbol: str,
        market_type: str = (
            "PERPETUAL"
        ),
    ) -> List[
        SwingCandidate
    ]:
        """SwingScreener 的唯一公开 screening API。

        与旧架构不同，本方法：

        - 不返回 market_context dict
        - 不返回 deterministic_trade_setup
        - 不返回 signal_state
        - 不返回 plan_ready
        - 不返回 allowed_actions
        - 不返回 Entry / Stop / Target
        - 不返回 RR
        - 不接收 include_watch

        它只返回 Candidate 列表。
        """

        return self.screen_candidates(
            snapshots,
            symbol=(
                symbol
            ),
            market_type=(
                market_type
            ),
        )


__all__ = [
    "SwingScreener",
]