# engine/planners/swing.py

"""Deterministic Swing Trade Planner.

最新架构职责：

SwingCandidate
    ↓
Trade Geometry
    ↓
Risk / Cost Calculation
    ↓
TradePlanBuildResult

Planner 只回答：

    “这个已经存在的 Candidate，现在能否构造出一个真实、可执行语义完整的
    TradePlan？如果不能，具体缺什么？”

Planner 可以：

- 根据 Candidate 的结构失效位构造 Stop；
- 根据 Feature Layer 已经识别的真实流动性/结构目标选择 Target；
- 根据 Candidate 的确认事件事实与 anchor 计算可执行 Entry Zone；
- 计算 gross RR；
- 计算交易成本后的 net RR；
- 调用 RiskManager 计算仓位；
- 返回 plan feasibility reason_codes。

Planner 严格禁止：

- 重新检测 BOS / MSS / Breakout；
- 重新判断市场方向；
- 创建或删除 Candidate；
- 推进 Candidate 生命周期；
- 计算 Evidence Score；
- 判断 WATCH；
- 判断 ACTIONABLE；
- 判断 NO_TRADE；
- 因 RR 不足删除 Candidate；
- 为了满足 RR 人工制造固定 2R / 3R 结构目标；
- 将固定 1R 风险管理止盈伪装成市场结构目标；
- 修改 Candidate direction；
- 使用未来数据。

最终 Recommendation State 必须由 RecommendationEngine 决定。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Mapping, Optional

from agent.schemas import (
    RiskMetrics,
    SwingCandidate,
    TradeAction,
    TradePlan,
    TradePlanBuildResult,
    TradePlanMetrics,
)
from engine.risk_manager import RiskManager
from cryptokolagent.analysis.market_structure.zone_stop import (
    NativeZoneStopError, stop_outside_native_wick,
)

try:
    from config.settings import settings
except Exception:
    settings = None


SWING_PLAN_VERSION = "swing-planner-2026-10-v23.53-native-1d-target-provenance"

DEFAULT_MIN_NET_RR = float(
    getattr(
        settings,
        "SWING_MIN_RISK_REWARD_RATIO",
        2.0,
    )
)

STOP_BUFFER_ATR = 0.15
ENTRY_ZONE_ATR = 0.10

# Crypto target-zone contract. 24/7 crypto routinely wicks through exact
# levels, so nearby references are clustered into ATR-normalized zones before
# they are classified as weak obstacles, strong obstacles or take-profit zones.
MIN_TP1_NET_RR = 1.0
MAX_STRATEGIC_TARGET_RANK = 2
MAX_TARGETS = 2
MANAGEMENT_TP_R = 1.0
TARGET_ZONE_MERGE_ATR = 0.22
TARGET_ZONE_MIN_RELATIVE = 0.00075
TARGET_FRONT_RUN_ATR = 0.04
QUALIFIED_TARGET_SCORE = 4.85
STRONG_OBSTACLE_SCORE = 3.55
H4_TARGET_SWING_LIMIT = 18
DAILY_TARGET_SWING_LIMIT = 10
WEEKLY_TARGET_SWING_LIMIT = 6


# ---------------------------------------------------------------------------
# Generic helpers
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


def _positive(
    value: Any,
) -> Optional[float]:
    number = _finite(
        value,
        float("nan"),
    )

    if (
        not math.isfinite(
            number
        )
        or number <= 0
    ):
        return None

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


def _dedupe_strings(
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


def _mapping(
    value: Any,
) -> Dict[str, Any]:
    return (
        dict(
            value
        )
        if isinstance(
            value,
            Mapping,
        )
        else {}
    )


def _latest_event(
    candidate: SwingCandidate,
    event_type: str,
):
    normalized = str(
        event_type
    ).upper()

    events = [
        event
        for event
        in candidate.events
        if str(
            event.event_type
        ).upper()
        == normalized
    ]

    return (
        events[-1]
        if events
        else None
    )


def _base_event(candidate: SwingCandidate):
    """Return the wake event without interpreting it as a trade playbook."""
    for event in candidate.events:
        details = _mapping(getattr(event, "details", None))
        if bool(details.get("candidate_trigger")):
            return event
    for event in candidate.events:
        if str(getattr(event, "event_type", "") or "").upper() in {"BOS", "MSS", "BREAKOUT"}:
            return event
    return None

def _setup_facts(candidate: SwingCandidate) -> Dict[str, Any]:
    """Candidate-level setup/location facts stored on the base event.

    Confluence is deliberately not a StructureEvent type.  The Screener keeps
    structure events pure and attaches setup facts to the causal base event.
    """

    event = _base_event(candidate)
    if event is None:
        return {}
    details = _mapping(getattr(event, "details", None))
    facts = details.get("setup_facts")
    return _mapping(facts)




# ---------------------------------------------------------------------------
# Feature access
# ---------------------------------------------------------------------------


def _timeframe_features(
    feature_bundle: Mapping[
        str,
        Any,
    ],
    key: str,
) -> Dict[str, Any]:
    return _mapping(
        feature_bundle.get(
            key
        )
    )


def _atr_from_features(
    feature_bundle: Mapping[
        str,
        Any,
    ],
) -> float:
    h4 = (
        _timeframe_features(
            feature_bundle,
            "h4",
        )
    )

    atr = _positive(
        h4.get(
            "atr"
        )
    )

    return (
        atr
        if atr is not None
        else 0.0
    )


def _current_price_from_features(
    feature_bundle: Mapping[
        str,
        Any,
    ],
) -> float:
    h4 = (
        _timeframe_features(
            feature_bundle,
            "h4",
        )
    )

    value = _positive(
        h4.get(
            "close"
        )
    )

    return (
        value
        if value is not None
        else 0.0
    )


# ---------------------------------------------------------------------------
# Entry construction
# ---------------------------------------------------------------------------


def _entry_policy(candidate: SwingCandidate) -> str:
    """Pre-touch S/R orders use a resting LIMIT, without price confirmation.

    A historical confirmation event is not retroactively a valid entry;
    only pre-touch, closed-bar qualified zones may arm resting orders.
    """
    if _latest_event(candidate, "SR_CONFIRMATION") is not None:
        return "CONFIRMATION"
    setup = _setup_facts(candidate)
    policy = str(setup.get("entry_policy") or "").upper()
    if policy in {"PASSIVE_LIMIT", "CONFIRMED_RETEST_LIMIT"}:
        return policy
    return "CONFIRMATION"


def _entry_mode(candidate: SwingCandidate) -> str:
    # The planner creates the LIMIT at the decision close.  A future
    # first touch fills it; no 1H defend/reclaim confirmation is needed.
    return (
        "PASSIVE_LIMIT"
        if _entry_policy(candidate) in {"PASSIVE_LIMIT", "CONFIRMED_RETEST_LIMIT"}
        else "SR_NATIVE_CONFIRMATION"
    )

def _standard_event_details(
    event: Any,
) -> Dict[str, Any]:
    """Return the standardized StructureEvent fact payload.

    Planner v7 intentionally does not infer execution prices from generic
    ``event.level`` / ``anchor_level`` fields.  Those fields describe the
    original structural level and were the reason v6 silently reproduced the
    old deep-entry geometry.
    """

    return _mapping(
        getattr(
            event,
            "details",
            None,
        )
    )


def _passive_confluence_entry_records(
    candidate: SwingCandidate,
) -> list[Dict[str, Any]]:
    """Convert Candidate location/confluence facts into passive references."""

    details = _setup_facts(candidate)
    if str(details.get("entry_policy") or "").upper() not in {
        "PASSIVE_LIMIT", "CONFIRMED_RETEST_LIMIT"
    }:
        return []

    low = _positive(details.get("zone_low"))
    high = _positive(details.get("zone_high"))
    midpoint = _positive(details.get("zone_midpoint"))
    if low is None or high is None or low >= high:
        return []
    if midpoint is None or not (low <= midpoint <= high):
        midpoint = (low + high) / 2.0

    base = _base_event(candidate)
    return [{
        "price": float(midpoint),
        "source": "SR_ZONE_MIDPOINT",
        "source_field": "candidate_trigger.details.setup_facts.zone_midpoint",
        "event_id": str(getattr(base, "event_id", "") or ""),
        "event_type": str(getattr(base, "event_type", "") or ""),
        "zone_low": float(low),
        "zone_high": float(high),
        "confluence_score": _finite(details.get("confluence_score"), 0.0),
        "confluence_sources": list(details.get("confluence_sources") or []),
        "created_from_closed_bars": bool(details.get("created_from_closed_bars")),
    }]


def _entry_reference_records(
    candidate: SwingCandidate,
) -> list[Dict[str, Any]]:
    """Select entry facts for the candidate's current execution policy.

    Native S/R confirmation takes precedence once it exists. Before first
    touch, a validated location may expose a resting passive-limit zone.
    """

    # The 4H SR_CONFIRMATION event remains observation-only.  v23.21 uses an
    # independent execution-level 1H defend/reclaim -> retest contract instead
    # of reviving the failed old 4H confirmation-retrace path.
    if _latest_event(candidate, "SR_CONFIRMATION") is not None:
        return []

    if _entry_policy(candidate) in {"PASSIVE_LIMIT", "CONFIRMED_RETEST_LIMIT"}:
        return _passive_confluence_entry_records(candidate)

    return []


def _passive_entry_reference(
    *,
    direction: str,
    price: float,
    current_price: float,
    invalidation: Optional[float],
) -> bool:
    """Require a LIMIT reference to remain on the passive side of market.

    A LONG buy limit above current market, or SHORT sell limit below current
    market, is marketable and would have different fill semantics. The Swing
    planner therefore does not convert a confirmed event into an implicit
    market order.
    """

    if price <= 0:
        return False

    if invalidation is not None:
        if (
            direction == "LONG"
            and price <= invalidation
        ):
            return False

        if (
            direction == "SHORT"
            and price >= invalidation
        ):
            return False

    if current_price <= 0:
        return True

    tolerance = max(
        abs(
            current_price
        ),
        1.0,
    ) * 1e-10

    if direction == "LONG":
        return (
            price
            <= current_price
            + tolerance
        )

    return (
        price
        >= current_price
        - tolerance
    )


def _entry_geometry(
    candidate: SwingCandidate,
    *,
    atr: float,
    current_price: float,
) -> tuple[
    Optional[
        list[float]
    ],
    Optional[
        float
    ],
    list[str],
    Dict[str, Any],
]:
    """Construct entry from confirmed lifecycle facts, then anchor fallback.

    Previous behavior always used ``candidate.anchor_level`` as entry. For
    liquidity sweeps that anchor can be several R behind the confirmed reclaim,
    producing both low fill rates and artificially high planned RR.

    New behavior:

    1. consume the standardized SR_CONFIRMATION contract;
    2. use its capped retracement reference near the defended zone edge;
    3. require the selected reference to remain a passive LIMIT price;
    4. fail closed when the standardized confirmation contract is missing;
    5. ATR only defines the execution zone width.

    No current-price chasing, generic anchor fallback, or fixed-R entry is
    introduced.
    """

    reasons: list[str] = []

    if atr <= 0:
        return (
            None,
            None,
            [
                "INVALID_ATR",
            ],
            {},
        )

    width = (
        atr
        * ENTRY_ZONE_ATR
    )

    if width <= 0:
        return (
            None,
            None,
            [
                "INVALID_ENTRY_ZONE_WIDTH",
            ],
            {},
        )

    invalidation = _positive(
        candidate.invalidation_level
    )

    references = (
        _entry_reference_records(
            candidate
        )
    )

    if not references:
        return (
            None,
            None,
            [
                "MISSING_ENTRY_REFERENCE",
            ],
            {},
        )

    selected: Optional[
        Dict[str, Any]
    ] = None

    rejected: list[
        Dict[str, Any]
    ] = []

    for record in references:
        price = _positive(
            record.get(
                "price"
            )
        )

        if price is None:
            continue

        if _passive_entry_reference(
            direction=(
                candidate.direction
            ),
            price=price,
            current_price=(
                current_price
            ),
            invalidation=(
                invalidation
            ),
        ):
            selected = dict(
                record
            )
            selected[
                "price"
            ] = float(
                price
            )
            break

        rejected.append(
            {
                "source": record.get(
                    "source"
                ),
                "price": float(
                    price
                ),
                "reason": (
                    "NOT_PASSIVE_OR_BEYOND_INVALIDATION"
                ),
            }
        )

    if selected is None:
        return (
            None,
            None,
            [
                "NO_PASSIVE_ENTRY_REFERENCE",
            ],
            {
                "entry_reference_candidates": (
                    references
                ),
                "entry_reference_rejected": (
                    rejected
                ),
            },
        )

    reference_entry = float(
        selected[
            "price"
        ]
    )

    passive_zone_low = _positive(
        selected.get("zone_low")
    )
    passive_zone_high = _positive(
        selected.get("zone_high")
    )

    # v23: entry_zone becomes an actual execution contract rather than display
    # metadata.  Keep the zone intentionally narrow (0.15 ATR total maximum)
    # around the causal structure reference.  The original passive geometry
    # is intersected with this narrow envelope instead of being allowed to
    # create a much wider execution range.
    if candidate.direction == "LONG":
        envelope = [
            reference_entry - width,
            reference_entry + width * 0.50,
        ]
    else:
        envelope = [
            reference_entry - width * 0.50,
            reference_entry + width,
        ]

    if (
        _entry_policy(candidate) in {"PASSIVE_LIMIT", "CONFIRMED_RETEST_LIMIT"}
        and passive_zone_low is not None
        and passive_zone_high is not None
        and passive_zone_low < passive_zone_high
    ):
        zone = [
            max(float(passive_zone_low), float(envelope[0])),
            min(float(passive_zone_high), float(envelope[1])),
        ]
        if zone[0] >= zone[1]:
            zone = list(envelope)
    else:
        zone = list(envelope)

    # LIMIT zones must remain passive at decision time.
    if current_price > 0:
        if candidate.direction == "LONG":
            zone[1] = min(zone[1], current_price)
        else:
            zone[0] = max(zone[0], current_price)

    zone = sorted(
        float(value)
        for value in zone
        if value > 0
    )

    if len(
        zone
    ) != 2:
        reasons.append(
            "INVALID_ENTRY_ZONE"
        )

        return (
            None,
            None,
            reasons,
            {
                "entry_source": (
                    selected.get(
                        "source"
                    )
                ),
            },
        )

    if not (
        zone[0]
        <= reference_entry
        <= zone[1]
    ):
        reasons.append(
            "ENTRY_REFERENCE_OUTSIDE_ZONE"
        )

        return (
            None,
            None,
            reasons,
            {
                "entry_source": (
                    selected.get(
                        "source"
                    )
                ),
            },
        )

    # Conservative first-touch execution: when price enters the published
    # zone from the market side, assume the least favorable boundary fill.
    # LONG fills at the upper boundary; SHORT fills at the lower boundary.
    entry = float(
        zone[1]
        if candidate.direction == "LONG"
        else zone[0]
    )

    if not _passive_entry_reference(
        direction=candidate.direction,
        price=entry,
        current_price=current_price,
        invalidation=invalidation,
    ):
        return (
            None,
            None,
            ["ENTRY_ZONE_NOT_PASSIVE"],
            {
                "entry_source": selected.get("source"),
                "entry_reference_price": reference_entry,
                "entry_zone": list(zone),
            },
        )

    anchor = _positive(
        candidate.anchor_level
    )

    metadata: Dict[
        str,
        Any,
    ] = {
        "entry_policy": (
            _entry_policy(candidate)
        ),
        "entry_source": (
            selected.get(
                "source"
            )
        ),
        "entry_source_field": (
            selected.get(
                "source_field"
            )
        ),
        "entry_source_event_id": (
            selected.get(
                "event_id"
            )
        ),
        "entry_source_event_type": (
            selected.get(
                "event_type"
            )
        ),
        "anchor_level": (
            anchor
        ),
        "entry_reference_price": (
            reference_entry
        ),
        "entry_execution_price": (
            entry
        ),
        "entry_execution_model": (
            "CONFIRMED_RETEST_ORIGINAL_LIMIT_GEOMETRY"
        ),
        "entry_zone_width": (
            zone[1] - zone[0]
        ),
        "entry_zone_width_atr": (
            (zone[1] - zone[0]) / atr
        ),
        "entry_reference_candidates": (
            references
        ),
        "entry_reference_rejected": (
            rejected
        ),
    }

    if current_price > 0:
        metadata[
            "entry_distance_atr"
        ] = (
            abs(
                current_price
                - entry
            )
            / atr
        )

    if anchor is not None:
        metadata[
            "entry_anchor_shift_atr"
        ] = (
            abs(
                entry
                - anchor
            )
            / atr
        )

    return (
        zone,
        entry,
        reasons,
        metadata,
    )


# ---------------------------------------------------------------------------
# Stop construction
# ---------------------------------------------------------------------------


def _stop_geometry(
    candidate: SwingCandidate,
    *,
    entry: float,
    atr: float,
) -> tuple[
    Optional[float],
    list[str],
]:
    """结构失效 + ATR noise buffer。

    ATR 不是 stop 的核心失效依据。
    """

    reasons: list[str] = []

    invalidation = _positive(
        candidate.invalidation_level
    )

    if invalidation is None:
        return (
            None,
            [
                "MISSING_STRUCTURAL_INVALIDATION",
            ],
        )

    if atr <= 0:
        return (
            None,
            [
                "INVALID_ATR",
            ],
        )

    buffer = (
        atr
        * STOP_BUFFER_ATR
    )

    if (
        candidate.direction
        == "LONG"
    ):
        stop = (
            invalidation
            - buffer
        )

        if stop <= 0:
            return (
                None,
                [
                    "INVALID_LONG_STOP",
                ],
            )

        if stop >= entry:
            return (
                None,
                [
                    "INVALID_LONG_STOP_DIRECTION",
                ],
            )

    else:
        stop = (
            invalidation
            + buffer
        )

        if stop <= entry:
            return (
                None,
                [
                    "INVALID_SHORT_STOP_DIRECTION",
                ],
            )

    return (
        stop,
        reasons,
    )


def _stop_geometry_native_aware(
    candidate: SwingCandidate,
    *,
    entry: float,
    atr: float,
    feature_bundle: Mapping[str, Any],
    decision_time: str,
) -> tuple[Optional[float], list[str]]:
    """Never infer a native wick from a BODY invalidation level.

    Native mode is opt-in via setup_facts.native_1d_zone (the exact live zone
    event, including `algorithm`, `zone_id`, `confirmed_at`, `wick_low/high`).
    setup_facts.zone_id must independently identify the candidate's zone.
    Missing/inconsistent native facts FAIL CLOSED; other candidate types keep
    their preexisting stop construction unchanged.
    """
    facts = _setup_facts(candidate)
    native = facts.get("native_1d_zone")
    native_expected = (
        "native_1d_zone" in facts
        or bool(facts.get("native_1d_zone_required"))
        or str(facts.get("sr_algorithm") or "").upper() in {"PURE", "LOOKBACK"}
    )
    if not native_expected:
        return _stop_geometry(candidate, entry=entry, atr=atr)
    if not isinstance(native, Mapping) or not native:
        return None, ["MISSING_NATIVE_1D_ZONE"]
    daily = _mapping(feature_bundle.get("daily"))
    if not daily:
        daily = _mapping(feature_bundle.get("1d"))
    daily_atr = _positive(daily.get("atr"))
    explicit_buffer = _positive(facts.get("stop_buffer_price"))
    tick_size = _positive(facts.get("price_tick_size"))
    if "stop_buffer_price" in facts and explicit_buffer is None:
        return None, ["INVALID_NATIVE_BUFFER_PRICE"]
    if "price_tick_size" in facts and tick_size is None:
        return None, ["INVALID_NATIVE_TICK_SIZE"]
    try:
        result = stop_outside_native_wick(
            side=candidate.direction,
            entry=entry,
            zone=native,
            expected_zone_id=str(facts.get("zone_id") or ""),
            decision_time=decision_time,
            daily_atr=daily_atr,
            explicit_buffer_price=explicit_buffer,
            tick_size=tick_size,
            buffer_atr_multiple=STOP_BUFFER_ATR,
        )
    except NativeZoneStopError as exc:
        return None, [exc.code]
    return float(result.stop), []


# ---------------------------------------------------------------------------
# Target extraction
# ---------------------------------------------------------------------------


def _extract_price(
    value: Any,
) -> Optional[float]:
    if isinstance(
        value,
        Mapping,
    ):
        for key in (
            "price",
            "level",
            "value",
        ):
            if key in value:
                result = _positive(
                    value.get(
                        key
                    )
                )

                if result is not None:
                    return result

        return None

    return _positive(
        value
    )


def _liquidity_prices(
    timeframe: Mapping[
        str,
        Any,
    ],
    *,
    direction: str,
) -> list[float]:
    liquidity = (
        timeframe.get(
            "liquidity"
        )
    )

    if not isinstance(
        liquidity,
        Mapping,
    ):
        return []

    key = (
        "buy_side"
        if direction == "LONG"
        else "sell_side"
    )

    raw = (
        liquidity.get(
            key
        )
        or []
    )

    if not isinstance(
        raw,
        list,
    ):
        return []

    result: list[float] = []

    for item in raw:
        price = _extract_price(
            item
        )

        if price is not None:
            result.append(
                price
            )

    return result


def _structure_prices(
    timeframe: Mapping[
        str,
        Any,
    ],
    *,
    direction: str,
) -> list[float]:
    """读取 Feature Layer 已经确认的 swing levels。

    Planner 不重新计算 swing。
    """

    result: list[float] = []

    if direction == "LONG":
        scalar_keys = (
            "last_swing_high",
            "previous_swing_high",
            "bullish_bos_level",
        )

        collection_key = (
            "swing_highs"
        )

    else:
        scalar_keys = (
            "last_swing_low",
            "previous_swing_low",
            "bearish_bos_level",
        )

        collection_key = (
            "swing_lows"
        )

    for key in scalar_keys:
        price = _extract_price(
            timeframe.get(
                key
            )
        )

        if price is not None:
            result.append(
                price
            )

    collection = (
        timeframe.get(
            collection_key
        )
        or []
    )

    if isinstance(
        collection,
        list,
    ):
        # 只使用最近的已确认结构位。
        for item in (
            collection[-5:]
        ):
            price = (
                _extract_price(
                    item
                )
            )

            if (
                price is not None
            ):
                result.append(
                    price
                )

    return result


def _period_prices(
    feature_bundle: Mapping[
        str,
        Any,
    ],
    *,
    direction: str,
) -> list[float]:
    period_levels = (
        feature_bundle.get(
            "period_levels"
        )
    )

    if not isinstance(
        period_levels,
        Mapping,
    ):
        return []

    if direction == "LONG":
        keys = (
            "pdh",
            "pwh",
        )

    else:
        keys = (
            "pdl",
            "pwl",
        )

    result: list[float] = []

    for key in keys:
        price = _positive(
            period_levels.get(
                key
            )
        )

        if price is not None:
            result.append(
                price
            )

    return result


def _candidate_event_targets(
    candidate: SwingCandidate,
) -> list[float]:
    """读取事件中已经存在的 objective/target 事实字段。

    不生成目标。
    """

    result: list[float] = []

    for event in (
        candidate.events
    ):
        for key in (
            "objective",
            "target",
            "opposing_liquidity",
        ):
            price = _positive(
                event.details.get(
                    key
                )
            )

            if (
                price is not None
            ):
                result.append(
                    price
                )

    return result


def _swing_target_records(
    timeframe: Mapping[str, Any],
    *,
    direction: str,
    source: str,
    category: str,
    base_importance: float,
    limit: int,
) -> list[Dict[str, Any]]:
    """Return recent confirmed swing objectives with crypto-style freshness."""

    collection_key = "swing_highs" if direction == "LONG" else "swing_lows"
    raw = timeframe.get(collection_key) or []
    if not isinstance(raw, list):
        return []

    bars = int(_finite(timeframe.get("bars"), 0.0))
    result: list[Dict[str, Any]] = []
    for item in raw[-max(int(limit), 1):]:
        if not isinstance(item, Mapping):
            continue
        price = _extract_price(item)
        if price is None:
            continue
        atr_at_pivot = _positive(item.get("atr"))
        prominence = _positive(item.get("prominence"))
        prominence_atr = (
            prominence / atr_at_pivot
            if prominence is not None and atr_at_pivot is not None and atr_at_pivot > 0
            else 0.0
        )
        age_bars = None
        try:
            pivot_index = int(item.get("index"))
            if bars > 0:
                age_bars = max(bars - 1 - pivot_index, 0)
        except (TypeError, ValueError):
            pass

        importance = float(base_importance + min(max(prominence_atr, 0.0), 2.5) * 0.35)
        if age_bars is not None:
            if category == "H4_STRUCTURE":
                if age_bars > 120:
                    importance -= 0.85
                elif age_bars > 48:
                    importance -= 0.35
            elif category == "DAILY_STRUCTURE":
                if age_bars > 90:
                    importance -= 0.65
                elif age_bars > 35:
                    importance -= 0.25
            elif category == "WEEKLY_STRUCTURE":
                if age_bars > 32:
                    importance -= 0.50
                elif age_bars > 16:
                    importance -= 0.20

        result.append({
            "price": float(price),
            "source": source,
            "category": category,
            "timeframe": str(timeframe.get("timeframe") or source.split("_")[0]),
            "importance": float(max(importance, 0.0)),
            "prominence_atr": float(prominence_atr),
            "touches": 1,
            "age_bars": age_bars,
            "reaction_id": str(item.get("datetime") or item.get("known_at") or item.get("index") or price),
            "is_projection": False,
        })

    return result

def _liquidity_target_records(
    timeframe: Mapping[str, Any],
    *,
    direction: str,
    source: str,
    category: str,
    base_importance: float,
) -> list[Dict[str, Any]]:
    """Return structural-liquidity proxies without treating them as orderbook facts."""

    liquidity = timeframe.get("structural_liquidity_proxy")
    if not isinstance(liquidity, Mapping):
        liquidity = timeframe.get("liquidity")
    if not isinstance(liquidity, Mapping):
        return []

    key = "buy_side" if direction == "LONG" else "sell_side"
    raw = liquidity.get(key) or []
    if not isinstance(raw, list):
        return []

    result: list[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        price = _extract_price(item)
        if price is None:
            continue
        touches = max(int(_finite(item.get("touches"), 2.0)), 2)
        if touches <= 2:
            touch_bonus = 0.0
        elif touches == 3:
            touch_bonus = 0.25
        elif touches == 4:
            touch_bonus = 0.35
        else:
            touch_bonus = max(0.10, 0.35 - (touches - 4) * 0.10)
        result.append({
            "price": float(price),
            "source": source,
            "category": category,
            "timeframe": source.split("_")[0],
            "importance": float(base_importance + touch_bonus),
            "prominence_atr": 0.0,
            "touches": touches,
            "reaction_id": f"{source}:{item.get('first_index')}:{item.get('last_index')}:{price}",
            "is_projection": False,
        })
    return result

def _period_target_records(
    feature_bundle: Mapping[str, Any],
    *,
    direction: str,
) -> list[Dict[str, Any]]:
    """Crypto clock-based references: prior day/week/month and Monday range."""

    refs = _mapping(feature_bundle.get("crypto_reference_levels"))
    result: list[Dict[str, Any]] = []

    if direction == "LONG":
        fields = (
            ("previous_day_high", "PREVIOUS_DAY_HIGH", "PREVIOUS_DAY_LEVEL", 2.70),
            ("previous_week_high", "PREVIOUS_WEEK_HIGH", "PREVIOUS_WEEK_LEVEL", 4.05),
            ("previous_month_high", "PREVIOUS_MONTH_HIGH", "PREVIOUS_MONTH_LEVEL", 4.55),
            ("monday_high", "MONDAY_HIGH", "MONDAY_LEVEL", 3.05),
        )
    else:
        fields = (
            ("previous_day_low", "PREVIOUS_DAY_LOW", "PREVIOUS_DAY_LEVEL", 2.70),
            ("previous_week_low", "PREVIOUS_WEEK_LOW", "PREVIOUS_WEEK_LEVEL", 4.05),
            ("previous_month_low", "PREVIOUS_MONTH_LOW", "PREVIOUS_MONTH_LEVEL", 4.55),
            ("monday_low", "MONDAY_LOW", "MONDAY_LEVEL", 3.05),
        )

    for field, source, category, importance in fields:
        price = _positive(refs.get(field))
        if price is None:
            continue
        # An unfinished Monday range is informative intraday but is not yet a
        # stable weekly map level. Keep it as a weaker obstacle only.
        effective_importance = importance
        if category == "MONDAY_LEVEL" and not bool(refs.get("monday_complete")):
            effective_importance = 2.20
        result.append({
            "price": float(price),
            "source": source,
            "category": category,
            "timeframe": "CLOCK",
            "importance": float(effective_importance),
            "prominence_atr": 0.0,
            "touches": 1,
            "reaction_id": source,
            "is_projection": False,
            "monday_complete": bool(refs.get("monday_complete")),
        })

    # Backward-compatible fallback for snapshots made before v15 features.
    if not result:
        period_levels = _mapping(feature_bundle.get("period_levels"))
        if direction == "LONG":
            fallback = (("pdh", "PREVIOUS_DAY_HIGH", "PREVIOUS_DAY_LEVEL", 2.70), ("pwh", "PREVIOUS_WEEK_HIGH", "PREVIOUS_WEEK_LEVEL", 4.05))
        else:
            fallback = (("pdl", "PREVIOUS_DAY_LOW", "PREVIOUS_DAY_LEVEL", 2.70), ("pwl", "PREVIOUS_WEEK_LOW", "PREVIOUS_WEEK_LEVEL", 4.05))
        for field, source, category, importance in fallback:
            price = _positive(period_levels.get(field))
            if price is not None:
                result.append({
                    "price": float(price), "source": source, "category": category,
                    "timeframe": "CLOCK", "importance": float(importance),
                    "prominence_atr": 0.0, "touches": 1,
                    "reaction_id": source, "is_projection": False,
                })

    return result


def _candidate_event_target_records(candidate: SwingCandidate) -> list[Dict[str, Any]]:
    result: list[Dict[str, Any]] = []
    for event in candidate.events:
        for key in ("objective", "target", "opposing_liquidity"):
            price = _positive(_mapping(event.details).get(key))
            if price is None:
                continue
            result.append({
                "price": float(price),
                "source": "CANDIDATE_EVENT_OBJECTIVE",
                "category": "EVENT_OBJECTIVE",
                "timeframe": str(getattr(event, "timeframe", "4H") or "4H"),
                "importance": 4.10,
                "prominence_atr": 0.0,
                "touches": 1,
                "reaction_id": f"{getattr(event, 'event_id', '')}:{key}",
                "is_projection": False,
            })
    return result


def _fib_extension_target_records(
    feature_bundle: Mapping[str, Any],
    *,
    direction: str,
) -> list[Dict[str, Any]]:
    """Causal structure projections for crypto price-discovery regimes.

    These are not fixed-R targets. They are 1.272/1.618 extensions of already
    confirmed impulse legs, and therefore remain auditable market-structure
    projections when historical resistance/support is absent.
    """

    result: list[Dict[str, Any]] = []
    for tf_key, base_importance in (("h4", 3.10), ("daily", 3.55)):
        tf = _timeframe_features(feature_bundle, tf_key)
        fib = _mapping(tf.get("fibonacci"))
        if not bool(fib.get("valid")):
            continue
        if str(fib.get("direction") or "").upper() != direction:
            continue
        low = _extract_price(fib.get("anchor_low"))
        high = _extract_price(fib.get("anchor_high"))
        if low is None or high is None or high <= low:
            continue
        distance = high - low
        for ratio, bonus in ((1.272, 0.0), (1.618, 0.20)):
            price = low + distance * ratio if direction == "LONG" else high - distance * ratio
            if price <= 0:
                continue
            result.append({
                "price": float(price),
                "source": f"{tf_key.upper()}_FIB_EXTENSION_{ratio:.3f}",
                "category": "STRUCTURE_PROJECTION",
                "timeframe": tf_key.upper(),
                "importance": float(base_importance + bonus),
                "prominence_atr": 0.0,
                "touches": 1,
                "reaction_id": f"{tf_key}:fib:{ratio}:{low}:{high}",
                "is_projection": True,
                "projection_ratio": float(ratio),
                "projection_anchor_low": float(low),
                "projection_anchor_high": float(high),
            })
    return result


def _target_category_family(category: str) -> str:
    category = str(category or "").upper()
    if category in {"PREVIOUS_WEEK_LEVEL", "PREVIOUS_MONTH_LEVEL"}:
        return "HTF_CLOCK"
    if category in {"PREVIOUS_DAY_LEVEL", "MONDAY_LEVEL"}:
        return "CLOCK"
    if category in {"WEEKLY_STRUCTURE", "DAILY_STRUCTURE"}:
        return "HTF_STRUCTURE"
    if category == "H4_STRUCTURE":
        return "H4_STRUCTURE"
    if category in {"WEEKLY_LIQUIDITY", "DAILY_LIQUIDITY", "H4_LIQUIDITY"}:
        return "LIQUIDITY_PROXY"
    if category == "EVENT_OBJECTIVE":
        return "EVENT"
    if category == "STRUCTURE_PROJECTION":
        return "PROJECTION"
    return "OTHER"


def _classify_target_zone(zone: Dict[str, Any]) -> str:
    """Reserve TP status for HTF or genuinely confluent crypto objectives."""

    categories = set(zone.get("categories") or [])
    families = set(zone.get("families") or [])
    score = _finite(zone.get("score"), 0.0)
    max_prominence = _finite(zone.get("max_prominence_atr"), 0.0)
    max_touches = int(_finite(zone.get("max_touches"), 1.0))
    projection_only = bool(zone.get("projection_only"))
    records = list(zone.get("source_records") or [])

    if projection_only:
        return "PROJECTED_TARGET"

    def records_for(category: str) -> list[Mapping[str, Any]]:
        return [x for x in records if str(x.get("category") or "").upper() == category]

    def recent(category: str, max_age: int) -> bool:
        for item in records_for(category):
            age = item.get("age_bars")
            if age is None:
                continue
            try:
                if int(age) <= max_age:
                    return True
            except (TypeError, ValueError):
                continue
        return False

    def prominent(category: str, minimum: float) -> bool:
        return any(_finite(x.get("prominence_atr"), 0.0) >= minimum for x in records_for(category))

    # Prior week/month extremes are strong 24/7 crypto map references.
    if categories & {"PREVIOUS_MONTH_LEVEL", "PREVIOUS_WEEK_LEVEL"}:
        return "QUALIFIED_TARGET"

    if (
        "WEEKLY_STRUCTURE" in categories
        and (recent("WEEKLY_STRUCTURE", 24) or prominent("WEEKLY_STRUCTURE", 1.10))
        and score >= 4.45
    ):
        return "QUALIFIED_TARGET"

    if (
        "DAILY_STRUCTURE" in categories
        and recent("DAILY_STRUCTURE", 60)
        and prominent("DAILY_STRUCTURE", 0.90)
        and score >= 4.35
    ):
        return "QUALIFIED_TARGET"

    independent_families = families - {"PROJECTION", "OTHER"}
    has_anchor = bool(categories & {
        "WEEKLY_STRUCTURE", "DAILY_STRUCTURE", "H4_STRUCTURE",
        "PREVIOUS_WEEK_LEVEL", "PREVIOUS_MONTH_LEVEL",
    })

    # A local 4H pivot needs exceptional prominence and another independent
    # reason at the same zone. A single H4 swing is merely an obstacle.
    if (
        "H4_STRUCTURE" in categories
        and recent("H4_STRUCTURE", 72)
        and prominent("H4_STRUCTURE", 1.75)
        and len(independent_families) >= 2
        and score >= QUALIFIED_TARGET_SCORE
    ):
        return "QUALIFIED_TARGET"

    if (
        len(independent_families) >= 2
        and has_anchor
        and score >= QUALIFIED_TARGET_SCORE
    ):
        return "QUALIFIED_TARGET"

    # Liquidity proxy alone does not become a TP. Exception: an exceptionally
    # clear weekly pool with repeated confirmed touches.
    if (
        "WEEKLY_LIQUIDITY" in categories
        and max_touches >= 3
        and score >= 4.75
    ):
        return "QUALIFIED_TARGET"

    strong = bool(
        score >= STRONG_OBSTACLE_SCORE
        and (
            len(independent_families) >= 2
            or max_prominence >= 1.0
            or max_touches >= 3
            or bool(categories & {"PREVIOUS_DAY_LEVEL", "MONDAY_LEVEL", "DAILY_STRUCTURE"})
        )
    )
    if strong:
        return "STRONG_OBSTACLE"
    return "WEAK_OBSTACLE"


def _candidate_structure_zone_facts(candidate: SwingCandidate) -> Dict[str, Any]:
    """Read the single source-of-truth S/R packet attached at candidate birth."""
    for event in candidate.events:
        details = _mapping(getattr(event, "details", {}))
        facts = _mapping(details.get("structure_zone_facts"))
        if facts:
            return facts
    return {}


def _sr_engine_target_zones(
    candidate: SwingCandidate,
    *,
    entry: float,
    atr: float,
) -> list[Dict[str, Any]]:
    """Convert history-first S/R zones directly into planner target records.

    v23.9 removes the duplicate hand-weighted target universe whenever the
    market-structure engine has supplied target zones.  Historical S/R remains
    stronger than dynamic confluence; price-discovery projections remain a
    separate class and never become fake historical obstacles.
    """
    facts = _candidate_structure_zone_facts(candidate)
    raw = facts.get("sr_target_zones") or []
    if not isinstance(raw, list) or not raw:
        return []
    result: list[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        center = _positive(item.get("center"))
        zone_low = _positive(item.get("zone_low"))
        zone_high = _positive(item.get("zone_high"))
        if center is None or zone_low is None or zone_high is None or zone_low > zone_high:
            continue
        if candidate.direction == "LONG" and center <= entry:
            continue
        if candidate.direction == "SHORT" and center >= entry:
            continue
        front_run = max(atr, 0.0) * TARGET_FRONT_RUN_ATR
        target_price = (
            max(entry + 1e-12, zone_low - front_run)
            if candidate.direction == "LONG"
            else min(entry - 1e-12, zone_high + front_run)
        )
        grade = str(item.get("grade") or "WEAK").upper()
        kind = str(item.get("zone_kind") or "WEAK_REFERENCE").upper()
        historical = bool(item.get("historical_validated"))
        significance = str(item.get("structural_significance") or "").upper()
        target_tier = str(item.get("target_tier") or "").upper()
        if not target_tier:
            if kind == "PRICE_DISCOVERY_PROJECTION":
                target_tier = "PROJECTED"
            elif significance == "MAJOR":
                target_tier = "STRATEGIC"
            elif significance == "INTERMEDIATE":
                target_tier = "TACTICAL"
            else:
                target_tier = "REFERENCE"
        # v23.11: a zone is a hard obstacle only when the S/R engine explicitly
        # classifies it MAJOR.  Historical validation / STRONG grade alone is
        # not sufficient; otherwise ordinary reaction zones become false vetoes.
        if significance:
            hard_obstacle = significance == "MAJOR" and bool(item.get("hard_obstacle"))
        else:
            # Compatibility fallback for external/legacy S/R providers that do
            # not yet emit structural_significance.
            hard_obstacle = bool(item.get("hard_obstacle"))
        # Target eligibility and obstacle severity are intentionally separate.
        # A single EMA/Fib resistance may be a perfectly reasonable tactical
        # take-profit area, while only a historically validated strong zone is
        # allowed to hard-veto the path before 1R.
        if kind == "PRICE_DISCOVERY_PROJECTION":
            zone_class = "PROJECTED_TARGET"
        elif target_tier == "STRATEGIC":
            zone_class = "QUALIFIED_TARGET"
        else:
            zone_class = "TACTICAL_TARGET"
        sources = list(item.get("sources") or [])
        methods = list(item.get("methods") or [])
        timeframes = list(item.get("timeframes") or [])
        result.append({
            "price": float(target_price),
            "center": float(center),
            "zone_low": float(zone_low),
            "zone_high": float(zone_high),
            "sources": sources,
            "categories": [kind],
            "timeframes": timeframes,
            "families": methods,
            "score": _finite(item.get("priority_score"), 0.0),
            "max_importance": _finite(item.get("priority_score"), 0.0),
            "max_prominence_atr": _finite(item.get("median_reaction_atr"), 0.0),
            "max_touches": max(int(_finite(item.get("meaningful_reaction_count"), 0.0)), 1),
            "reaction_count": int(_finite(item.get("meaningful_reaction_count"), 0.0)),
            "reaction_rate": _finite(item.get("reaction_rate"), 0.0),
            "reaction_quality": str(item.get("reaction_quality") or "NONE"),
            "historical_validated": historical,
            "projection_only": kind == "PRICE_DISCOVERY_PROJECTION",
            "contains_projection": bool(item.get("contains_projection")) or kind == "PRICE_DISCOVERY_PROJECTION",
            "record_count": max(len(sources), 1),
            "distance": abs(float(target_price) - entry),
            "merge_tolerance": 0.0,
            "source_records": [],
            "zone_class": zone_class,
            "qualified_target": zone_class == "QUALIFIED_TARGET",
            "projected_target": zone_class == "PROJECTED_TARGET",
            "target_eligible": True,
            "target_tier": target_tier,
            "hard_obstacle": hard_obstacle,
            "sr_engine_source": True,
            "sr_zone_kind": kind,
            "sr_grade": grade,
            "structural_significance": significance or "LEGACY",
            "significance_evidence": list(item.get("significance_evidence") or []),
        })
    result.sort(key=lambda item: abs(float(item["price"]) - entry))
    qualified_rank = 0
    projection_rank = 0
    for rank, zone in enumerate(result, start=1):
        zone["rank"] = rank
        if zone["qualified_target"]:
            qualified_rank += 1
            zone["qualified_rank"] = qualified_rank
        else:
            zone["qualified_rank"] = None
        if zone["projected_target"]:
            projection_rank += 1
            zone["projection_rank"] = projection_rank
        else:
            zone["projection_rank"] = None
    return result


def _target_candidate_records(
    candidate: SwingCandidate,
    *,
    entry: float,
    feature_bundle: Mapping[str, Any],
) -> list[Dict[str, Any]]:
    """Build crypto target zones instead of ranking every raw level as TP.

    Market facts are first clustered using an H4-ATR tolerance. A single weak
    local swing/equal-high is an obstacle, not automatically a take-profit.
    Daily/weekly structure, repeated reactions and multi-source confluence can
    promote a zone to a qualified target. Causal Fib extensions provide a
    separate projected-target class for price discovery.
    """

    h4 = _timeframe_features(feature_bundle, "h4")
    daily = _timeframe_features(feature_bundle, "daily")
    weekly = _timeframe_features(feature_bundle, "weekly")
    atr = max(_atr_from_features(feature_bundle), 0.0)

    sr_zones = _sr_engine_target_zones(candidate, entry=entry, atr=atr)
    # Native 1D zone candidates must use only native Pure/Lookback S/R as
    # target provenance. In a one-sided market, an empty opposing native zone
    # list is a genuine missing target, not permission to use old 4H pivots,
    # generic liquidity, Fibonacci or projected price levels instead.
    native_packet = _mapping(_setup_facts(candidate).get("native_1d_zone"))
    if native_packet:
        return sr_zones
    if sr_zones:
        return sr_zones

    # Backward-compatible fallback for old candidates that do not yet carry the
    # v23.9 S/R packet. New candidates should never need this duplicate path.
    raw_records: list[Dict[str, Any]] = []
    raw_records.extend(_swing_target_records(
        h4, direction=candidate.direction, source="H4_CONFIRMED_SWING",
        category="H4_STRUCTURE", base_importance=2.15, limit=H4_TARGET_SWING_LIMIT,
    ))
    raw_records.extend(_swing_target_records(
        daily, direction=candidate.direction, source="DAILY_CONFIRMED_SWING",
        category="DAILY_STRUCTURE", base_importance=3.85, limit=DAILY_TARGET_SWING_LIMIT,
    ))
    raw_records.extend(_swing_target_records(
        weekly, direction=candidate.direction, source="WEEKLY_CONFIRMED_SWING",
        category="WEEKLY_STRUCTURE", base_importance=4.35, limit=WEEKLY_TARGET_SWING_LIMIT,
    ))
    raw_records.extend(_liquidity_target_records(
        h4, direction=candidate.direction, source="H4_STRUCTURAL_LIQUIDITY_PROXY",
        category="H4_LIQUIDITY", base_importance=1.80,
    ))
    raw_records.extend(_liquidity_target_records(
        daily, direction=candidate.direction, source="DAILY_STRUCTURAL_LIQUIDITY_PROXY",
        category="DAILY_LIQUIDITY", base_importance=3.10,
    ))
    raw_records.extend(_liquidity_target_records(
        weekly, direction=candidate.direction, source="WEEKLY_STRUCTURAL_LIQUIDITY_PROXY",
        category="WEEKLY_LIQUIDITY", base_importance=3.85,
    ))
    raw_records.extend(_period_target_records(feature_bundle, direction=candidate.direction))
    raw_records.extend(_candidate_event_target_records(candidate))
    raw_records.extend(_fib_extension_target_records(feature_bundle, direction=candidate.direction))

    directional: list[Dict[str, Any]] = []
    for record in raw_records:
        price = _positive(record.get("price"))
        if price is None:
            continue
        if candidate.direction == "LONG" and price <= entry:
            continue
        if candidate.direction == "SHORT" and price >= entry:
            continue
        directional.append({**record, "price": float(price)})

    if not directional:
        return []

    merge_tolerance = max(
        atr * TARGET_ZONE_MERGE_ATR,
        abs(entry) * TARGET_ZONE_MIN_RELATIVE,
        1e-12,
    )

    directional.sort(key=lambda item: float(item["price"]))
    clusters: list[Dict[str, Any]] = []
    for record in directional:
        price = float(record["price"])
        matched: Optional[Dict[str, Any]] = None
        for cluster in clusters:
            if abs(price - float(cluster["center"])) <= merge_tolerance:
                matched = cluster
                break
        if matched is None:
            clusters.append({
                "records": [dict(record)],
                "center": price,
            })
        else:
            matched["records"].append(dict(record))
            weights = [max(_finite(x.get("importance"), 0.1), 0.1) for x in matched["records"]]
            matched["center"] = sum(float(x["price"]) * w for x, w in zip(matched["records"], weights)) / sum(weights)

    zones: list[Dict[str, Any]] = []
    for cluster in clusters:
        records = list(cluster["records"])
        prices = [float(item["price"]) for item in records]
        categories = sorted({str(item.get("category") or "UNKNOWN") for item in records})
        sources = sorted({str(item.get("source") or "UNKNOWN") for item in records})
        timeframes = sorted({str(item.get("timeframe") or "UNKNOWN") for item in records})
        reaction_ids = {str(item.get("reaction_id") or item.get("source") or item.get("price")) for item in records if not bool(item.get("is_projection"))}
        max_importance = max((_finite(item.get("importance"), 0.0) for item in records), default=0.0)
        max_prominence = max((_finite(item.get("prominence_atr"), 0.0) for item in records), default=0.0)
        max_touches = max((int(_finite(item.get("touches"), 1.0)) for item in records), default=1)
        non_projection = [item for item in records if not bool(item.get("is_projection"))]
        projection_only = bool(records and not non_projection)

        families = sorted({_target_category_family(category) for category in categories})
        independent_family_count = len({x for x in families if x not in {"PROJECTION", "OTHER"}})
        family_bonus = min(max(independent_family_count - 1, 0) * 0.65, 1.30)
        timeframe_bonus = min(max(len(timeframes) - 1, 0) * 0.30, 0.60)
        reaction_count = len(reaction_ids)
        if reaction_count <= 1:
            reaction_bonus = 0.0
        elif reaction_count == 2:
            reaction_bonus = 0.25
        elif reaction_count == 3:
            reaction_bonus = 0.45
        else:
            reaction_bonus = max(0.10, 0.45 - (reaction_count - 3) * 0.10)
        score = float(max_importance + family_bonus + timeframe_bonus + reaction_bonus)

        zone_low = min(prices)
        zone_high = max(prices)
        # Crypto often front-runs obvious HTF levels and wicks through exact
        # prices. Take profit at the near edge with a small ATR front-run buffer.
        front_run = atr * TARGET_FRONT_RUN_ATR
        if candidate.direction == "LONG":
            target_price = max(entry + 1e-12, zone_low - front_run)
        else:
            target_price = min(entry - 1e-12, zone_high + front_run)

        zone = {
            "price": float(target_price),
            "center": float(cluster["center"]),
            "zone_low": float(zone_low),
            "zone_high": float(zone_high),
            "sources": sources,
            "categories": categories,
            "timeframes": timeframes,
            "families": families,
            "score": score,
            "max_importance": float(max_importance),
            "max_prominence_atr": float(max_prominence),
            "max_touches": int(max_touches),
            "reaction_count": int(len(reaction_ids)),
            "projection_only": projection_only,
            "contains_projection": any(bool(item.get("is_projection")) for item in records),
            "record_count": len(records),
            "distance": abs(float(target_price) - entry),
            "merge_tolerance": float(merge_tolerance),
            "source_records": records,
        }
        zone["zone_class"] = _classify_target_zone(zone)
        zone["qualified_target"] = zone["zone_class"] == "QUALIFIED_TARGET"
        zone["projected_target"] = zone["zone_class"] == "PROJECTED_TARGET"
        zones.append(zone)

    zones.sort(key=lambda item: abs(float(item["price"]) - entry))
    qualified_rank = 0
    projection_rank = 0
    for index, zone in enumerate(zones, start=1):
        zone["rank"] = index
        if bool(zone.get("qualified_target")):
            qualified_rank += 1
            zone["qualified_rank"] = qualified_rank
        else:
            zone["qualified_rank"] = None
        if bool(zone.get("projected_target")):
            projection_rank += 1
            zone["projection_rank"] = projection_rank
        else:
            zone["projection_rank"] = None

    return zones


def _target_candidates(
    candidate: SwingCandidate,
    *,
    entry: float,
    feature_bundle: Mapping[
        str,
        Any,
    ],
) -> list[float]:
    """Backward-compatible price-only view of auditable target records."""

    return [
        float(
            record[
                "price"
            ]
        )
        for record in (
            _target_candidate_records(
                candidate,
                entry=entry,
                feature_bundle=(
                    feature_bundle
                ),
            )
        )
    ]


# ---------------------------------------------------------------------------
# Risk model adapter
# ---------------------------------------------------------------------------


RISK_METRIC_FIELDS = {
    "risk_budget_usd",
    "risk_pct",
    "risk_pct_display",
    "position_quantity",
    "notional_usd",
    "required_margin_usd",
    "selected_leverage",
    "max_safe_leverage",
    "initial_stop_distance",
    "actual_stop_risk_usd",
    "estimated_cost_usd",
    "estimated_liquidation_price",
    "is_liquidation_safe",
    "margin_mode",
    "market_type",
    "note",
    "rejection_reason",
}


def _risk_metrics(
    raw: Mapping[
        str,
        Any,
    ],
    *,
    market_type: str,
) -> RiskMetrics:
    """过滤 RiskManager 的 legacy compatibility fields。

    新 Schema 使用 extra="forbid"，
    因此 Planner 显式声明允许进入 Recommendation Contract 的字段。
    """

    cleaned = {
        key: value
        for (
            key,
            value,
        ) in raw.items()
        if key
        in RISK_METRIC_FIELDS
    }

    cleaned.setdefault(
        "market_type",
        market_type,
    )

    return RiskMetrics(
        **cleaned
    )


# ---------------------------------------------------------------------------
# RR / cost calculations
# ---------------------------------------------------------------------------


def _gross_rr(
    *,
    direction: str,
    entry: float,
    stop: float,
    target: float,
) -> float:
    risk = abs(
        entry
        - stop
    )

    if risk <= 0:
        return 0.0

    if direction == "LONG":
        reward = (
            target
            - entry
        )

    else:
        reward = (
            entry
            - target
        )

    if reward <= 0:
        return 0.0

    return (
        reward
        / risk
    )


def _net_rr(
    gross_rr: float,
    risk_metrics: RiskMetrics,
) -> float:
    """将交易成本换算为净 R。

    RiskManager 提供的是 position-level estimated_cost_usd。
    """

    risk_usd = max(
        _finite(
            risk_metrics
            .actual_stop_risk_usd
        ),
        _finite(
            risk_metrics
            .risk_budget_usd
        ),
        0.0,
    )

    cost = max(
        _finite(
            risk_metrics
            .estimated_cost_usd
        ),
        0.0,
    )

    if risk_usd <= 0:
        # 没有可用 position-level risk 时，
        # 无法精确换算 cost/R，因此保留 gross RR。
        return max(
            gross_rr,
            0.0,
        )

    cost_r = (
        cost
        / risk_usd
    )

    return max(
        gross_rr
        - cost_r,
        0.0,
    )


# ---------------------------------------------------------------------------
# Candidate readiness
# ---------------------------------------------------------------------------


def _candidate_readiness_reasons(candidate: SwingCandidate) -> list[str]:
    """Lifecycle boundary for the unified S/R-interaction candidate."""
    if candidate.stage == "INVALIDATED":
        return ["STRUCTURE_INVALIDATED"]
    if candidate.stage == "EXPIRED":
        return ["EXPIRED"]
    reasons = {str(x).upper() for x in (candidate.reason_codes or [])}
    if candidate.stage == "CONFIRMED" or "SETUP_READY" in reasons:
        return []
    if candidate.stage == "DEVELOPING":
        return ["WAITING_SR_CONFIRMATION"]
    return ["WAITING_SR_TOUCH_OR_PASSIVE_LOCATION"]


# ---------------------------------------------------------------------------
# Public Planner
# ---------------------------------------------------------------------------


class SwingTradePlanner:
    """唯一 Swing Trade Geometry Planner."""

    def __init__(
        self,
        *,
        minimum_net_rr: Optional[
            float
        ] = None,
    ) -> None:
        configured = (
            DEFAULT_MIN_NET_RR
            if minimum_net_rr
            is None
            else _finite(
                minimum_net_rr,
                DEFAULT_MIN_NET_RR,
            )
        )

        self.minimum_net_rr = max(
            configured,
            0.0,
        )

    def build(
        self,
        candidate: SwingCandidate,
        *,
        feature_bundle: Mapping[
            str,
            Any,
        ],
        timestamp_str: str,
        account_equity: float = (
            10000.0
        ),
        risk_manager: Optional[
            RiskManager
        ] = None,
        margin_mode: Optional[
            str
        ] = None,
    ) -> TradePlanBuildResult:
        """构造 Swing TradePlan。

        返回：
            TradePlanBuildResult

        重要：

        plan != None
            只代表完整 Trade Geometry 已经可以被描述。

        plan != None
        并不代表：
            ACTIONABLE

        reason_codes != []
            表示存在 execution feasibility 问题，
            最终如何映射到 WATCH/NO_TRADE
            必须由 RecommendationEngine 处理。
        """

        # --------------------------------------------------------------
        # 1. Candidate lifecycle boundary
        # --------------------------------------------------------------

        readiness_reasons = (
            _candidate_readiness_reasons(
                candidate
            )
        )

        if readiness_reasons:
            return TradePlanBuildResult(
                candidate_id=(
                    candidate
                    .candidate_id
                ),
                plan=None,
                reason_codes=(
                    readiness_reasons
                ),
                diagnostics={
                    "candidate_stage": (
                        candidate.stage
                    ),
                    "playbook": (
                        candidate.playbook
                    ),
                    "planner_version": (
                        SWING_PLAN_VERSION
                    ),
                },
            )

        # --------------------------------------------------------------
        # 2. Candidate structural integrity
        # --------------------------------------------------------------

        base_event = (
            _base_event(
                candidate
            )
        )

        if base_event is None:
            return TradePlanBuildResult(
                candidate_id=(
                    candidate
                    .candidate_id
                ),
                plan=None,
                reason_codes=[
                    "MISSING_BASE_STRUCTURE_EVENT",
                ],
                diagnostics={
                    "playbook": (
                        candidate.playbook
                    ),
                    "planner_version": (
                        SWING_PLAN_VERSION
                    ),
                },
            )

        if (
            base_event.direction
            != candidate.direction
        ):
            return TradePlanBuildResult(
                candidate_id=(
                    candidate
                    .candidate_id
                ),
                plan=None,
                reason_codes=[
                    "CANDIDATE_EVENT_DIRECTION_MISMATCH",
                ],
                diagnostics={
                    "candidate_direction": (
                        candidate.direction
                    ),
                    "event_direction": (
                        base_event.direction
                    ),
                    "planner_version": (
                        SWING_PLAN_VERSION
                    ),
                },
            )

        entry_policy = _entry_policy(candidate)

        # No retrospective 4H confirmation entry.  Qualified S/R locations
        # issue resting passive orders BEFORE any touch.  The evaluator fills
        # on the first subsequent touch, subject to ordinary risk limits.
        if entry_policy == "CONFIRMATION":
            confirmation = _latest_event(candidate, "SR_CONFIRMATION")
            if confirmation is None:
                return TradePlanBuildResult(
                    candidate_id=candidate.candidate_id, plan=None,
                    reason_codes=["WAITING_SR_CONFIRMATION"],
                    diagnostics={
                        "candidate_stage": candidate.stage,
                        "entry_policy": entry_policy,
                        "planner_version": SWING_PLAN_VERSION,
                    },
                )

        elif entry_policy in {"PASSIVE_LIMIT", "CONFIRMED_RETEST_LIMIT"}:
            setup = _setup_facts(candidate)
            if not bool(setup.get("created_from_closed_bars")):
                return TradePlanBuildResult(
                    candidate_id=candidate.candidate_id,
                    plan=None,
                    reason_codes=["ENTRY_SETUP_NOT_CLOSED_BAR_CAUSAL"],
                    diagnostics={"planner_version": SWING_PLAN_VERSION},
                )

        else:
            return TradePlanBuildResult(
                candidate_id=candidate.candidate_id,
                plan=None,
                reason_codes=["UNSUPPORTED_ENTRY_POLICY"],
                diagnostics={
                    "entry_policy": entry_policy,
                    "planner_version": SWING_PLAN_VERSION,
                },
            )

        # --------------------------------------------------------------
        # 3. Objective volatility / market facts
        # --------------------------------------------------------------

        atr = (
            _atr_from_features(
                feature_bundle
            )
        )

        if atr <= 0:
            # Event 自己记录的 ATR 可以作为同一决策时刻的事实备援。
            atr = _finite(
                base_event
                .metrics
                .get(
                    "atr"
                ),
                0.0,
            )

        if atr <= 0:
            return TradePlanBuildResult(
                candidate_id=(
                    candidate
                    .candidate_id
                ),
                plan=None,
                reason_codes=[
                    "INVALID_ATR",
                ],
                diagnostics={
                    "planner_version": (
                        SWING_PLAN_VERSION
                    ),
                },
            )

        current_price = (
            _current_price_from_features(
                feature_bundle
            )
        )

        # --------------------------------------------------------------
        # 4. Entry
        # --------------------------------------------------------------

        (
            entry_zone,
            entry,
            entry_reasons,
            entry_diagnostics,
        ) = _entry_geometry(
            candidate,
            atr=atr,
            current_price=(
                current_price
            ),
        )

        if (
            entry_zone is None
            or entry is None
        ):
            return TradePlanBuildResult(
                candidate_id=(
                    candidate
                    .candidate_id
                ),
                plan=None,
                reason_codes=(
                    entry_reasons
                    or [
                        "INVALID_ENTRY_GEOMETRY",
                    ]
                ),
                diagnostics={
                    "atr_4h": (
                        atr
                    ),
                    "current_price": (
                        current_price
                    ),
                    "planner_version": (
                        SWING_PLAN_VERSION
                    ),
                    **entry_diagnostics,
                },
            )

        # --------------------------------------------------------------
        # 5. Structural Stop
        # --------------------------------------------------------------

        (
            stop,
            stop_reasons,
        ) = _stop_geometry_native_aware(
            candidate,
            entry=entry,
            atr=atr,
            feature_bundle=feature_bundle,
            decision_time=timestamp_str,
        )

        if stop is None:
            return TradePlanBuildResult(
                candidate_id=(
                    candidate
                    .candidate_id
                ),
                plan=None,
                reason_codes=(
                    stop_reasons
                    or [
                        "INVALID_STOP_GEOMETRY",
                    ]
                ),
                diagnostics={
                    "entry": (
                        entry
                    ),
                    "atr_4h": (
                        atr
                    ),
                    "structural_invalidation": (
                        candidate
                        .invalidation_level
                    ),
                    "planner_version": (
                        SWING_PLAN_VERSION
                    ),
                    **entry_diagnostics,
                },
            )

        initial_risk_distance = (
            abs(
                entry
                - stop
            )
        )

        if (
            initial_risk_distance
            <= 0
        ):
            return TradePlanBuildResult(
                candidate_id=(
                    candidate
                    .candidate_id
                ),
                plan=None,
                reason_codes=[
                    "ZERO_STOP_DISTANCE",
                ],
                diagnostics={
                    "entry": entry,
                    "stop": stop,
                    "planner_version": (
                        SWING_PLAN_VERSION
                    ),
                },
            )

        # --------------------------------------------------------------
        # 6. Crypto target zones
        # --------------------------------------------------------------

        target_records = _target_candidate_records(
            candidate,
            entry=entry,
            feature_bundle=feature_bundle,
        )

        if not target_records:
            native_1d = bool(_mapping(_setup_facts(candidate).get("native_1d_zone")))
            reasons = ["NO_VALID_TARGET", "INSUFFICIENT_TARGET_SPACE"]
            if native_1d:
                reasons.insert(0, "NATIVE_1D_NO_OPPOSING_TARGET_ZONE")
            return TradePlanBuildResult(
                candidate_id=candidate.candidate_id,
                plan=None,
                reason_codes=reasons,
                diagnostics={
                    "entry": entry,
                    "stop": stop,
                    "direction": candidate.direction,
                    "planner_version": SWING_PLAN_VERSION,
                    "target_policy": (
                        "NATIVE_1D_OPPOSING_ZONE_ONLY"
                        if native_1d else "SR_MAJOR_MINOR_TARGETING_V18"
                    ),
                },
            )

        target_candidate_count = len(target_records)

        def target_tier(item: Mapping[str, Any]) -> str:
            tier = str(item.get("target_tier") or "").upper()
            if tier:
                return tier
            zone_class = str(item.get("zone_class") or "").upper()
            if zone_class == "QUALIFIED_TARGET":
                return "STRATEGIC"
            if zone_class == "PROJECTED_TARGET":
                return "PROJECTED"
            return "REFERENCE"

        def is_hard_obstacle(item: Mapping[str, Any]) -> bool:
            return bool(item.get("hard_obstacle")) or str(item.get("zone_class") or "").upper() == "STRONG_OBSTACLE"

        strategic_target_records = [
            item for item in target_records
            if target_tier(item) == "STRATEGIC"
        ]
        tactical_target_records = [
            item for item in target_records
            if target_tier(item) in {"TACTICAL", "REFERENCE"}
        ]
        projection_target_records = [
            item for item in target_records
            if target_tier(item) == "PROJECTED"
        ]
        strong_obstacle_records = [
            item for item in target_records
            if is_hard_obstacle(item)
        ]
        weak_obstacle_records = [
            item for item in target_records
            if not is_hard_obstacle(item)
            and target_tier(item) != "PROJECTED"
        ]
        # Compatibility alias used by observability output.  In v23.10 this is
        # specifically the STRATEGIC target subset, not every targetable zone.
        real_qualified_target_records = strategic_target_records

        sr_facts = _candidate_structure_zone_facts(candidate)
        structure_vacuum_ahead = bool(sr_facts.get("structure_vacuum_ahead"))
        explicit_price_discovery = bool(sr_facts.get("price_discovery_mode"))

        first_projection_distance = (
            min(abs(float(item["price"]) - entry) for item in projection_target_records)
            if projection_target_records
            else None
        )
        strong_obstacle_before_first_projection = bool(
            first_projection_distance is not None
            and any(
                abs(float(item["price"]) - entry) < first_projection_distance
                for item in strong_obstacle_records
            )
        )
        # Projections are legitimate objectives only in an actual structure
        # vacuum / price-discovery state.  Weak EMA/Fib references do not cancel
        # the vacuum by themselves.
        price_discovery_eligible = bool(
            projection_target_records
            and (structure_vacuum_ahead or explicit_price_discovery)
        )

        non_projection_objectives = sorted(
            [*strategic_target_records, *tactical_target_records],
            key=lambda item: abs(float(item["price"]) - entry),
        )
        objective_target_records: list[Dict[str, Any]] = list(non_projection_objectives)
        if price_discovery_eligible:
            objective_target_records.extend(
                item for item in projection_target_records
                if all(
                    abs(float(item["price"]) - entry)
                    != abs(float(existing["price"]) - entry)
                    for existing in objective_target_records
                )
            )
        objective_target_records.sort(key=lambda item: abs(float(item["price"]) - entry))

        if not objective_target_records:
            reasons = ["NO_QUALIFIED_TARGET", "INSUFFICIENT_TARGET_SPACE"]
            if projection_target_records and not price_discovery_eligible:
                reasons.insert(0, "PROJECTION_NOT_ALLOWED_WITH_KNOWN_STRUCTURE")
            return TradePlanBuildResult(
                candidate_id=candidate.candidate_id,
                plan=None,
                reason_codes=reasons,
                diagnostics={
                    "entry": entry,
                    "stop": stop,
                    "direction": candidate.direction,
                    "planner_version": SWING_PLAN_VERSION,
                    "target_policy": "SR_MAJOR_MINOR_TARGETING_V18",
                    "target_candidate_count": target_candidate_count,
                    "qualified_target_count": len(strategic_target_records),
                    "tactical_target_count": len(tactical_target_records),
                    "strong_obstacle_count": len(strong_obstacle_records),
                    "weak_obstacle_count": len(weak_obstacle_records),
                    "projection_target_count": len(projection_target_records),
                    "price_discovery_eligible": price_discovery_eligible,
                    "strong_obstacle_before_first_projection": strong_obstacle_before_first_projection,
                    "target_candidates": target_records[:12],
                },
            )

        # --------------------------------------------------------------
        # 7. Risk sizing / cost model
        # --------------------------------------------------------------

        equity = _finite(account_equity, 0.0)
        if equity <= 0:
            return TradePlanBuildResult(
                candidate_id=candidate.candidate_id,
                plan=None,
                reason_codes=["INVALID_ACCOUNT_EQUITY"],
                diagnostics={
                    "account_equity": account_equity,
                    "planner_version": SWING_PLAN_VERSION,
                },
            )

        manager = risk_manager or RiskManager(account_equity=equity)
        # Risk is defined AFTER the structural wick stop. Apply the user's
        # 3% equity-loss budget ONLY to causal native 1D zone candidates.
        # All non-native candidates and other trading modes retain their
        # existing risk policy and confidence behavior.
        native_risk_mode = bool(_mapping(_setup_facts(candidate).get("native_1d_zone")))
        raw_risk = manager.calculate_position(
            entry_price=entry,
            stop_loss=stop,
            action=candidate.direction,
            style="SWING",
            confidence_score=None,
            risk_pct=0.03 if native_risk_mode else None,
            require_full_risk_budget=native_risk_mode,
            market_type=candidate.market_type,
            margin_mode=margin_mode,
        )
        if not isinstance(raw_risk, Mapping):
            raw_risk = {}
        risk_metrics = _risk_metrics(raw_risk, market_type=candidate.market_type)

        # Native 1D plans must not accidentally inherit a legacy risk setting.
        # RiskManager is the sizing and liquidation-safety authority, with an
        # explicit fixed-equity risk override for provenance-linked zones.
        if native_risk_mode:
            expected_risk_budget = manager.account_state.equity * 0.03
            returned_risk_budget = _finite(risk_metrics.risk_budget_usd, 0.0)
            if not math.isclose(
                expected_risk_budget, returned_risk_budget,
                rel_tol=1e-6, abs_tol=0.01,
            ):
                return TradePlanBuildResult(
                    candidate_id=candidate.candidate_id,
                    plan=None,
                    reason_codes=["NATIVE_1D_RISK_BUDGET_NOT_3_PERCENT"],
                    diagnostics={
                        "planner_version": SWING_PLAN_VERSION,
                        "expected_risk_budget_usd": expected_risk_budget,
                        "actual_risk_budget_usd": returned_risk_budget,
                        "native_1d_zone_id": _setup_facts(candidate)["native_1d_zone"].get("zone_id"),
                    },
                )
            estimated_stop_risk = _finite(risk_metrics.actual_stop_risk_usd, 0.0)
            estimated_cost = max(_finite(risk_metrics.estimated_cost_usd, 0.0), 0.0)
            # RiskManager.actual_stop_risk_usd ALREADY INCLUDES estimated costs.
            # Previously adding estimated_cost_usd again double-counted costs.
            if estimated_stop_risk > expected_risk_budget + 0.01:
                return TradePlanBuildResult(
                    candidate_id=candidate.candidate_id,
                    plan=None,
                    reason_codes=["NATIVE_1D_ESTIMATED_LOSS_EXCEEDS_3_PERCENT"],
                    diagnostics={
                        "planner_version": SWING_PLAN_VERSION,
                        "expected_risk_budget_usd": expected_risk_budget,
                        "estimated_initial_stop_risk_usd": estimated_stop_risk,
                        "estimated_cost_usd": estimated_cost,
                    },
                )

        # --------------------------------------------------------------
        # 8. Role-aware target ladder + hard-obstacle veto
        # --------------------------------------------------------------

        target_rr_records: list[Dict[str, Any]] = []
        for record in target_records:
            price = _positive(record.get("price"))
            if price is None:
                continue
            record_gross_rr = _gross_rr(
                direction=candidate.direction, entry=entry, stop=stop, target=price
            )
            record_net_rr = _net_rr(record_gross_rr, risk_metrics)
            target_rr_records.append({
                **record,
                "price": float(price),
                "gross_rr": float(record_gross_rr),
                "net_rr": float(record_net_rr),
                "meets_minimum_net_rr": bool(record_net_rr >= self.minimum_net_rr),
            })
        target_rr_records.sort(key=lambda item: abs(float(item["price"]) - entry))

        strategic_rr_records = [
            item for item in target_rr_records
            if target_tier(item) == "STRATEGIC"
        ]
        tactical_rr_records = [
            item for item in target_rr_records
            if target_tier(item) in {"TACTICAL", "REFERENCE"}
        ]
        projection_rr_records = [
            item for item in target_rr_records
            if target_tier(item) == "PROJECTED"
        ]
        strong_obstacle_rr_records = [
            item for item in target_rr_records
            if is_hard_obstacle(item)
        ]
        real_qualified_rr_records = strategic_rr_records

        # A nearby weak EMA/Fib/reference is a checkpoint, not an automatic
        # veto.  It may become TP1 when it offers >=1R; when it is inside 1R we
        # simply look to the next targetable resistance/support.
        objective_rr_records = [
            item for item in target_rr_records
            if target_tier(item) != "PROJECTED"
            or price_discovery_eligible
        ]
        objective_rr_records.sort(key=lambda item: abs(float(item["price"]) - entry))
        checkpoint_rr_records = [
            item for item in objective_rr_records
            if _finite(item.get("net_rr"), 0.0) < MIN_TP1_NET_RR
            and not is_hard_obstacle(item)
        ]
        tp_eligible_rr_records = [
            item for item in objective_rr_records
            if _finite(item.get("net_rr"), 0.0) >= MIN_TP1_NET_RR
        ]

        blocking_obstacle_rr_record = next(
            (
                item for item in strong_obstacle_rr_records
                if _finite(item.get("net_rr"), 0.0) < MIN_TP1_NET_RR
            ),
            None,
        )

        ladder_rr_records: list[Dict[str, Any]] = list(tp_eligible_rr_records[:MAX_TARGETS])
        if not ladder_rr_records:
            return TradePlanBuildResult(
                candidate_id=candidate.candidate_id,
                plan=None,
                reason_codes=["INSUFFICIENT_TP1_SPACE", "INSUFFICIENT_TARGET_SPACE"],
                diagnostics={
                    "entry": entry,
                    "stop": stop,
                    "planner_version": SWING_PLAN_VERSION,
                    "target_policy": "SR_MAJOR_MINOR_TARGETING_V18",
                    "target_rr_records": target_rr_records[:12],
                    "checkpoint_count": len(checkpoint_rr_records),
                    "price_discovery_eligible": price_discovery_eligible,
                    "blocking_obstacle": blocking_obstacle_rr_record,
                },
            )

        tp1_rr_record = ladder_rr_records[0]
        tp2_rr_record = ladder_rr_records[1] if len(ladder_rr_records) > 1 else None
        tp1_net_rr = _finite(tp1_rr_record.get("net_rr"), 0.0)
        tp1_gross_rr = _finite(tp1_rr_record.get("gross_rr"), 0.0)
        tp2_net_rr = _finite(tp2_rr_record.get("net_rr"), 0.0) if tp2_rr_record is not None else None
        tp2_gross_rr = _finite(tp2_rr_record.get("gross_rr"), 0.0) if tp2_rr_record is not None else None

        # Only a historically validated STRONG/PRIMARY S/R inside 1R can hard
        # block the setup.  Weak/normal references remain management context.
        tp1_space_pass = bool(
            tp1_net_rr >= MIN_TP1_NET_RR
            and blocking_obstacle_rr_record is None
        )

        # 2R must be reachable by one of the first two targetable zones.  Target
        # strength does not need to match the stop-side support strength: a
        # weaker resistance can legitimately be a take-profit objective.
        if tp1_net_rr >= self.minimum_net_rr:
            strategic_target_rr_record = tp1_rr_record
        elif tp2_rr_record is not None and tp2_net_rr is not None and tp2_net_rr >= self.minimum_net_rr:
            strategic_target_rr_record = tp2_rr_record
        else:
            strategic_target_rr_record = None

        strategic_target_available = bool(strategic_target_rr_record is not None)
        later_objectives = list(tp_eligible_rr_records[MAX_TARGETS:])
        farther_target_meets_minimum = any(
            _finite(item.get("net_rr"), 0.0) >= self.minimum_net_rr
            for item in later_objectives
        )
        target_ladder_pass = bool(tp1_space_pass and strategic_target_available)

        nearest_target_net_rr = (
            _finite(target_rr_records[0].get("net_rr"), 0.0)
            if target_rr_records else 0.0
        )
        best_target_rr_record = max(
            objective_rr_records,
            key=lambda item: _finite(item.get("net_rr"), 0.0),
        ) if objective_rr_records else None
        best_market_target_net_rr = _finite(best_target_rr_record.get("net_rr"), 0.0) if best_target_rr_record else 0.0
        best_market_target_gross_rr = _finite(best_target_rr_record.get("gross_rr"), 0.0) if best_target_rr_record else 0.0
        best_market_target_rank = (
            objective_rr_records.index(best_target_rr_record) + 1
            if best_target_rr_record in objective_rr_records
            else None
        )
        first_target_meeting_minimum = next(
            (item for item in objective_rr_records if _finite(item.get("net_rr"), 0.0) >= self.minimum_net_rr),
            None,
        )
        first_target_rank_meeting_minimum = (
            objective_rr_records.index(first_target_meeting_minimum) + 1
            if first_target_meeting_minimum in objective_rr_records
            else None
        )
        later_target_can_meet_minimum = bool(
            tp1_net_rr < self.minimum_net_rr
            and first_target_rank_meeting_minimum is not None
            and first_target_rank_meeting_minimum > 1
        )

        feasibility_target_rr_record = (
            strategic_target_rr_record
            if strategic_target_rr_record is not None
            else (tp2_rr_record if tp2_rr_record is not None else tp1_rr_record)
        )
        feasibility_target = float(feasibility_target_rr_record["price"])
        feasibility_target_rank = (
            ladder_rr_records.index(feasibility_target_rr_record) + 1
            if feasibility_target_rr_record in ladder_rr_records
            else 1
        )
        gross_rr = _finite(feasibility_target_rr_record.get("gross_rr"), 0.0)
        net_rr = _finite(feasibility_target_rr_record.get("net_rr"), 0.0)

        selected_target_records: list[Dict[str, Any]] = list(ladder_rr_records[:MAX_TARGETS])
        structural_targets = [float(record["price"]) for record in selected_target_records]

        # v21 keeps trade management separate from market objectives.  1R is a
        # protection trigger, not a strategic market objective.  The shared
        # TradeAction schema still carries it first for evaluator compatibility;
        # default execution allocation at this trigger is now 0%.  Structural
        # S/R remains the source of strategic RR and later profit targets.
        direction_sign = 1.0 if candidate.direction == "LONG" else -1.0
        management_target = float(
            entry + direction_sign * initial_risk_distance * MANAGEMENT_TP_R
        )
        management_target_gross_rr = MANAGEMENT_TP_R
        management_target_net_rr = _net_rr(MANAGEMENT_TP_R, risk_metrics)
        target_1 = management_target
        management_target_record = {
            "price": management_target,
            "zone_class": "FIXED_R_MANAGEMENT",
            "score": None,
            "sources": ["FIXED_1R_PROTECTION"],
            "families": ["RISK_MANAGEMENT"],
        }

        execution_targets: list[float] = [management_target]
        tolerance = max(abs(entry), 1.0) * 1e-10
        for value in structural_targets:
            if all(abs(float(value) - existing) > tolerance for existing in execution_targets):
                execution_targets.append(float(value))

        primary_target_record = feasibility_target_rr_record

        target_distance = abs(feasibility_target - entry)
        target_space_score = _clamp(
            min(
                tp1_net_rr / max(MIN_TP1_NET_RR, 1e-12),
                net_rr / max(self.minimum_net_rr, 1e-12) if self.minimum_net_rr > 0 else 1.0,
            )
        )

        metrics = TradePlanMetrics(
            initial_risk_distance=initial_risk_distance,
            target_distance=target_distance,
            gross_rr=gross_rr,
            net_rr=net_rr,
            estimated_cost_usd=risk_metrics.estimated_cost_usd,
            stop_atr_multiple=initial_risk_distance / atr,
            target_space_score=target_space_score,
        )

        # --------------------------------------------------------------
        # 9. Plan construction
        # --------------------------------------------------------------

        native_facts = _setup_facts(candidate)
        native_zone = _mapping(native_facts.get("native_1d_zone"))
        native_mode = bool(native_zone)
        displayed_invalidation = (
            _positive(native_zone.get("wick_low" if candidate.direction == "LONG" else "wick_high"))
            if native_mode else None
        ) or float(candidate.invalidation_level)
        invalidation_condition = (
            "STRUCTURAL_INVALIDATION="
            f"{displayed_invalidation:.8f};"
            "CANDIDATE_ID="
            f"{candidate.candidate_id}"
        )

        action = TradeAction(
            action=(
                candidate.direction
            ),
            strategy_style="SWING",
            order_type="LIMIT",
            entry_zone=[
                float(
                    entry_zone[0]
                ),
                float(
                    entry_zone[1]
                ),
            ],
            entry_target=(
                float(
                    entry
                )
            ),
            entry_mode=(
                _entry_mode(
                    candidate
                )
            ),
            stop_loss=(
                float(
                    stop
                )
            ),
            take_profit_targets=[
                float(value)
                for value in execution_targets
            ],
            # Headline RR is bounded to the first two real objectives.
            # A TP3+ level can never inflate the advertised RR.
            risk_reward_ratio=(
                gross_rr
            ),
            invalidation_condition=(
                invalidation_condition
            ),
            market_type=(
                candidate.market_type
            ),
            margin_mode=(
                risk_metrics.margin_mode
            ),
            leverage=(
                float(
                    risk_metrics
                    .selected_leverage
                )
                if risk_metrics
                .selected_leverage
                > 0
                else None
            ),
            execution_source=(
                "DETERMINISTIC_SWING_PLANNER_PASSIVE_LIMIT_V23_32"
            ),
        )

        plan = TradePlan(
            symbol=(
                candidate.symbol
            ),
            timestamp=(
                timestamp_str
            ),
            strategy_version=(
                SWING_PLAN_VERSION
            ),
            data_as_of=(
                candidate.data_as_of
                or timestamp_str
            ),
            candidate_id=(
                candidate.candidate_id
            ),
            plan=(
                action
            ),
            metrics=(
                metrics
            ),
            risk_metrics=(
                risk_metrics
            ),
        )

        # --------------------------------------------------------------
        # 10. Feasibility diagnostics
        # --------------------------------------------------------------

        reason_codes: list[
            str
        ] = []

        # Crypto-zone feasibility:
        # - Structural TP1 is the nearest QUALIFIED target zone.
        # - The 1R protection trigger is separate from structural objectives.
        # - A genuinely strong obstacle inside 1R is always a hard veto.
        #   v23.5 deliberately removes the v23.3 H4/Daily-direction exception:
        #   an imperfect direction label must never rescue a trade whose path
        #   is structurally blocked before 1R.
        # - >=2R strategic space must be available by the first two structural
        #   objectives; the fixed 1R protection trigger never inflates RR.

        if blocking_obstacle_rr_record is not None:
            reason_codes.append(
                "STRONG_NEAR_OBSTACLE_BELOW_1R"
            )
            reason_codes.append(
                "INSUFFICIENT_TARGET_SPACE"
            )
        elif not tp1_space_pass:
            reason_codes.append(
                "INSUFFICIENT_TP1_SPACE"
            )
            reason_codes.append(
                "INSUFFICIENT_TARGET_SPACE"
            )
        elif not strategic_target_available:
            if farther_target_meets_minimum:
                reason_codes.append(
                    "STRATEGIC_TARGET_TOO_FAR"
                )
            else:
                reason_codes.append(
                    "INSUFFICIENT_TP2_SPACE"
                )
            reason_codes.append(
                "INSUFFICIENT_TARGET_SPACE"
            )

        risk_rejection = str(
            risk_metrics
            .rejection_reason
            or ""
        ).strip()

        if risk_rejection:
            reason_codes.append(
                "RISK_BLOCKED"
            )

            reason_codes.append(
                "RISK_BLOCKED:"
                + risk_rejection
            )

        if (
            risk_metrics
            .position_quantity
            <= 0
        ):
            reason_codes.append(
                "ZERO_POSITION_SIZE"
            )

        if (
            current_price > 0
        ):
            zone_low = min(
                entry_zone
            )

            zone_high = max(
                entry_zone
            )

            if (
                candidate.direction
                == "LONG"
                and current_price
                < stop
            ):
                reason_codes.append(
                    "MARKET_ALREADY_BEYOND_INVALIDATION"
                )

            elif (
                candidate.direction
                == "SHORT"
                and current_price
                > stop
            ):
                reason_codes.append(
                    "MARKET_ALREADY_BEYOND_INVALIDATION"
                )

            # 当前价格与 entry zone 的距离只是执行信息。
            # 不删除 Plan，也不创建新 entry。
            if (
                current_price
                < zone_low
            ):
                distance_to_zone = (
                    zone_low
                    - current_price
                )

            elif (
                current_price
                > zone_high
            ):
                distance_to_zone = (
                    current_price
                    - zone_high
                )

            else:
                distance_to_zone = (
                    0.0
                )

        else:
            distance_to_zone = None

        diagnostics = {
            "planner_version": (
                SWING_PLAN_VERSION
            ),
            "candidate_id": (
                candidate.candidate_id
            ),
            "candidate_stage": (
                candidate.stage
            ),
            "playbook": (
                candidate.playbook
            ),
            "direction": (
                candidate.direction
            ),
            "entry_policy": (
                _entry_policy(candidate)
            ),
            "entry_mode": (
                _entry_mode(candidate)
            ),
            "base_event_id": (
                base_event.event_id
            ),
            "base_event_type": (
                base_event.event_type
            ),
            "entry": (
                entry
            ),
            "entry_zone": (
                list(
                    entry_zone
                )
            ),
            "entry_source": (
                entry_diagnostics.get(
                    "entry_source"
                )
            ),
            "entry_source_field": (
                entry_diagnostics.get(
                    "entry_source_field"
                )
            ),
            "entry_source_event_id": (
                entry_diagnostics.get(
                    "entry_source_event_id"
                )
            ),
            "entry_source_event_type": (
                entry_diagnostics.get(
                    "entry_source_event_type"
                )
            ),
            "entry_reference_price": (
                entry_diagnostics.get(
                    "entry_reference_price"
                )
            ),
            "entry_execution_price": (
                entry_diagnostics.get(
                    "entry_execution_price"
                )
            ),
            "entry_execution_model": (
                entry_diagnostics.get(
                    "entry_execution_model"
                )
            ),
            "entry_zone_width": (
                entry_diagnostics.get(
                    "entry_zone_width"
                )
            ),
            "entry_zone_width_atr": (
                entry_diagnostics.get(
                    "entry_zone_width_atr"
                )
            ),
            "anchor_level": (
                entry_diagnostics.get(
                    "anchor_level"
                )
            ),
            "entry_distance_atr": (
                entry_diagnostics.get(
                    "entry_distance_atr"
                )
            ),
            "entry_anchor_shift_atr": (
                entry_diagnostics.get(
                    "entry_anchor_shift_atr"
                )
            ),
            "structural_invalidation": displayed_invalidation,
            "stop_reference_source": "NATIVE_1D_ORIGIN_WICK" if native_mode else "LEGACY_CANDIDATE_INVALIDATION",
            "stop_zone_id": str(native_zone.get("zone_id")) if native_mode else None,
            "stop_buffer_timeframe": "1D" if native_mode else "4H",
            "stop": (
                stop
            ),
            "atr_4h": (
                atr
            ),
            "stop_buffer_atr": (
                STOP_BUFFER_ATR
            ),
            "stop_atr_multiple": (
                metrics
                .stop_atr_multiple
            ),
            "target_1": (
                target_1
            ),
            "target_policy": (
                "SR_MAJOR_MINOR_V23_11__ONLY_MAJOR_SR_HARD_BLOCKS__MINOR_INTERMEDIATE_ARE_TARGETS"
            ),
            "near_obstacle_context_exception": False,
            "near_obstacle_context_exception_policy": None,
            "target_zone_merge_atr": (
                TARGET_ZONE_MERGE_ATR
            ),
            "target_front_run_atr": (
                TARGET_FRONT_RUN_ATR
            ),
            "management_target": (
                management_target
            ),
            "management_target_rank": (
                1
            ),
            "management_target_zone_class": (
                management_target_record.get(
                    "zone_class"
                )
            ),
            "management_target_zone_score": (
                management_target_record.get(
                    "score"
                )
            ),
            "management_target_source": (
                list(
                    management_target_record.get(
                        "sources",
                        [],
                    )
                )
            ),
            "management_target_gross_rr": (
                management_target_gross_rr
            ),
            "management_target_net_rr": (
                management_target_net_rr
            ),
            "management_target_available": True,
            "management_target_type": "FIXED_1R_PROTECTION_TRIGGER",
            "minimum_tp1_net_rr": (
                MIN_TP1_NET_RR
            ),
            "structural_tp1_target": (
                float(tp1_rr_record["price"])
            ),
            "tp1_target": (
                float(tp1_rr_record["price"])
            ),
            "tp1_gross_rr": (
                tp1_gross_rr
            ),
            "tp1_net_rr": (
                tp1_net_rr
            ),
            "tp1_space_pass": (
                tp1_space_pass
            ),
            "tp2_target": (
                float(tp2_rr_record["price"])
                if tp2_rr_record is not None
                else None
            ),
            "tp2_gross_rr": (
                tp2_gross_rr
            ),
            "tp2_net_rr": (
                tp2_net_rr
            ),
            "maximum_strategic_target_rank": (
                MAX_STRATEGIC_TARGET_RANK
            ),
            "farther_target_meets_minimum": (
                farther_target_meets_minimum
            ),
            "target_ladder_pass": (
                target_ladder_pass
            ),
            "strategic_target": (
                float(
                    strategic_target_rr_record[
                        "price"
                    ]
                )
                if strategic_target_rr_record
                is not None
                else None
            ),
            "strategic_target_rank": (
                (ladder_rr_records.index(strategic_target_rr_record) + 1)
                if strategic_target_rr_record is not None
                and strategic_target_rr_record in ladder_rr_records
                else None
            ),
            "strategic_target_source": (
                list(
                    strategic_target_rr_record.get(
                        "sources",
                        [],
                    )
                )
                if strategic_target_rr_record
                is not None
                else []
            ),
            "strategic_target_gross_rr": (
                float(
                    strategic_target_rr_record.get(
                        "gross_rr",
                        0.0,
                    )
                )
                if strategic_target_rr_record
                is not None
                else None
            ),
            "strategic_target_net_rr": (
                float(
                    strategic_target_rr_record.get(
                        "net_rr",
                        0.0,
                    )
                )
                if strategic_target_rr_record
                is not None
                else None
            ),
            "strategic_target_available": (
                strategic_target_available
            ),
            "feasibility_target": (
                feasibility_target
            ),
            "feasibility_target_rank": (
                feasibility_target_rank
            ),
            "target_source": (
                list(
                    primary_target_record
                    .get(
                        "sources",
                        [],
                    )
                )
            ),
            "target_rank": (
                (ladder_rr_records.index(primary_target_record) + 1)
                if primary_target_record in ladder_rr_records
                else 1
            ),
            "target_candidate_count": (
                target_candidate_count
            ),
            "qualified_target_count": (
                len(real_qualified_rr_records)
            ),
            "strong_obstacle_count": (
                len(strong_obstacle_rr_records)
            ),
            "weak_obstacle_count": (
                len([x for x in target_rr_records if not is_hard_obstacle(x) and target_tier(x) != "PROJECTED"])
            ),
            "tactical_target_count": (
                len([x for x in target_rr_records if target_tier(x) in {"TACTICAL", "REFERENCE"}])
            ),
            "checkpoint_below_1r_count": (
                len(checkpoint_rr_records)
            ),
            "projection_target_count": (
                len([x for x in target_rr_records if str(x.get("zone_class")) == "PROJECTED_TARGET"])
            ),
            "price_discovery_eligible": (
                price_discovery_eligible
            ),
            "strong_obstacle_before_first_projection": (
                strong_obstacle_before_first_projection
            ),
            "projection_used_in_ladder": (
                any(str(x.get("zone_class")) == "PROJECTED_TARGET" for x in ladder_rr_records)
            ),
            "tp1_zone_class": (
                str(tp1_rr_record.get("zone_class") or "")
            ),
            "tp1_zone_families": (
                list(tp1_rr_record.get("families") or [])
            ),
            "blocking_obstacle_below_1r": (
                blocking_obstacle_rr_record is not None
            ),
            "blocking_obstacle": (
                blocking_obstacle_rr_record
            ),
            "target_candidates": (
                target_records[
                    :10
                ]
            ),
            "target_rr_records": (
                target_rr_records[:10]
            ),
            "target_rr_record_count": (
                len(target_rr_records)
            ),
            "nearest_target_net_rr": (
                nearest_target_net_rr
            ),
            "best_market_target_gross_rr": (
                best_market_target_gross_rr
            ),
            "best_market_target_net_rr": (
                best_market_target_net_rr
            ),
            "best_market_target_rank": (
                best_market_target_rank
            ),
            "first_target_rank_meeting_minimum": (
                first_target_rank_meeting_minimum
            ),
            "later_target_can_meet_minimum": (
                later_target_can_meet_minimum
            ),
            "targets": (
                list(execution_targets)
            ),
            "structural_targets": (
                list(structural_targets)
            ),
            "management_tp_r": (
                MANAGEMENT_TP_R
            ),
            "primary_target_rr": (
                gross_rr
            ),
            "feasibility_target_gross_rr": (
                gross_rr
            ),
            "feasibility_target_net_rr": (
                net_rr
            ),
            "target_distance_atr": (
                target_distance
                / atr
            ),
            "gross_rr": (
                gross_rr
            ),
            "net_rr": (
                net_rr
            ),
            "minimum_net_rr": (
                self.minimum_net_rr
            ),
            "estimated_cost_usd": (
                risk_metrics
                .estimated_cost_usd
            ),
            "current_price": (
                current_price
            ),
            "distance_to_entry_zone": (
                distance_to_zone
            ),
            "risk_rejection_reason": (
                risk_rejection
            ),
            "geometry_complete": True,
            "execution_feasible": (
                not reason_codes
            ),
        }

        return TradePlanBuildResult(
            candidate_id=(
                candidate
                .candidate_id
            ),
            plan=(
                plan
            ),
            reason_codes=(
                _dedupe_strings(
                    reason_codes
                )
            ),
            diagnostics=(
                diagnostics
            ),
        )


def build_swing_plan(
    candidate: SwingCandidate,
    *,
    feature_bundle: Mapping[
        str,
        Any,
    ],
    timestamp_str: str,
    account_equity: float = (
        10000.0
    ),
    risk_manager: Optional[
        RiskManager
    ] = None,
    margin_mode: Optional[
        str
    ] = None,
    minimum_net_rr: Optional[
        float
    ] = None,
) -> TradePlanBuildResult:
    """Functional API.

    所有调用方最终应通过 RecommendationEngine 调用 Planner。

    保留这个函数只是为了：
    - 单元测试
    - Planner 自身独立测试

    Runtime / Web / CLI / Backtest / Brain
    不应直接调用它。
    """

    planner = (
        SwingTradePlanner(
            minimum_net_rr=(
                minimum_net_rr
            )
        )
    )

    return planner.build(
        candidate,
        feature_bundle=(
            feature_bundle
        ),
        timestamp_str=(
            timestamp_str
        ),
        account_equity=(
            account_equity
        ),
        risk_manager=(
            risk_manager
        ),
        margin_mode=(
            margin_mode
        ),
    )


__all__ = [
    "SWING_PLAN_VERSION",
    "DEFAULT_MIN_NET_RR",
    "STOP_BUFFER_ATR",
    "ENTRY_ZONE_ATR",
    "SwingTradePlanner",
    "build_swing_plan",
]