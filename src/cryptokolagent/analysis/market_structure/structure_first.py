"""v23.40 bounded historical structural clustering + body/wick S/R geometry.

Pure OHLC construction: confirmed price pivots own zone geometry; indicators are
annotations only. Historical interactions are observed facts, not predictive
strength. No touches after ``as_of`` may enter an earlier map.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from .confirmed_zigzag import lock_confirmed_swings
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass
class StructureZone:
    role: str
    core_low: float
    core_high: float
    extreme_low: float
    extreme_high: float
    origins: list[dict[str, Any]] = field(default_factory=list)
    formed_at: str = ""
    known_at: str = ""
    formation_facts: list[dict[str, Any]] = field(default_factory=list)
    cluster_facts: dict[str, Any] = field(default_factory=dict)
    # Zone prices freeze at structural confirmation, never adjusted by EMA/Fib.

    @property
    def low(self) -> float:
        return min(self.extreme_low, self.core_low)

    @property
    def high(self) -> float:
        return max(self.extreme_high, self.core_high)


def _ts(value: Any) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t


def _numbers(frame: pd.DataFrame, name: str) -> np.ndarray:
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)


def _origin_zone(frame: pd.DataFrame, point: Mapping[str, Any], tf: str,
                 reference: dict[str, Any], atr: np.ndarray,
                 body_edges: np.ndarray | None = None) -> StructureZone | None:
    """Form a price band from the pivot's actual base, body edges and wick extremes.

    The pivot plus contiguous preceding bars establish a price base. Closed
    pivot-confirmation bars may add a *nearby* body edge to prevent a lone
    pivot from becoming a zero-width acceptance zone. Geometry freezes at
    known_at; later retests, indicators and future candles cannot move it.
    """
    i = int(point['index'])
    locked_k = int(point.get('known_at_index', -1))
    k = int(point.get('pivot_known_at_index', locked_k))
    if not (0 <= i < k <= locked_k < len(frame)) or point['kind'] not in ('LOW', 'HIGH'):
        return None
    kind = str(point['kind'])
    pivot = frame.iloc[i]
    extreme = float(pivot['low'] if kind == 'LOW' else pivot['high'])
    local_atr = float(atr[i]) if np.isfinite(atr[i]) and atr[i] > 0 else extreme * .001
    if not np.isfinite(extreme) or extreme <= 0 or local_atr <= 0:
        return None
    # Only include contiguous preceding candles belonging to the *same base*.
    # A nearby wick alone cannot engulf an unrelated, much wider candle body.
    candles = [pivot]
    pivot_body = (min(float(pivot['open']), float(pivot['close'])) if kind == 'LOW'
                  else max(float(pivot['open']), float(pivot['close'])))
    for j in range(i - 1, max(-1, i - 6), -1):
        bar = frame.iloc[j]
        edge = float(bar['low'] if kind == 'LOW' else bar['high'])
        body = min(float(bar['open']), float(bar['close'])) if kind == 'LOW' else max(float(bar['open']), float(bar['close']))
        if (not np.isfinite(edge) or not np.isfinite(body)
                or abs(edge - extreme) > .50 * local_atr
                or abs(body - pivot_body) > .50 * local_atr):
            break
        candles.append(bar)
    bodies = [min(float(bar['open']), float(bar['close'])) if kind == 'LOW'
              else max(float(bar['open']), float(bar['close'])) for bar in candles]
    if not all(np.isfinite(x) and x > 0 for x in bodies):
        return None
    # Close-confirmed formation candles MAY contribute an observed body edge
    # only where they actually retest/overlap the original base. This does not
    # add arbitrary ATR padding or let the departure leg drag the core away.
    # It also cannot use candles after pivot confirmation (known_at).
    nearby_confirmed_bodies = []
    for j in range(i + 1, k + 1):
        bar = frame.iloc[j]
        edge = float(bar['low'] if kind == 'LOW' else bar['high'])
        body = (min(float(bar['open']), float(bar['close'])) if kind == 'LOW'
                else max(float(bar['open']), float(bar['close'])))
        if (np.isfinite(edge) and np.isfinite(body) and body > 0
                and abs(body - pivot_body) <= .50 * local_atr
                and abs(edge - extreme) <= .65 * local_atr):
            nearby_confirmed_bodies.append(body)
    # Body inflection is a separate observed turning-price fact. Search only
    # around the original pivot and its initial confirmation, never over the
    # full ZigZag waiting period. A single huge rejection wick must NOT pull
    # the body core down to its tail, or into the later departure trend.
    edges = (body_edges if body_edges is not None else
             (np.minimum(_numbers(frame, 'open'), _numbers(frame, 'close')) if kind == 'LOW'
              else np.maximum(_numbers(frame, 'open'), _numbers(frame, 'close'))))
    body_inflections: list[tuple[int, float]] = []
    left = min(3, i)
    right = min(2, k - i)
    for j in range(max(0, i - 3), min(k, i + 3) + 1):
        if j - left < 0 or j + right > k:
            continue
        value = float(edges[j])
        window = edges[j-left:j+right+1]
        if not np.isfinite(value) or not np.isfinite(window).all():
            continue
        is_body_pivot = (value <= min(window) if kind == 'LOW' else value >= max(window))
        if is_body_pivot and abs(value - pivot_body) <= .50 * local_atr:
            body_inflections.append((j, value))
    # A nearby body inflection helps locate the actual traded-price reversal;
    # it does NOT become a new independent structure or a separate strength.
    # Require the price to lie in the pivot's established body neighborhood.
    bodies.extend(nearby_confirmed_bodies)
    bodies.extend(value for _, value in body_inflections)
    core_low, core_high = min(bodies), max(bodies)
    if kind == 'LOW':
        wick_outer = min(float(bar['low']) for bar in candles)
        outer_low, outer_high, role = wick_outer, core_high, 'SUPPORT'
        rejection_wick = max(0., pivot_body - extreme)
        close_location = (float(pivot['close']) - float(pivot['low'])) / max(float(pivot['high'] - pivot['low']), 1e-9)
        # ZigZag reversal is known only at locked_k, so completed closes up
        # to that lock can establish departure. Geometry still stops at k.
        post_closes = _numbers(frame.iloc[i + 1:locked_k + 1], 'close')
        exit_distance = float(np.nanmax(post_closes)) - core_high
        # A LOW candle closes back in the upper part of its own range.
        # Comparing close to min(open, close) would be a tautology.
        pivot_defended = bool(close_location >= .60)
    else:
        wick_outer = max(float(bar['high']) for bar in candles)
        outer_low, outer_high, role = core_low, wick_outer, 'RESISTANCE'
        rejection_wick = max(0., extreme - pivot_body)
        close_location = (float(pivot['high']) - float(pivot['close'])) / max(float(pivot['high'] - pivot['low']), 1e-9)
        # ZigZag reversal is known only at locked_k, so completed closes up
        # to that lock can establish departure. Geometry still stops at k.
        post_closes = _numbers(frame.iloc[i + 1:locked_k + 1], 'close')
        exit_distance = core_low - float(np.nanmin(post_closes))
        # A HIGH candle closes back in the lower part of its own range.
        pivot_defended = bool(close_location >= .60)
    if not (0 < outer_low < outer_high):
        return None
    wick_share = rejection_wick / max(float(pivot['high'] - pivot['low']), 1e-9)
    departure_atr = max(exit_distance, 0.0) / local_atr
    # Formation categories are observable context, NOT calibrated probabilities.
    wick_reclaimed = bool(wick_share >= .25 and pivot_defended)
    departure = bool(departure_atr >= .50)
    formation = ('WICK_RECLAIM_AND_DEPARTURE' if wick_reclaimed and departure else
                 'STRUCTURAL_DEPARTURE' if departure else
                 'WICK_RECLAIM_ONLY' if wick_reclaimed else 'PIVOT_WITHOUT_CONFIRMED_DEPARTURE')
    fact = {
        'pivot_time': str(point.get('pivot_time')), 'known_time': str(point.get('known_time')),
        'timeframe': tf, 'pivot_kind': kind, 'base_candles': len(candles),
        'confirmation_body_edges': len(nearby_confirmed_bodies),
        'body_inflection_count': len(body_inflections),
        'body_inflection_prices': [round(x[1], 8) for x in body_inflections],
        'wick_inflection_price': round(extreme, 8),
        'pivot_initial_known_time': str(point.get('pivot_known_time') or point.get('known_time')),
        'geometry_formed_by_initial_pivot_confirmation_only': True,
        'zigzag_locked': bool(point.get('zigzag_locked', False)),
        'zigzag_confirmation_index': point.get('zigzag_confirmation_index'),
        'zigzag_confirmed_move_pct': point.get('zigzag_confirmed_move_pct'),
        'core_width_price': round(core_high - core_low, 8),
        'pivot_wick_share': round(wick_share, 6),
        'pivot_close_location_favorable': round(close_location, 6),
        'wick_reclaimed': wick_reclaimed, 'departure_confirmed': departure,
        'departure_atr_at_confirmation': round(departure_atr, 6),
        'formation': formation, 'source_atr': float(local_atr),
    }
    ref = dict(reference)
    ref['formation'] = formation
    ref['zigzag_locked'] = bool(point.get('zigzag_locked', False))
    ref['zigzag_confirmed_move_pct'] = point.get('zigzag_confirmed_move_pct')
    ref['wick_reclaimed'] = wick_reclaimed
    ref['departure_atr_at_confirmation'] = round(departure_atr, 6)
    return StructureZone(
        role=role, core_low=core_low, core_high=core_high,
        extreme_low=outer_low, extreme_high=outer_high,
        origins=[ref], formed_at=str(point.get('pivot_time') or ''),
        known_at=str(point.get('known_time') or ''), formation_facts=[fact],
    )


def _formation_atr(zone: StructureZone, fallback: float | None = None) -> float:
    """Frozen formation ATR; NEVER replace a known historical scale with live ATR.

    Hand-constructed/legacy test zones may use an explicit fallback; production
    origins always contain source_atr at formation. A malformed historical
    scale cannot silently inherit a later, much larger ATR.
    """
    scales = []
    for fact in zone.formation_facts:
        try:
            value = float(fact.get('source_atr'))
        except (TypeError, ValueError, OverflowError):
            continue
        if np.isfinite(value) and value > 0:
            scales.append(value)
    if scales:
        return min(scales)
    if fallback is not None and np.isfinite(fallback) and fallback > 0:
        return float(fallback)
    return 0.0


def _can_merge(a: StructureZone, b: StructureZone, atr: float | None = None,
               *, max_core_span_atr: float = 1.0,
               max_center_separation_atr: float = .55,
               max_gap_atr: float = .15) -> bool:
    """Pairwise compatibility using origin-frozen price scales, never wick overlap.

    Cross-timeframe scales use the more conservative (smaller) formation ATR.
    Distinct adjacent levels may touch via long wicks but cannot be fused.
    """
    if a.role != b.role:
        return False
    # Historical ranges must at least meet; wick contact alone is never enough.
    if min(a.high, b.high) < max(a.low, b.low):
        return False
    scale_a = _formation_atr(a, atr)
    scale_b = _formation_atr(b, atr)
    if min(scale_a, scale_b) <= 0:
        return False
    scale = min(scale_a, scale_b)
    mid_a = (a.core_low + a.core_high) / 2.0
    mid_b = (b.core_low + b.core_high) / 2.0
    gap = max(a.core_low - b.core_high, b.core_low - a.core_high, 0.0)
    span = max(a.core_high, b.core_high) - min(a.core_low, b.core_low)
    if not all(np.isfinite(x) for x in (mid_a, mid_b, gap, span)):
        return False
    return bool(abs(mid_a - mid_b) <= max_center_separation_atr * scale + 1e-9
                and gap <= max_gap_atr * scale + 1e-9
                and span <= max_core_span_atr * scale + 1e-9)


def _same_turn(a: StructureZone, b: StructureZone) -> bool:
    """Multitimeframe descriptions within the same turn are ONE density vote."""
    if not a.formed_at or not b.formed_at:
        return False
    try:
        a_t, b_t = _ts(a.formed_at), _ts(b.formed_at)
    except (ValueError, TypeError):
        return False
    a_tf = str(a.formation_facts[0].get('timeframe', '')) if a.formation_facts else ''
    b_tf = str(b.formation_facts[0].get('timeframe', '')) if b.formation_facts else ''
    if a_tf == b_tf:
        # Distinct locked swings on the SAME timeframe are separate turns,
        # even when they both occur within 24h. Exact duplicates are not.
        return a_t == b_t
    tol = 4 * 86400 if '1W' in (a_tf, b_tf) else 86400
    return abs((a_t - b_t).total_seconds()) <= tol


def _episode_representatives(members: list[StructureZone]) -> list[StructureZone]:
    """One genuine observed body interval per distinct turning episode."""
    episodes: list[list[StructureZone]] = []
    for zone in sorted(members, key=lambda z: (z.formed_at, z.known_at,
                                                z.core_low, z.core_high)):
        for episode in episodes:
            if all(_same_turn(zone, prior) for prior in episode):
                episode.append(zone)
                break
        else:
            episodes.append([zone])
    result = []
    for episode in episodes:
        # Prefer a real nonzero-width body interval, then the narrowest band.
        # An isolated zero-width body point must not collapse a valid band.
        result.append(min(episode, key=lambda z: (
            z.core_high <= z.core_low,
            z.core_high - z.core_low,
            z.formed_at, z.known_at)))
    return result


def _core_density(members: list[StructureZone]) -> tuple[float, float, dict[str, Any]]:
    """Find the maximum independent BODY-interval overlap, not their union.

    This sweep uses actual observed endpoints, no ATR padding and no wick
    geometry. Non-overlapping but very-nearby levels keep a real member's body
    range (medoid); it never fills the empty gap between two price layers.
    """
    reps = _episode_representatives(members)
    intervals = [(float(m.core_low), float(m.core_high)) for m in reps]
    low = min(m.core_low for m in members)
    high = max(m.core_high for m in members)
    endpoints = sorted(set(v for ab in intervals for v in ab))
    spans: list[tuple[int, float, float]] = []
    for left, right in zip(endpoints, endpoints[1:]):
        if right <= left:
            continue
        midpoint = (left + right) / 2
        count = sum(a <= midpoint <= b for a, b in intervals)
        if count:
            spans.append((count, left, right))
    # Pick maximum-coverage continuous interval(s), tie break with the
    # historical median body center rather than a future market price.
    count_max = max((count for count, _, _ in spans), default=0)
    max_runs: list[tuple[float, float]] = []
    for count, left, right in spans:
        if count != count_max:
            continue
        if max_runs and abs(max_runs[-1][1] - left) < 1e-8:
            max_runs[-1] = (max_runs[-1][0], right)
        else:
            max_runs.append((left, right))
    centers = [((a + b) / 2) for a, b in intervals]
    central_price = float(np.median(centers))
    if count_max >= 2 and max_runs:
        core_l, core_h = min(max_runs, key=lambda ab: (
            abs((ab[0] + ab[1]) / 2 - central_price), -(ab[1] - ab[0]), ab[0]))
        rule = 'MAX_DISTINCT_EPISODE_BODY_OVERLAP'
    else:
        # With zero independent body overlap the cluster may still represent
        # very close price levels. Retain a REAL body range as the core.
        chosen = min(reps, key=lambda z: (
            abs((z.core_low + z.core_high) / 2 - central_price),
            z.core_high <= z.core_low,
            z.core_high - z.core_low, z.core_low))
        core_l, core_h = chosen.core_low, chosen.core_high
        rule = 'OBSERVED_MEMBER_MEDOID_NO_GAP_BRIDGE'
    core_l, core_h = float(core_l), float(core_h)
    meta = {
        'algorithm': 'BOUNDED_FORMATION_ATR_COMPLETE_LINK_BODY_DENSITY_V23_40',
        'core_rule': rule,
        'origin_count': len(members),
        'distinct_density_episodes': len(reps),
        'max_independent_body_overlap': count_max,
        'macro_structure_low': float(low),
        'macro_structure_high': float(high),
        'macro_structure_width': float(high - low),
        'member_core_intervals': [[float(m.core_low), float(m.core_high)] for m in members],
        'member_source_atrs': [_formation_atr(m) or None for m in members],
        'wick_extreme_low': min(float(m.extreme_low) for m in members),
        'wick_extreme_high': max(float(m.extreme_high) for m in members),
    }
    return core_l, core_h, meta


def _merge(zones: list[StructureZone], atr: float | None = None,
           *, config: Any = None) -> list[StructureZone]:
    """Incremental immutable membership: complete-link + bounded core span.

    Sort by confirmation time: a new origin may join an existing cluster, but
    cannot move previously assigned members to another group. Earlier maps do
    not depend on later origins or current market ATR.
    """
    max_span = float(getattr(config, 'cluster_max_core_span_source_atr', 1.0))
    max_centers = float(getattr(config, 'cluster_max_center_gap_source_atr', .55))
    max_gap = float(getattr(config, 'cluster_max_disjoint_gap_source_atr', .15))
    clusters: list[list[StructureZone]] = []
    for zone in sorted(zones, key=lambda z: (z.known_at, z.formed_at, z.role,
                                             (z.core_low + z.core_high) / 2,
                                             z.core_low, z.core_high)):
        choices: list[tuple[float, int]] = []
        for idx, members in enumerate(clusters):
            if not all(_can_merge(zone, member, atr,
                                  max_core_span_atr=max_span,
                                  max_center_separation_atr=max_centers,
                                  max_gap_atr=max_gap) for member in members):
                continue
            all_members = members + [zone]
            span = max(x.core_high for x in all_members) - min(x.core_low for x in all_members)
            scales = [_formation_atr(x, atr) for x in all_members]
            if min(scales) <= 0 or span > max_span * min(scales) + 1e-9:
                continue
            centroid = float(np.median([(x.core_low + x.core_high) / 2 for x in members]))
            choices.append((abs((zone.core_low + zone.core_high) / 2 - centroid), idx))
        if choices:
            clusters[min(choices)[1]].append(zone)
        else:
            clusters.append([zone])
    result: list[StructureZone] = []
    for members in clusters:
        core_low, core_high, meta = _core_density(members)
        result.append(StructureZone(
            role=members[0].role,
            core_low=core_low, core_high=core_high,
            extreme_low=min(m.extreme_low for m in members),
            extreme_high=max(m.extreme_high for m in members),
            origins=[ref for m in members for ref in m.origins],
            formed_at=min(m.formed_at for m in members),
            known_at=max(m.known_at for m in members),
            formation_facts=[fact for m in members for fact in m.formation_facts],
            cluster_facts=meta,
        ))
    return result


def _structural_episodes(facts: Sequence[Mapping[str, Any]]) -> int:
    """Collapse multiple-TF descriptions of the *same* turning event.

    A weekly/daily/4H pivot at essentially the same turning time isn't 3
    independent defenses. Separate turns in the same price band count separately.
    """
    events = []
    for fact in facts:
        if fact.get('pivot_time'):
            events.append((_ts(fact['pivot_time']), str(fact.get('timeframe'))))
    clusters: list[list[tuple[pd.Timestamp, str]]] = []
    for when, tf in sorted(events):
        placed = False
        for members in clusters:
            # A 1W swing represents a broad event; a 4H versus 1D turn within
            # 24h is a single event. Always compare to *all* cluster members.
            if all((when == t if tf == ttf else
                    abs((when - t).total_seconds()) <= (4 * 86400 if '1W' in (tf, ttf) else 86400))
                   for t, ttf in members):
                members.append((when, tf))
                placed = True
                break
        if not placed:
            clusters.append([(when, tf)])
    return len(clusters)


def _prepared(frame: pd.DataFrame) -> dict[str, Any]:
    if frame is None or frame.empty:
        return {}
    time_col = 'close_time' if 'close_time' in frame else 'datetime' if 'datetime' in frame else None
    if time_col is None:
        return {}
    return {'dates': pd.to_datetime(frame[time_col], utc=True).dt.tz_convert(None).to_numpy(dtype='datetime64[ns]'),
            **{field: _numbers(frame, field) for field in ('open', 'high', 'low', 'close')}}


def observe_interactions(frame: pd.DataFrame, zone: StructureZone, *, limit: int = 24,
                         prepared: dict[str, Any] | None = None,
                         reaction_horizon: int = 6) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Observe a zone's original role using CLOSED candles on its own TF.

    Three distinct price facts must not be conflated:
    (1) Wick penetration without an adverse close is a *probe*, NOT a break.
    (2) An adverse close through the *body core* challenges the old role,
        even when a long historical wick hasn't been exceeded.
    (3) An adverse close beyond the historical *wick extreme* invalidates
        that origin's role. The old origin NEVER becomes the opposite role
        automatically. A fresh confirmed structure must create a new one.

    From a core challenge (not full invalidation), only two consecutive
    already-closed defending-side candles can reestablish role. An isolated
    reclaim candle alone does not restore passive qualification.

    Each event retains the observed OHLC. No unobservable intrabar path or
    future bar contributes to the current state. Reaction excursions exclude
    the contact bar; incomplete future windows are right-censored.
    """
    data = prepared if prepared is not None else _prepared(frame)
    defaults = {'touch_count': 0, 'last_interaction_at': None, 'interaction_counts': {},
                'role_status': 'INTACT', 'last_break_at': None, 'last_reclaim_at': None,
                'extreme_close_break_at': None, 'opposite_role_retest_count': 0,
                'role_reversal_observed': False, 'last_role_flip_at': None,
                'completed_episode_count': 0, 'completed_episodes': [],
                'right_censored_episode_count': 0}
    if not data or not zone.known_at:
        return [], defaults
    dates, op, hi, lo, cl = (data[x] for x in ('dates', 'open', 'high', 'low', 'close'))
    start = int(np.searchsorted(dates, np.datetime64(_ts(zone.known_at)), side='right'))
    n = len(dates)
    if start >= n:
        return [], defaults

    def favorable(close: float) -> bool:
        return close >= zone.core_high if zone.role == 'SUPPORT' else close <= zone.core_low

    def core_broken(close: float) -> bool:
        return close < zone.core_low if zone.role == 'SUPPORT' else close > zone.core_high

    def extreme_broken(close: float) -> bool:
        return close < zone.low if zone.role == 'SUPPORT' else close > zone.high

    prior_close = float(cl[start - 1]) if start else float('nan')
    if np.isfinite(prior_close) and extreme_broken(prior_close):
        status = 'INVALIDATED'
    elif np.isfinite(prior_close) and core_broken(prior_close):
        status = 'CHALLENGED'
    else:
        status = 'INTACT'
    events: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    touch_active = False
    role_close_since_touch = bool(np.isfinite(prior_close) and favorable(prior_close))
    reclaim_streak = 0
    last_break_at = None
    last_reclaim_at = None
    last_extreme_at = None
    last_interaction_at = None
    opposite_role_retests = 0
    flip_pending = False
    flip_confirmed = False
    last_flip_at = None
    for i in range(start, n):
        if not all(np.isfinite(x) for x in (op[i], hi[i], lo[i], cl[i])):
            # A corrupted/missing candle cannot confirm a reclaim streak.
            reclaim_streak = 0
            touch_active = False
            role_close_since_touch = False
            prior_close = float('nan')
            continue
        opened, high, low, close = [float(x) for x in (op[i], hi[i], lo[i], cl[i])]
        contact = low <= zone.high and high >= zone.low
        defended = favorable(close)
        challenged_close = core_broken(close)
        invalidating_close = extreme_broken(close)
        pierced = low < zone.low if zone.role == 'SUPPORT' else high > zone.high
        opened_favorable = favorable(opened)
        old_status = status
        was_core_broken = bool(np.isfinite(prior_close) and core_broken(prior_close))
        new_touch = contact and not touch_active and role_close_since_touch and status != 'INVALIDATED'
        label = None

        if status == 'INVALIDATED':
            # Opposite role is observational only. First a fully closed break,
            # then a separate retest *from* the broken side that closes back
            # on that side, then an additional closed candle holding there.
            # An isolated wick or one bar that opens on the original side
            # cannot produce a confirmed support<->resistance role flip.
            if flip_confirmed and defended:
                flip_confirmed = False
                flip_pending = False
                label = 'FLIPPED_ROLE_BROKEN'
            elif flip_pending:
                if invalidating_close:
                    flip_confirmed = True
                    flip_pending = False
                    last_flip_at = str(pd.Timestamp(dates[i]))
                    label = 'ROLE_FLIP_CONFIRMED'
                else:
                    flip_pending = False
            if (not flip_confirmed and not flip_pending and label is None
                    and contact and not touch_active and invalidating_close
                    and np.isfinite(prior_close) and extreme_broken(prior_close)
                    and extreme_broken(opened)):
                label = 'OPPOSITE_SIDE_RETEST'
                flip_pending = True
                opposite_role_retests += 1
        elif invalidating_close:
            status = 'INVALIDATED'
            label = 'EXTREME_CLOSE_BREAK'
            last_break_at = last_extreme_at = str(pd.Timestamp(dates[i]))
            reclaim_streak = 0
        elif challenged_close:
            if old_status != 'CHALLENGED' or not was_core_broken:
                label = 'CORE_CLOSE_BREACH'
            status = 'CHALLENGED'
            if old_status != 'CHALLENGED':
                last_break_at = str(pd.Timestamp(dates[i]))
            reclaim_streak = 0
        elif old_status == 'CHALLENGED':
            if defended:
                reclaim_streak += 1
                if reclaim_streak == 1:
                    label = 'CORE_RECLAIM'
                    last_reclaim_at = str(pd.Timestamp(dates[i]))
                elif reclaim_streak >= 2:
                    status = 'REESTABLISHED'
                    label = 'REESTABLISHED_AFTER_CLOSED_HOLD'
            else:
                # Still inside the old core. Not a confirmed recovery.
                reclaim_streak = 0
        elif old_status == 'REESTABLISHED' and not defended:
            # A reestablished zone being traded inside is not itself a full
            # invalidation; side/AT_PRICE determines entry eligibility.
            reclaim_streak = 0

        if label is None and new_touch:
            if pierced and opened_favorable and defended:
                label = 'SWEEP_RECLAIM'
            elif defended:
                label = 'TOUCH_DEFEND_CLOSE'
            else:
                label = 'TOUCH_UNRESOLVED'
        if label is not None:
            last_interaction_at = str(pd.Timestamp(dates[i]))
            events.append({
                'event_type': label, 'observed_at': last_interaction_at,
                'open': opened, 'high': high, 'low': low, 'close': close,
                'close_relative_to_zone': ('EXTREME_BREAK' if invalidating_close else
                                           'CORE_BREACH' if challenged_close else
                                           'DEFENDED' if defended else 'INSIDE_CORE'),
                'penetration_price': (max(zone.low - low, 0.) if zone.role == 'SUPPORT'
                                      else max(high - zone.high, 0.)),
                'status_after_close': status,
            })
        if new_touch:
            episodes.append({'at': str(pd.Timestamp(dates[i])), 'index': i,
                             'touch_close_defended': bool(defended),
                             'touch_wick_pierced': bool(pierced)})
        if contact:
            touch_active = True
            role_close_since_touch = False
        else:
            touch_active = False
            if defended and status != 'INVALIDATED':
                role_close_since_touch = True
        prior_close = close

    completed: list[dict[str, Any]] = []
    for episode in episodes:
        i = episode['index']
        if i + reaction_horizon >= n:
            continue
        end = i + reaction_horizon + 1
        future_high = float(np.nanmax(hi[i + 1:end]))
        future_low = float(np.nanmin(lo[i + 1:end]))
        future_close = cl[i + 1:end]
        episode['max_favorable_price_after_touch_bar'] = (
            max(future_high - zone.high, 0.) if zone.role == 'SUPPORT'
            else max(zone.low - future_low, 0.))
        episode['max_adverse_price_after_touch_bar'] = (
            max(zone.low - future_low, 0.) if zone.role == 'SUPPORT'
            else max(future_high - zone.high, 0.))
        episode['close_broken_within_horizon'] = bool(np.any(
            future_close < zone.low if zone.role == 'SUPPORT' else future_close > zone.high))
        episode['close_defended_within_horizon'] = bool(np.any(
            future_close >= zone.high if zone.role == 'SUPPORT' else future_close <= zone.low))
        completed.append(episode)
    counts = {kind: sum(ev['event_type'] == kind for ev in events) for kind in
              ('SWEEP_RECLAIM', 'CORE_CLOSE_BREACH', 'EXTREME_CLOSE_BREAK',
               'CORE_RECLAIM', 'REESTABLISHED_AFTER_CLOSED_HOLD',
               'OPPOSITE_SIDE_RETEST', 'ROLE_FLIP_CONFIRMED', 'FLIPPED_ROLE_BROKEN',
               'TOUCH_DEFEND_CLOSE', 'TOUCH_UNRESOLVED')}
    # Backward-compatible event names are factual close-break aggregates.
    counts['CLOSE_BREAK'] = counts['CORE_CLOSE_BREACH'] + counts['EXTREME_CLOSE_BREAK']
    counts['BREAK_RECLAIM'] = counts['CORE_RECLAIM']
    return events[-limit:], {
        'touch_count': len(episodes), 'last_interaction_at': last_interaction_at,
        'interaction_counts': counts, 'role_status': status,
        'last_break_at': last_break_at, 'last_reclaim_at': last_reclaim_at,
        'extreme_close_break_at': last_extreme_at,
        'opposite_role_retest_count': opposite_role_retests,
        'role_reversal_observed': flip_confirmed,
        'last_role_flip_at': last_flip_at,
        'completed_episode_count': len(completed),
        'defended_close_episode_count': sum(x['touch_close_defended'] for x in completed),
        'post_touch_closed_break_count': sum(x['close_broken_within_horizon'] for x in completed),
        'post_touch_closed_defend_count': sum(x['close_defended_within_horizon'] for x in completed),
        'median_favorable_price_after_touch': float(np.median([
            x['max_favorable_price_after_touch_bar'] for x in completed])) if completed else None,
        'median_adverse_price_after_touch': float(np.median([
            x['max_adverse_price_after_touch_bar'] for x in completed])) if completed else None,
        'completed_episodes': completed[-12:],
        'right_censored_episode_count': len(episodes) - len(completed),
        'excursion_intrabar_sequence_known': False,
    }


def _zone_id(refs: Sequence[Mapping[str, Any]]) -> str:
    import hashlib
    keys = '|'.join(sorted(str(x.get('evidence_key')) for x in refs))
    return 'SR:' + hashlib.sha256(keys.encode('utf-8')).hexdigest()[:20]

def _role_entry_eligible(side: str, role: str, status: str) -> bool:
    """Original S/R role may be traded only when its closed-bar role survives.

    Geometry / current price alone MUST NOT reactivate a challenged zone.
    """
    return bool(side == role and status in ('INTACT', 'REESTABLISHED'))


def build_structure_first_map(engine: Any, *, frame: pd.DataFrame, daily_frame: pd.DataFrame,
                              as_of_index: int, event_time: str, current_atr: float,
                              swing_highs: Sequence[Mapping[str, Any]] | None = None,
                              swing_lows: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    from .support_resistance import SR_ENGINE_VERSION
    empty = {'engine_version': SR_ENGINE_VERSION, 'zones': [], 'supports': [], 'resistances': [],
             'entry_supports': [], 'entry_resistances': [], 'target_supports': [],
             'target_resistances': [], 'market_state': {}, 'ai_context': {}, 'history_bars': {}}
    if frame is None or frame.empty or not 0 <= as_of_index < len(frame):
        return empty
    h4, daily, weekly = engine._history_frames(frame=frame, daily_frame=daily_frame, event_time=event_time, as_of_index=as_of_index)
    if h4.empty:
        return empty
    cutoff = _ts(event_time)
    # The legacy weekly resample contains a provisional *future*-dated bar.
    # Reject it rather than admitting an unclosed week as confirmed structure.
    if not weekly.empty and 'close_time' in weekly:
        weekly = weekly.loc[pd.to_datetime(weekly['close_time'], utc=True).dt.tz_convert(None) <= cutoff].reset_index(drop=True)
    current_price = float(h4.iloc[-1]['close'])
    atr_value = max(float(current_atr), 1e-9)
    if not np.isfinite(current_price) or current_price <= 0:
        return empty
    config = engine.config
    specs = [
        (h4, '4H', config.h4_pivot_left, config.h4_pivot_right, config.h4_min_prominence_atr, config.max_h4_pivots),
        (daily, '1D', config.daily_pivot_left, config.daily_pivot_right, config.daily_min_prominence_atr, config.max_daily_pivots),
        (weekly, '1W', config.weekly_pivot_left, config.weekly_pivot_right, config.weekly_min_prominence_atr, config.max_weekly_pivots),
    ]
    origins: list[StructureZone] = []
    point_by_tf: dict[str, list[dict[str, Any]]] = {}
    for source, tf, left, right, prominence, cap in specs:
        if source.empty:
            point_by_tf[tf] = []
            continue
        # Use a wider input inventory so the ZigZag alternation can form
        # before limiting the number of immutable, completed swing origins.
        pivot_candidates = engine._confirmed_pivots(
            source, timeframe=tf, left=left, right=right,
            min_prominence_atr=prominence, max_points=max(len(source) * 2, cap))
        deviation = {'4H': config.zigzag_h4_reversal_pct,
                     '1D': config.zigzag_daily_reversal_pct,
                     '1W': config.zigzag_weekly_reversal_pct}[tf]
        points = lock_confirmed_swings(pivot_candidates, reversal_pct=deviation, max_points=cap)
        point_by_tf[tf] = points
        refs = engine._pivot_refs(points, current_price=current_price, atr_value=atr_value,
                                  max_distance_atr=config.max_reference_distance_atr, bars=len(source))
        refs_by_key = {(r['pivot_time'], r['pivot_kind']): r for r in refs}
        source_atr = engine._atr(source).to_numpy(dtype=float)
        opens, closes = _numbers(source, 'open'), _numbers(source, 'close')
        edge_by_kind = {'LOW': np.minimum(opens, closes), 'HIGH': np.maximum(opens, closes)}
        for point in points:
            ref = refs_by_key.get((point.get('pivot_time'), point.get('kind')))
            if ref is None:
                continue
            zone = _origin_zone(source, point, tf, ref, source_atr,
                                body_edges=edge_by_kind.get(str(point['kind'])))
            if zone is not None and zone.known_at and _ts(zone.known_at) <= cutoff:
                origins.append(zone)
    if not origins:
        return {**empty, 'history_bars': {'4H': len(h4), '1D': len(daily), '1W': len(weekly)}}
    structural = _merge(origins, config=config)
    auxiliary = []
    # EMA and Fibs annotate confirmed candle-derived geometry only.  Their
    # number/position has no influence on grade, priority or zone borders.
    for tf, source in (('4H', h4), ('1D', daily), ('1W', weekly)):
        auxiliary += engine._ema_refs(source, timeframe=tf, current_price=current_price,
                                      atr_value=atr_value, max_distance_atr=config.max_reference_distance_atr)
        points = point_by_tf[tf]
        legs = config.fib_h4_legs if tf == '4H' else config.fib_daily_legs if tf == '1D' else config.fib_weekly_legs
        auxiliary += engine._fib_refs(engine._alternating_legs(points, legs), timeframe=tf,
                                       current_price=current_price, atr_value=atr_value,
                                       max_distance_atr=config.max_reference_distance_atr)
    # Prepared once per decision; repeated pandas conversion per candidate
    # would dominate 9k-step BTC backtests.
    observed_frames = {'4H': h4, '1D': daily, '1W': weekly}
    observed_prepared = {tf: _prepared(source) for tf, source in observed_frames.items()}
    zones: list[dict[str, Any]] = []
    for item in structural:
        lo, hi = item.low, item.high
        center = (item.core_low + item.core_high) / 2.0
        if abs(center - current_price) > config.max_reference_distance_atr * atr_value:
            continue
        # A historical support above current price is not automatically a
        # resistance. Opposite-role pivots retain their own identities.
        if item.core_low <= current_price <= item.core_high:
            side = 'AT_PRICE'
        elif item.role == 'SUPPORT' and current_price < item.core_low:
            side = 'ROLE_NOT_CURRENT'
        elif item.role == 'RESISTANCE' and current_price > item.core_high:
            side = 'ROLE_NOT_CURRENT'
        else:
            side = item.role
        refs = list(item.origins)
        tf_price = {str(x.get('timeframe')) for x in refs}
        max_tf = max(({'4H': 1, '1D': 2, '1W': 3}.get(x, 0) for x in tf_price), default=0)
        raw_pivot_refs = len(refs)
        independent = _structural_episodes(item.formation_facts)
        max_prom = max((float(x.get('prominence_atr') or 0) for x in refs), default=0)
        formation_facts = item.formation_facts
        departed = [f for f in formation_facts if f.get('departure_confirmed')]
        wicked = [f for f in formation_facts if f.get('wick_reclaimed')]
        rejected_departures = [f for f in formation_facts if f.get('wick_reclaimed') and f.get('departure_confirmed')]
        formation_supported = bool(departed)
        # Grade denotes demonstrated structural origin significance, not the
        # probability that a future retest will hold. Multiple *independent*
        # base/rejection formations deserve more priority than duplicate TF
        # readings of the same turning candle.
        if independent >= 3 and (max_tf >= 2 or len(rejected_departures) >= 2):
            grade = 'PRIMARY'
        elif independent >= 2 or (max_tf >= 2 and formation_supported):
            grade = 'STRONG'
        else:
            grade = 'NORMAL'
        significant = 'MAJOR' if grade == 'PRIMARY' else 'INTERMEDIATE' if grade == 'STRONG' else 'MINOR'
        # The lifecycle is assessed at the highest *structural* timeframe.
        # A 4H wick cannot override an established 1D/1W closed-bar role.
        observation_tf = '1W' if max_tf >= 3 else '1D' if max_tf >= 2 else '4H'
        observation_frame = observed_frames[observation_tf]
        if not observation_frame.empty and item.known_at:
            interactions, observations = observe_interactions(
                observation_frame, item, prepared=observed_prepared[observation_tf],
                reaction_horizon=6 if observation_tf == '4H' else 4 if observation_tf == '1D' else 2,
            )
        else:
            interactions, observations = [], {'touch_count': 0, 'last_interaction_at': None,
                                               'interaction_counts': {}, 'role_status': 'INTACT',
                                               'completed_episode_count': 0, 'completed_episodes': []}
        status = str(observations.get('role_status') or 'INTACT')
        # The name `historical_validated` is legacy API compatibility; it now
        # means at least one actually observed independent *completed* test
        # that closed back on the original side. No pivot grade may set it.
        observed_defenses = int(observations.get('defended_close_episode_count') or 0)
        validated = observed_defenses > 0
        # A single untouched 4H pivot with a long wick is not a key trading
        # level merely because the wick is deep. Require both observed
        # departure and higher-TF or distinct price origins for passive entry.
        role_eligible = _role_entry_eligible(side, item.role, status)
        historical_scale = _formation_atr(item)
        core_width = item.core_high - item.core_low
        # A wide macro structure remains informative as a target/obstacle,
        # but is not a precise entry band. Do not fabricate a narrower band.
        precise_entry_geometry = bool(historical_scale > 0 and 0 < core_width <= historical_scale)
        eligible = bool(role_eligible and precise_entry_geometry)
        key_origin = bool(independent >= 2 or (max_tf >= 2 and formation_supported))
        passive = bool(eligible and formation_supported and key_origin
                       and grade in ('STRONG', 'PRIMARY'))
        # No automatic break->support reversal, and no past-event bonuses.
        others = [r for r in auxiliary if lo <= float(r['price']) <= hi]
        all_refs = refs + others
        methods = sorted({str(r.get('method')) for r in all_refs})
        timeframes = sorted({str(r.get('timeframe')) for r in all_refs})
        keys = {str(r.get('evidence_key')) for r in all_refs}
        uniq = {str(r.get('independence_key')) for r in all_refs}
        support_anchor = len(refs) if item.role == 'SUPPORT' else 0
        resistance_anchor = len(refs) if item.role == 'RESISTANCE' else 0
        # Do not overwrite eligibility with a geometry-only check: a historical
        # CHALLENGED zone is not an active original-role entry or target.
        formed_age_days = max((cutoff - _ts(item.formed_at)).total_seconds() / 86400.0, 0.0)
        last_at = observations.get('last_interaction_at')
        last_interaction_age_days = (
            max((cutoff - _ts(last_at)).total_seconds() / 86400.0, 0.0)
            if last_at else None
        )
        zone = {
            'zone_id': _zone_id(refs),
            'formed_at': item.formed_at, 'known_at': item.known_at,
            'origin_algorithm': 'LOCKED_ZIGZAG_BOUNDED_BODY_DENSITY_V23_40',
            'formed_age_days': formed_age_days,
            'last_interaction_age_days': last_interaction_age_days,
            'origin_role': item.role, 'side': side,
            # This describes current observed relation only; even an old
            # intact pivot is NOT proven likely to defend again.
            'current_relevance': (
                'OPPOSITE_ROLE_RETEST_CONFIRMED_ORIGINAL_INVALIDATED' if (status == 'INVALIDATED' and observations.get('role_reversal_observed'))
                else 'CLOSED_BAR_ROLE_INVALIDATED' if status == 'INVALIDATED'
                else 'CLOSED_BAR_ROLE_CHALLENGED' if status == 'CHALLENGED'
                else 'CLOSED_BAR_ROLE_REESTABLISHED' if status == 'REESTABLISHED'
                else 'ZONE_CURRENTLY_BEING_TESTED' if side == 'AT_PRICE'
                else 'ROLE_SIDE_OBSERVED_NO_RETEST' if eligible and observations['touch_count'] == 0
                else 'ROLE_SIDE_OBSERVED_WITH_RETESTS' if eligible else 'ROLE_NOT_CURRENT'
            ),
            'role_status': status,
            'last_break_at': observations.get('last_break_at'),
            'last_reclaim_at': observations.get('last_reclaim_at'),
            'last_extreme_break_at': observations.get('extreme_close_break_at'),
            'last_role_flip_at': observations.get('last_role_flip_at'),
            'current_observed_role': (('RESISTANCE' if item.role == 'SUPPORT' else 'SUPPORT')
                                      if observations.get('role_reversal_observed')
                                      else item.role if status in ('INTACT', 'REESTABLISHED')
                                      else 'UNRESOLVED'),
            'opposite_role_retest_count': int(observations.get('opposite_role_retest_count') or 0),
            'formation_facts': formation_facts,
            'formation_confirmed_departures': len(departed),
            'formation_wick_reclaims': len(wicked),
            'body_inflection_count': sum(int(f.get('body_inflection_count') or 0) for f in formation_facts),
            'zigzag_confirmed_origin_count': sum(bool(r.get('zigzag_locked')) for r in refs),
            'formation_wick_and_departure': len(rejected_departures),
            'formation_supported': formation_supported,
            'distinct_structural_episodes': independent,
            'raw_pivot_anchor_count': raw_pivot_refs,
            'cluster_facts': item.cluster_facts,
            'macro_structure_range': {
                'low': item.cluster_facts.get('macro_structure_low', item.core_low),
                'high': item.cluster_facts.get('macro_structure_high', item.core_high),
                'meaning': 'HISTORICAL_BODY_ORIGIN_ENVELOPE_NOT_ENTRY_ZONE',
            },
            'core_reaction_zone': {'low': item.core_low, 'high': item.core_high},
            'wick_extremes': {'low': item.extreme_low, 'high': item.extreme_high,
                              'meaning': 'RISK_AND_LIFECYCLE_NOT_ENTRY_CORE'},
            'core_low': item.core_low, 'core_high': item.core_high,
            'extreme_low': item.extreme_low, 'extreme_high': item.extreme_high,
            'center': center, 'zone_low': lo, 'zone_high': hi,
            'core_width_atr': (item.core_high - item.core_low) / atr_value,
            'core_has_observed_width': item.core_high > item.core_low,
            'entry_geometry_precise': precise_entry_geometry,
            'entry_geometry_reason': ('OBSERVED_CORE_WITHIN_FORMATION_ATR' if precise_entry_geometry else
                                      'NO_BODY_WIDTH' if core_width <= 0 else
                                      'MACRO_TOO_WIDE_FOR_ENTRY'),
            'core_width_source_atr': core_width / historical_scale if historical_scale > 0 else None,
            'formation_atr_for_cluster': historical_scale if historical_scale > 0 else None,
            'core_geometry_type': 'OBSERVED_BODY_BAND' if item.core_high > item.core_low else 'SINGLE_BODY_EDGE',
            'full_wick_width_atr': (hi - lo) / atr_value,
            'wick_extreme_is_invalidation_reference_not_entry_core': True,
            'tradable_core_low': item.core_low, 'tradable_core_high': item.core_high,
            'distance_atr': abs(center - current_price) / atr_value,
            'references': all_refs, 'methods': methods, 'timeframes': timeframes,
            'sources': sorted({str(r.get('source')) for r in all_refs}),
            'evidence_keys': sorted(keys), 'independence_keys': sorted(uniq),
            'evidence_count': len(keys), 'independent_evidence_count': len(uniq),
            'method_count': len(methods), 'timeframe_count': len(timeframes),
            'reaction_anchor_count': len(refs),
            'reaction_anchor_prominence_max': max_prom,
            'reaction_anchor_prominence_median': float(np.median([float(x.get('prominence_atr') or 0) for x in refs])),
            'reaction_anchor_support_count': support_anchor,
            'reaction_anchor_resistance_count': resistance_anchor,
            'htf_reference_count': sum(str(r.get('timeframe')) in ('1D', '1W') for r in refs),
            'non_reaction_confluence_count': len(others),
            'multi_timeframe_same_method': len(tf_price) > 1,
            'multi_anchor_fibonacci_confluence': len({r.get('anchor') for r in others if r.get('method') == 'FIBONACCI'}) > 1,
            'multi_timeframe_ema_confluence': len({r.get('timeframe') for r in others if r.get('method') == 'DYNAMIC_EMA'}) > 1,
            'projection_only': False, 'contains_projection': False,
            'interaction_timeframe': observation_tf,
            'touch_count': observations['touch_count'], 'last_touch_at': observations.get('last_interaction_at'),
            'interaction_counts': observations.get('interaction_counts', {}), 'interactions': interactions,
            'interaction_completed_episodes': observations.get('completed_episodes', []),
            'interaction_completed_episode_count': int(observations.get('completed_episode_count') or 0),
            'interaction_right_censored_count': int(observations.get('right_censored_episode_count') or 0),
            'interaction_defended_close_count': observed_defenses,
            'interaction_closed_break_count': int(observations.get('post_touch_closed_break_count') or 0),
            'median_favorable_price_after_touch': observations.get('median_favorable_price_after_touch'),
            'median_adverse_price_after_touch': observations.get('median_adverse_price_after_touch'),
            # These legacy numeric fields are intentionally *unknown*. A close
            # defended at contact is not a calibrated meaningful reaction.
            'meaningful_reaction_count': None, 'reaction_rate': None, 'median_reaction_atr': None,
            'support_reaction_count': observed_defenses if item.role == 'SUPPORT' else 0,
            'resistance_reaction_count': observed_defenses if item.role == 'RESISTANCE' else 0,
            'entry_role': item.role, 'opposite_role': 'RESISTANCE' if item.role == 'SUPPORT' else 'SUPPORT',
            'entry_role_anchor_count': len(refs), 'opposite_role_anchor_count': 0,
            'entry_role_reaction_count': observed_defenses, 'opposite_role_reaction_count': 0,
            'entry_role_structural_anchor_present': True, 'entry_role_anchor_not_opposed': True,
            'entry_role_proven': bool(eligible and formation_supported), 'entry_role_confirmation_required': not passive,
            'entry_role_evidence_available': True,
            'role_reversal_observed': bool(observations.get('role_reversal_observed')), # factual retest+hold, not automatic trade admission
            'role_reversal_candidate_facts': int(observations.get('opposite_role_retest_count') or 0),
            'historical_validated': validated,
            'historical_validated_semantics': 'INDEPENDENT_COMPLETED_TOUCH_CLOSED_DEFENDED_AT_TOUCH_NOT_NEXT_TOUCH_SUCCESS',
            'reaction_quality': 'OBSERVED_DEFENSE_CLOSE' if validated else 'UNVERIFIED_AFTER_FORMATION',
            'zone_kind': 'CONFIRMED_STRUCTURE', 'grade': grade,
            'structural_significance': significant,
            'significance_evidence': [
                'LOCKED_ZIGZAG_REVERSAL_CONFIRMED',
                'CONFIRMED_PRICE_ORIGIN', f'MAX_TIMEFRAME:{max_tf}',
                f'DISTINCT_TURN_EPISODES:{independent}', f'FORMED_AND_DEPARTED:{len(departed)}',
                f'WICK_RECLAIM_AND_DEPARTURE:{len(rejected_departures)}',
                f'ROLE_STATUS:{status}',
            ],
            'significance_is_probability': False,
            'entry_eligible': eligible,
            'passive_eligible': passive,
            'target_eligible': bool(role_eligible),
            'target_tier': 'STRATEGIC' if significant == 'MAJOR' else 'TACTICAL' if significant == 'INTERMEDIATE' else 'REFERENCE',
            'hard_obstacle': bool(significant == 'MAJOR' and eligible),
            'priority_score': float({'PRIMARY': 3, 'STRONG': 2, 'NORMAL': 1}[grade]),
            'priority_score_semantics': 'DISTINCT_ORIGIN_EPISODES_AND_FORMATION_ONLY_NOT_CALIBRATED',
            'fresh': observations['touch_count'] == 0, 'overtested': False,
        }
        zones.append(zone)
    zones.sort(key=lambda z: (-z['priority_score'], z['distance_atr'], z['zone_id']))
    supports = sorted([z for z in zones if z['side'] == 'SUPPORT'], key=lambda z: z['distance_atr'])
    resistances = sorted([z for z in zones if z['side'] == 'RESISTANCE'], key=lambda z: z['distance_atr'])
    entry_supports = [z for z in supports if z['entry_eligible']]
    entry_resistances = [z for z in resistances if z['entry_eligible']]
    target_supports = [z for z in supports if z['target_eligible']]
    target_resistances = [z for z in resistances if z['target_eligible']]
    near_sup = min((z['distance_atr'] for z in target_supports if z['historical_validated']), default=None)
    near_res = min((z['distance_atr'] for z in target_resistances if z['historical_validated']), default=None)
    state = {
        'structure_vacuum_above': near_res is None or near_res > config.historical_nearby_limit_atr,
        'structure_vacuum_below': near_sup is None or near_sup > config.historical_nearby_limit_atr,
        'nearest_historical_support_distance_atr': near_sup,
        'nearest_historical_resistance_distance_atr': near_res,
        'price_discovery_above': not target_resistances,
        'price_discovery_below': not target_supports,
        'historical_nearby_limit_atr': config.historical_nearby_limit_atr,
    }
    ai_context = {
        'contract': 'CAUSAL_ZIGZAG_BODY_WICK_S_R_V23_39', 'engine_version': SR_ENGINE_VERSION,
        'price': current_price, 'atr': atr_value,
        'strength_is_probability': False, 'priority_score_is_probability': False,
        'historical_interactions_are_predictive': False,
        'evaluation_method': 'EXTERNAL_RAW_FORWARD_CANDLE_PATH_AUDIT',
        'market_state': state,
        'nearest_supports': supports[:config.max_zones_per_side_for_ai],
        'nearest_resistances': resistances[:config.max_zones_per_side_for_ai],
    }
    return {
        'engine_version': SR_ENGINE_VERSION, 'current_price': current_price, 'current_atr': atr_value,
        'zones': zones, 'supports': supports, 'resistances': resistances,
        'entry_supports': entry_supports, 'entry_resistances': entry_resistances,
        'target_supports': target_supports, 'target_resistances': target_resistances,
        'market_state': state, 'ai_context': ai_context,
        'history_bars': {'4H': len(h4), '1D': len(daily), '1W': len(weekly)},
    }
