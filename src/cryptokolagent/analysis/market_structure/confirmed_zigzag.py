"""Causal, locked ZigZag structure selection inspired by TradingView's published method.

Only confirmed wick pivots are inputs.  The current extreme remains pending
until an opposite, *confirmed* pivot exceeds the deviation threshold. Once
locked, a pivot is immutable; its public `known_at` is the opposite pivot's
confirmation bar (not the historical location of the ZigZag vertex).

This is an original Python implementation of the published algorithmic idea,
not a port/copy of a TradingView Pine script. Percentages are research settings,
not empirically calibrated predictive cutoffs.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def lock_confirmed_swings(
    pivots: Sequence[Mapping[str, Any]], *, reversal_pct: float,
    max_points: int | None = None,
) -> list[dict[str, Any]]:
    if not 0 < reversal_pct < 1:
        raise ValueError('reversal_pct must lie between 0 and 1')
    ordered = sorted((dict(p) for p in pivots),
                     key=lambda p: (int(p['known_at_index']), int(p['index']),
                                    0 if p['kind'] == 'HIGH' else 1))
    pending: dict[str, Any] | None = None
    locked: list[dict[str, Any]] = []
    for point in ordered:
        kind = str(point.get('kind') or '')
        price = float(point.get('price') or 0)
        if kind not in ('HIGH', 'LOW') or price <= 0:
            continue
        if pending is None:
            pending = point
            continue
        if kind == pending['kind']:
            better = price > float(pending['price']) if kind == 'HIGH' else price < float(pending['price'])
            if better:
                pending = point
            continue
        # A single wide candle may be both HIGH and LOW, but the intrabar
        # order of those extremes is unknowable. Never lock a swing from
        # opposing pivot tags on that same candle.
        if int(point['index']) <= int(pending['index']):
            continue
        last_price = float(pending['price'])
        move = (last_price - price) / last_price if pending['kind'] == 'HIGH' else (price - last_price) / last_price
        if move < reversal_pct:
            continue
        # A now-confirmed opposite turning point fixes the preceding extreme.
        # The origin can NEVER appear as tradable during the earlier leg.
        anchor = dict(pending)
        anchor['pivot_known_at_index'] = int(anchor['known_at_index'])
        anchor['pivot_known_time'] = str(anchor.get('known_time') or '')
        anchor['known_at_index'] = int(point['known_at_index'])
        anchor['known_time'] = str(point.get('known_time') or '')
        anchor['zigzag_reversal_pct'] = float(reversal_pct)
        anchor['zigzag_confirmed_move_pct'] = float(move)
        anchor['zigzag_confirming_kind'] = kind
        anchor['zigzag_confirmation_index'] = int(point['known_at_index'])
        anchor['zigzag_locked'] = True
        locked.append(anchor)
        pending = point
    return locked[-max_points:] if max_points is not None and max_points > 0 else locked
