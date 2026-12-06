"""CryptoKOLAgent v23.48 — 1D structural geometry and equity-risk sizing.

A standalone integration component, NOT a replacement for the native Pure /
Lookback event generators. Only feed an origin candle already selected by the
native algorithm. Use a validated structural extreme rather than assuming the
origin candle's wick alone defines a multi-candle support/resistance envelope.

This module does not modify your existing project files or mark zones as active.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
from typing import Literal

D = Decimal
Side = Literal['LONG', 'SHORT']


def _d(x: Decimal | str | int | float) -> Decimal:
    v = D(str(x))
    if not v.is_finite():
        raise ValueError('non-finite numeric value')
    return v


@dataclass(frozen=True)
class Candle:
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal

    @classmethod
    def from_ohlc(cls, open: object, high: object, low: object, close: object) -> 'Candle':
        c = cls(*map(_d, (open, high, low, close)))
        if c.low <= 0 or c.low > min(c.open, c.close) or max(c.open, c.close) > c.high:
            raise ValueError('invalid OHLC candle')
        return c


@dataclass(frozen=True)
class ZoneGeometry:
    core_low: Decimal
    core_high: Decimal
    full_low: Decimal
    full_high: Decimal

    def __post_init__(self) -> None:
        if not (0 < self.full_low <= self.core_low <= self.core_high <= self.full_high):
            raise ValueError('core zone must lie within full-candle envelope')


def zone_geometry(origin: Candle) -> ZoneGeometry:
    """Preserve BODY core and expose original-candle wick envelope."""
    return ZoneGeometry(min(origin.open, origin.close),
                        max(origin.open, origin.close), origin.low, origin.high)


@dataclass(frozen=True)
class StopPlacement:
    side: Side
    structural_boundary: Decimal
    buffer_price: Decimal
    stop: Decimal


def structural_stop(side: Side, geometry: ZoneGeometry, *,
                    structure_low: object | None = None,
                    structure_high: object | None = None,
                    buffer_price: object = '0') -> StopPlacement:
    """Use full structure extremes if validated by upstream zone research.

    For LONG the stop is strictly below the relevant wick low; for SHORT it is
    strictly above the relevant wick high. Requires a strictly positive buffer.
    Do not infer a universal buffer or structure from a source candle alone.
    """
    buffer = _d(buffer_price)
    if buffer <= 0:
        raise ValueError('positive structural buffer is required')
    if side == 'LONG':
        boundary = geometry.full_low if structure_low is None else min(geometry.full_low, _d(structure_low))
        sl = boundary - buffer
        if sl <= 0:
            raise ValueError('stop must be positive')
    elif side == 'SHORT':
        boundary = geometry.full_high if structure_high is None else max(geometry.full_high, _d(structure_high))
        sl = boundary + buffer
    else:
        raise ValueError('side must be LONG or SHORT')
    return StopPlacement(side, boundary, buffer, sl)


@dataclass(frozen=True)
class PositionSizing:
    side: Side
    equity: Decimal
    risk_fraction: Decimal
    risk_budget: Decimal
    entry: Decimal
    stop: Decimal
    stop_distance_fraction: Decimal
    units: Decimal
    notional: Decimal
    leverage: Decimal
    margin: Decimal
    expected_stop_loss_including_estimated_costs: Decimal


def size_at_fixed_equity_risk(*, side: Side, equity: object,
                              entry: object, stop: object, leverage: object | None = None,
                              risk_fraction: object = '0.03',
                              estimated_round_trip_cost_fraction: object = '0',
                              max_leverage: object | None = None) -> PositionSizing:
    """Risk-based position sizing for a linear USDT-margined instrument.

    The 3% risk budget is an ACCOUNT EQUITY loss, not a 3% price stop distance.
    Including estimated total fees/slippage in 'cost_fraction' reduces notional.
    Funding, nonlinear contracts, partial fills, stop gaps and liquidation are
    outside this model; realized loss may exceed the target risk budget.
    """
    equity, entry, stop, fraction, costs = map(
        _d, (equity, entry, stop, risk_fraction, estimated_round_trip_cost_fraction))
    if side not in ('LONG', 'SHORT'):
        raise ValueError('invalid side')
    if equity <= 0 or entry <= 0 or stop <= 0 or not (0 < fraction < 1) or costs < 0:
        raise ValueError('invalid sizing parameters')
    if side == 'LONG' and not stop < entry:
        raise ValueError('long SL must be below entry')
    if side == 'SHORT' and not stop > entry:
        raise ValueError('short SL must be above entry')
    dist = abs(entry - stop) / entry
    budget = equity * fraction
    notional = budget / (dist + costs)
    units = notional / entry
    # Use the lowest whole-number leverage that fully funds notional, unless specified.
    required_leverage = max(D(1), (notional / equity).to_integral_value(rounding=ROUND_CEILING))
    leverage = required_leverage if leverage is None else _d(leverage)
    if leverage < 1 or (max_leverage is not None and leverage > _d(max_leverage)):
        raise ValueError('invalid or excessive leverage')
    margin = notional / leverage
    if margin > equity:
        raise ValueError('insufficient equity for requested leverage; increase leverage within safe limits or reject')
    return PositionSizing(side, equity, fraction, budget, entry, stop, dist,
                          units, notional, leverage, margin, notional * (dist + costs))
