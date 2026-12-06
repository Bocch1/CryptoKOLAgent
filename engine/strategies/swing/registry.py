"""Swing method registry. Existing other trading modes remain unchanged.

Register future Swing methods here instead of appending trading rules to the
shared Evidence Scorer, old SR_INTERACTION Screener or historical simulator.
"""
from __future__ import annotations
from typing import Callable, Any

Factory = Callable[..., Any]
_FACTORIES: dict[str, Factory] = {}


def register_swing_method(name: str, factory: Factory) -> None:
    key = str(name).upper()
    if not key or key in _FACTORIES:
        raise ValueError(f'INVALID_OR_DUPLICATE_SWING_METHOD:{key}')
    _FACTORIES[key] = factory


def build_swing_method(name: str, **options: Any) -> Any:
    key = str(name).upper()
    if key not in _FACTORIES:
        raise ValueError(f'UNKNOWN_SWING_METHOD:{key}')
    return _FACTORIES[key](**options)


def available_swing_methods() -> tuple[str, ...]:
    return tuple(sorted(_FACTORIES))


from .native_1d_sr_passive_limit import Native1DSRPassiveLimit
register_swing_method('NATIVE_1D_SR_PASSIVE_LIMIT', Native1DSRPassiveLimit)

from .price_action import BTCPriceActionV23
register_swing_method('BTC_PRICE_ACTION_V23', BTCPriceActionV23)
