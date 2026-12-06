"""Isolated paper strategy registry; does not modify host CryptoKOLAgent registry."""
from .structure_flip_core import Complementary1DFlipV34
from .structure_flip import Complementary1DFlipV35
_METHODS = {
    'COMPLEMENTARY_1D_FLIP_V34': Complementary1DFlipV34,
    'COMPLEMENTARY_1D_FLIP_V35': Complementary1DFlipV35,
}
def available_swing_methods():
    return tuple(sorted(_METHODS))
def build_swing_method(name, **options):
    return _METHODS[str(name).upper()](**options)
def register_swing_method(name, factory):
    key=str(name).upper()
    if key in _METHODS or not key: raise ValueError('DUPLICATE_OR_EMPTY_METHOD')
    _METHODS[key]=factory
