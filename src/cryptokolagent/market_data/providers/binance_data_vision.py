"""Compatibility facade for the existing data.providers.binance_vision implementation.
This module does not own execution or alter legacy runtime behavior.
"""
from importlib import import_module as _import_module

_LEGACY_MODULE = "cryptokolagent.market_data.providers.binance_vision_archive"

def __getattr__(name: str):
    return getattr(_import_module(_LEGACY_MODULE), name)

def __dir__():
    return sorted(set(globals()) | set(dir(_import_module(_LEGACY_MODULE))))
