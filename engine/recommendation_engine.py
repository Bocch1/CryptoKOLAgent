"""Compatibility alias. Authoritative implementation: cryptokolagent.application.recommendation_service."""
from importlib import import_module as _import_module
from pathlib import Path as _Path
import sys as _sys

_project_root = _Path(__file__).resolve().parents[1]
_src_root = str(_project_root / "src")
if _src_root not in _sys.path:
    _sys.path.insert(0, _src_root)
_sys.modules[__name__] = _import_module("cryptokolagent.application.recommendation_service")
