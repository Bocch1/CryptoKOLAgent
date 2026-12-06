"""Compatibility import for cryptokolagent.strategies.swing.execution_evaluator."""
from importlib import import_module as _import_module
from pathlib import Path as _Path
import sys as _sys
_root = _Path(__file__).resolve().parents[2]
_src = str(_root / "src")
if _src not in _sys.path:
    _sys.path.insert(0, _src)
_sys.modules[__name__] = _import_module("cryptokolagent.strategies.swing.execution_evaluator")
