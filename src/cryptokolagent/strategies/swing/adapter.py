"""Explicit compatibility imports; current live entrypoints are unchanged."""
from importlib import import_module

LEGACY_MODULES = ('engine.evaluators.swing', 'engine.screeners.swing', 'engine.planners.swing')

def load_legacy_component(module_name: str):
    if module_name not in LEGACY_MODULES:
        raise ValueError("Module is not registered as a compatibility component")
    return import_module(module_name)
