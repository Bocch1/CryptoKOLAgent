"""Read-only catalog. Listing extensions never imports or executes plugin code."""
from pathlib import Path
from cryptokolagent.extensions.registry import ExtensionRegistry


def list_extensions(project_root: Path) -> dict:
    registry = ExtensionRegistry.discover(project_root / "configs" / "extensions")
    return {"schema": "cka.extension.catalog.v1", "extensions": list(registry.catalog()),
            "loaded_or_executed": False, "can_submit_orders": False}
