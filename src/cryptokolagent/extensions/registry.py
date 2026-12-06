"""Manifest-only discovery with explicit opt-in and lazy factory imports."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

from .contracts import ExtensionManifest
from .contracts_v1_1 import require_supported_spi


class ExtensionRegistry:
    def __init__(self):
        self._entries: dict[str, ExtensionManifest] = {}

    def register(self, manifest: ExtensionManifest) -> None:
        if manifest.extension_id in self._entries:
            raise ValueError(f"Duplicate extension ID: {manifest.extension_id}")
        self._entries[manifest.extension_id] = manifest

    @classmethod
    def discover(cls, directory: Path) -> "ExtensionRegistry":
        """Read only explicit JSON manifests. Never import a plugin on discovery."""
        registry = cls()
        if not directory.exists():
            return registry
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Unsafe extension manifest directory")
        for path in sorted(directory.glob('*.json')):
            if path.is_symlink() or not path.is_file():
                raise ValueError("Symlink or invalid extension manifest")
            if path.stat().st_size > 32000:
                raise ValueError("Extension manifest exceeds size limit")
            content = json.loads(path.read_text(encoding="utf-8"))
            registry.register(ExtensionManifest.parse(content))
        return registry

    def catalog(self, *, kind: str | None = None) -> tuple[dict[str, Any], ...]:
        return tuple(self._entries[key].public_dict()
                     for key in sorted(self._entries)
                     if kind is None or self._entries[key].kind == kind)

    def get(self, extension_id: str) -> ExtensionManifest:
        return self._entries[extension_id]

    def compatible(self, *, asset_class: str, instrument_type: str,
                   trading_style: str, kind: str = "strategy") -> tuple[ExtensionManifest, ...]:
        return tuple(manifest for manifest in self._entries.values()
                     if manifest.kind == kind and manifest.compatible(asset_class, instrument_type, trading_style))

    def instantiate(self, extension_id: str, *, explicitly_allowed: frozenset[str]) -> Any:
        """Run trusted, locally installed Python only after explicit activation.

        A manifest by itself never grants execution, trading, or network access.
        """
        manifest = self.get(extension_id)
        require_supported_spi(manifest.api_version)
        if not manifest.enabled or extension_id not in explicitly_allowed:
            raise PermissionError("Extension is not explicitly enabled and allowed")
        if manifest.entrypoint is None:
            raise ValueError("Extension has no executable factory")
        module_name, symbol = manifest.entrypoint.split(':', 1)
        module = importlib.import_module(module_name)
        factory = getattr(module, symbol)
        if not callable(factory):
            raise TypeError("Extension entrypoint is not a callable factory")
        return factory()
