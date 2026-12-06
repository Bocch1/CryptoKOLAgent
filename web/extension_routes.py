"""Generic read-only extension catalog route, registered once for all plugin kinds."""
from __future__ import annotations
from pathlib import Path


def install_extension_routes(app):
    from fastapi.responses import JSONResponse
    from cryptokolagent.application.extension_catalog import list_extensions

    def get_extensions():
        # Resolve checkout from this project module, never client-controlled paths.
        repository = Path(__file__).resolve().parents[1]
        catalog = list_extensions(repository)
        return JSONResponse(catalog, headers={"Cache-Control": "no-store"})

    # Do not use include_router: legacy Dashboard enumerates route.path.
    app.add_api_route("/api/v1/extensions", get_extensions, methods=["GET"], tags=["extensions"])
    return app
