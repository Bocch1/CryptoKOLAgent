"""Safety and interface contracts for the read-only dark dashboard."""
from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "web" / "dashboard.html"


class ElementIndex(HTMLParser):
    """Capture element ids and selected accessibility attributes."""

    def __init__(self) -> None:
        super().__init__()
        self.elements: dict[str, dict[str, str]] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"):
            self.elements[values["id"]] = {"tag": tag, **values}


def test_dark_theme_and_responsive_layout() -> None:
    text = HTML.read_text(encoding="utf-8")
    assert "--page:#0d0d0d" in text
    assert "--surface:#171717" in text
    assert "@media (max-width:480px)" in text
    assert "prefers-reduced-motion:reduce" in text
    assert "https://" not in text
    assert "<script src=" not in text


def test_language_dropdown_supports_three_locales_and_preserves_result() -> None:
    text = HTML.read_text(encoding="utf-8")
    idx = ElementIndex()
    idx.feed(text)
    assert idx.elements["locale-select"]["tag"] == "select"
    assert 'value="en-US" selected' in text
    assert 'value="zh-CN"' in text
    assert 'value="ja-JP"' in text
    assert "if (lastResponse) renderResponse(lastResponse)" in text
    assert "localStorage.setItem(localeKey, locale)" in text
    assert "el('locale-select').addEventListener('change'" in text
    assert "localizeStatic();" in text


def test_authoritative_api_and_refresh_contract_unchanged() -> None:
    text = HTML.read_text(encoding="utf-8")
    assert "fetch('/api/v1/recommendations'" in text
    assert "fetch('/health'" in text
    assert "refresh_data:el('refresh').checked" in text
    assert "response.json()" in text
    assert "data.reason_codes" in text
    assert "/api/v1/orders" not in text
    assert "place_order(" not in text
    assert "calculate_rr(" not in text


def test_safe_rendering_and_visible_data_tabs() -> None:
    text = HTML.read_text(encoding="utf-8")
    idx = ElementIndex()
    idx.feed(text)
    for key in ("panel-summary", "panel-windows", "panel-raw", "plan", "warnings"):
        assert key in idx.elements
    assert idx.elements["tab-raw"]["role"] == "tab"
    assert idx.elements["panel-raw"]["role"] == "tabpanel"
    assert "textContent" in text
    assert "replaceChildren" in text
    assert "innerHTML" not in text
    assert "document.write" not in text


def test_route_is_still_a_read_only_extension() -> None:
    from web.dashboard import create_app

    app = create_app()
    paths = {route.path for route in app.routes}
    assert {"/health", "/dashboard", "/api/v1/recommendations", "/openapi.json"} <= paths
    route = next(route for route in app.routes if route.path == "/dashboard")
    assert route.methods == {"GET"}
    response = route.endpoint()
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert b"#0d0d0d" in response.body
