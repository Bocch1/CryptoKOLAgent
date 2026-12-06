"""Static contract checks for the optional dashboard entrypoint."""
from __future__ import annotations

import ast
from pathlib import Path


def test_dashboard_has_no_secondary_recommendation_logic():
    root = Path(__file__).resolve().parents[1]
    text = (root / 'web' / 'dashboard.py').read_text(encoding='utf-8')
    code = ast.parse(text)
    assert any(isinstance(x, ast.FunctionDef) and x.name == 'create_app' for x in code.body)
    assert 'from web.api import create_app' in text
    forbidden = ['calculate_rr(', 'score_candidate(', 'place_order(', 'execute_order(']
    assert not any(x in text for x in forbidden)


def test_dashboard_uses_authoritative_endpoint_and_no_order_submission():
    root = Path(__file__).resolve().parents[1]
    text = (root / 'web' / 'dashboard.html').read_text(encoding='utf-8')
    assert "fetch('/api/v1/recommendations'" in text
    assert "fetch('/health'" in text
    assert 'textContent' in text
    assert "refresh_data:el('refresh').checked" in text
    assert 'en-US' in text and 'zh-CN' in text
    assert '/api/v1/orders' not in text


def test_dashboard_preserves_recommendation_api_routes():
    from web.dashboard import create_app
    app = create_app()
    paths = {route.path for route in app.routes}
    assert '/dashboard' in paths
    assert '/health' in paths
    assert '/api/v1/recommendations' in paths
    assert '/openapi.json' in paths


def test_dashboard_is_read_only_and_uses_no_store():
    from web.dashboard import create_app
    app = create_app()
    route = next(route for route in app.routes if route.path == '/dashboard')
    assert route.methods == {'GET'}
    response = route.endpoint()
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    assert b'/api/v1/recommendations' in response.body
