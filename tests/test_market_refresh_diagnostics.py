"""Regression tests for safe provider failure diagnostics."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys
import types

import pandas as pd
import pytest


SOURCE = Path(__file__).resolve().parents[1] / "web" / "market_refresh.py"


def module():
    name = "_market_refresh_diagnostic_under_test"
    spec = importlib.util.spec_from_file_location(name, SOURCE)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


@pytest.mark.parametrize("raw,code", [
    ("HTTP Error 451: Unavailable For Legal Reasons", "HTTP_451"),
    ("HTTP Error 403: Forbidden", "HTTP_403"),
    ("HTTP Error 429: Too Many Requests", "HTTP_429"),
    ("<urlopen error [Errno 11001] getaddrinfo failed>", "DNS_FAILURE"),
    ("<urlopen error timed out>", "NETWORK_TIMEOUT"),
    ("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed", "TLS_FAILURE"),
    ("Binance API error -1121: Invalid symbol.", "BINANCE_API_NEG_1121"),
    ("Failed to fetch URL https://secret.example/?token=SENSITIVE", "PROVIDER_ERROR"),
])
def test_sanitized_failure_classifications(raw, code):
    diagnostic = module()._describe_failure(raw)
    assert diagnostic["code"] == code
    assert "token=" not in diagnostic["message"]
    assert "secret.example" not in diagnostic["message"]


def test_no_new_bars_distinct_from_http_failure():
    obj = module()
    assert obj._nonready_detail(integrity="OK", stale=True, error="", updated=False)["code"] == "NO_NEW_BARS"
    assert obj._nonready_detail(integrity="OK", stale=True, error="HTTP Error 451", updated=False)["code"] == "HTTP_451"
    assert obj._nonready_detail(integrity="CANDLE_GAPS", stale=True, error="", updated=False)["code"] == "CANDLE_GAPS"


def test_store_captured_network_error_reaches_refresh_without_ready(monkeypatch):
    setting = types.ModuleType("config.settings")
    setting.settings = SimpleNamespace(DATA_UPDATE_ENABLED=True)
    config = types.ModuleType("config")
    config.settings = setting
    monkeypatch.setitem(sys.modules, "config", config)
    monkeypatch.setitem(sys.modules, "config.settings", setting)
    obj = module()
    requested = []

    class Provider:
        market_type = "PERPETUAL"

    class Store:
        def normalize_symbol(self, symbol):
            return symbol.replace("USDT", "/USDT")

        def update(self, symbol, timeframe, provider, market_type, *, as_of):
            requested.append(timeframe)
            step = timedelta(hours=4) if timeframe == "4h" else timedelta(days=1)
            start = datetime.now(timezone.utc) - step * 3
            start = start.replace(minute=0, second=0, microsecond=0)
            bars = []
            for i in range(2):
                opened = start + step * i
                bars.append({
                    "datetime": opened.replace(tzinfo=None),
                    "close_time": (opened + step - timedelta(milliseconds=1)).replace(tzinfo=None),
                    "open": 100, "high": 102, "low": 99, "close": 101, "volume": 10,
                })
            return SimpleNamespace(
                frame=pd.DataFrame(bars), updated=False,
                window=SimpleNamespace(is_stale=True, error="HTTP Error 451: unavailable", source="LOCAL_CACHE",
                                       last_closed_bar_time=str(bars[-1]["close_time"])),
            )

    report = obj.refresh_market_cache("BTCUSDT", "PERPETUAL", "SWING", store=Store(), provider=Provider())
    assert report["status"] == "NOT_READY"
    assert [report["windows"][tf]["diagnostic"]["code"] for tf in ("4h", "1d")] == ["HTTP_451", "HTTP_451"]
    assert report["warnings"] == ["4h: HTTP_451", "1d: HTTP_451"]
    assert all(x["updated"] is False for x in report["windows"].values())
    assert requested == ["4h"]


def test_current_ready_path_does_not_change_readiness_rules():
    obj = module()
    assert obj._nonready_detail(integrity="OK", stale=False, error="", updated=True)["code"] == "DATA_NOT_READY"
    assert obj._describe_failure("https://example.test/secret?key=abc")["code"] == "PROVIDER_ERROR"
