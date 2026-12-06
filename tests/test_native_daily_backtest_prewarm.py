"""Offline/cross-platform unit tests for v23.52 backtest daily prewarm.

Extract standalone helper with AST: importing backtest_swing.py would require the
full production engine, network/provider settings and optional research deps.
"""
import ast
from typing import Any
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SOURCE = Path(__file__).resolve().parents[1] / "scripts" / "backtest_swing.py"


def helper_env():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
                n.name in {"_time", "_native_btc_daily_snapshot", "_swing_diagnostic_count"}]
    env = {"Any": Any, "pd": pd, "RuntimeError": RuntimeError, "int": int,
           "max": max, "bool": bool, "NATIVE_BTC_DAILY_HISTORY_START": pd.Timestamp("2020-01-01")}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"), env)
    return env


def helper():
    return helper_env()["_native_btc_daily_snapshot"]


def make_daily(end="2025-01-10"):
    days = pd.date_range("2020-01-01", end, freq="D")
    prices = 100 + np.arange(len(days)) * 0.1
    return pd.DataFrame({
        "datetime": days, "close_time": days + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1),
        "open": prices, "high": prices + 2, "low": prices - 2, "close": prices + 0.5
    })


def test_first_snapshot_includes_2020_history_not_future_or_current_unclosed_bar():
    src = make_daily()
    decision = pd.Timestamp("2025-01-01 03:59:59.999")
    out = helper()(src, decision_time=decision, snapshot_bars=120, first_snapshot=True)
    assert out.iloc[0].datetime == pd.Timestamp("2020-01-01")
    assert len(out) > 1800
    assert out.iloc[-1].datetime == pd.Timestamp("2024-12-31")
    assert (out.close_time <= decision).all()
    assert len(src) > len(out)


def test_next_snapshot_is_bounded_and_has_overlap():
    src = make_daily()
    decision = pd.Timestamp("2025-01-03 07:59:59.999")
    out = helper()(src, decision_time=decision, snapshot_bars=120, first_snapshot=False)
    assert len(out) == 120
    assert out.iloc[-1].datetime == pd.Timestamp("2025-01-02")
    assert out.iloc[0].datetime > pd.Timestamp("2020-01-01")


def test_2020_origin_is_required_for_first_snapshot():
    src = make_daily().iloc[1:].reset_index(drop=True)
    with pytest.raises(RuntimeError, match="NATIVE_1D_BTC_2020_PREWARM_REQUIRED"):
        helper()(src, decision_time=pd.Timestamp("2025-01-04"), snapshot_bars=120,
                 first_snapshot=True)


def test_gap_in_prewarm_rejected():
    src = make_daily().drop(index=400).reset_index(drop=True)
    with pytest.raises(RuntimeError, match="NATIVE_1D_HISTORY_GAP"):
        helper()(src, decision_time=pd.Timestamp("2025-01-04"), snapshot_bars=120,
                 first_snapshot=True)


def test_future_only_data_rejected():
    src = make_daily()
    with pytest.raises(RuntimeError, match="NATIVE_1D_NO_CLOSED_DAILY_CANDLES"):
        helper()(src, decision_time=pd.Timestamp("2019-12-01"), snapshot_bars=120,
                 first_snapshot=True)


def test_native_tape_incremental_matches_single_feed():
    from cryptokolagent.analysis.market_structure.daily_candidate import NativeDailyZoneTape
    src = make_daily()
    first_decision = pd.Timestamp("2025-01-01 03:59:59.999")
    second_decision = pd.Timestamp("2025-01-03 07:59:59.999")
    prewarm = helper()(src, decision_time=first_decision, snapshot_bars=120, first_snapshot=True)
    overlap = helper()(src, decision_time=second_decision, snapshot_bars=120, first_snapshot=False)
    incremental = NativeDailyZoneTape()
    incremental.append(prewarm, through=first_decision)
    assert incremental.first_close.date() == pd.Timestamp("2020-01-01").date()
    incremental.append(overlap, through=second_decision)
    reference = NativeDailyZoneTape()
    reference.append(src, through=second_decision)
    assert incremental.pure.events == reference.pure.events
    assert incremental.lookback.events == reference.lookback.events
    assert incremental.last_close == reference.last_close


def test_backtest_diag_is_fail_closed_and_does_not_silence_string():
    func = helper_env()["_swing_diagnostic_count"]
    assert func("input_valid", 1) == 1
    assert func("candidates_created", 0) == 0
    with pytest.raises(RuntimeError, match="NATIVE_1D_BTC_2020_PREWARM_REQUIRED"):
        func("native_1d_data_error", "NATIVE_1D_BTC_2020_PREWARM_REQUIRED")
    with pytest.raises(RuntimeError, match="非负整数"):
        func("input_valid", -1)
    with pytest.raises(RuntimeError, match="非负整数"):
        func("input_valid", 0.5)
