from datetime import datetime, timezone

import pytest

from cryptokolagent.backtesting.audit_periods import audit_ledger_periods, period_bounds


def _utc(value):
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


def test_calendar_edges_and_rolling_month_starts_cover_available_history():
    start, end = _utc("2020-02-02"), _utc("2021-06-30T23:59:59.999")
    periods = period_bounds(start, end)
    assert [row[2] for row in periods["calendar_years"]] == [True, True]
    assert len(periods["calendar_quarters"]) == 6
    assert periods["calendar_quarters"][0][0] == start
    assert periods["calendar_quarters"][-1][1] == end
    assert [row[0].month for row in periods["rolling_12_months"]] == [3, 4, 5, 6, 7]
    assert periods["rolling_12_months"][-1][1] == end


def test_calendar_uses_carried_equity_and_attributes_trade_to_exit():
    trace = [
        (_utc("2020-12-31T23:59:59.999"), 12_000),
        (_utc("2021-01-01T03:59:59.999"), 11_000),
        (_utc("2021-01-01T07:59:59.999"), 11_500),
    ]
    trades = [{
        "pnl": 1_500, "net_r": 5, "fees": 0, "modeled_funding": 0,
        "entered_at": "2020-12-31T00:00:00+00:00", "exited_at": "2021-01-01T07:59:59.999+00:00",
    }]
    periods = audit_ledger_periods(trace, trades, _utc("2020-12-31"), trace[-1][0], 10_000)
    old, new = periods["calendar_years"]
    assert old["completed_trades"] == 0 and old["profit_factor"] is None
    assert old["simple_return_pct_initial_capital"] == 20
    assert new["completed_trades"] == 1 and new["carried_in_trade_exits"] == 1
    assert new["opening_equity"] == 12_000 and new["closing_equity"] == 11_500
    assert new["simple_return_pct_initial_capital"] == -5
    assert new["max_drawdown_pct"] == pytest.approx(100 * (1 - 11 / 12))
