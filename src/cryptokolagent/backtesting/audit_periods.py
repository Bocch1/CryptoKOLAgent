"""Calendar and rolling summaries of a continuous replay account."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from datetime import datetime, timedelta

from cryptokolagent.backtesting.policy_replay import trade_metrics


TICK = timedelta(milliseconds=1)


def _shift_months(at: datetime, months: int) -> datetime:
    year, month = divmod(at.year * 12 + at.month - 1 + months, 12)
    return at.replace(year=year, month=month + 1)


def period_bounds(start: datetime, end: datetime) -> dict[str, list[tuple[datetime, datetime, bool]]]:
    """Include every calendar period and all complete month-aligned rolling years."""
    first_month = start.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    start_months = {
        "calendar_years": (first_month.replace(month=1), 12),
        "calendar_quarters": (first_month.replace(month=1 + 3 * ((first_month.month - 1) // 3)), 3),
    }
    periods: dict[str, list] = {}
    for name, (cursor, length) in start_months.items():
        spans = []
        while cursor <= end:
            following = _shift_months(cursor, length)
            natural_end = following - TICK
            spans.append((max(cursor, start), min(natural_end, end), cursor < start or natural_end > end))
            cursor = following
        periods[name] = spans

    cursor = first_month if first_month == start else _shift_months(first_month, 1)
    rolling = []
    while (natural_end := _shift_months(cursor, 12) - TICK) <= end:
        rolling.append((cursor, natural_end, False))
        cursor = _shift_months(cursor, 1)
    periods["rolling_12_months"] = rolling
    return periods


def audit_ledger_periods(
    equity_trace: list[tuple[datetime, float]],
    trades: list[dict],
    start: datetime,
    end: datetime,
    initial_equity: float,
    *,
    trade_summary: Callable[[list[dict]], dict] = trade_metrics,
) -> dict:
    """Measure in-period equity and attribute completed trades by exit time."""
    timestamps = [at for at, _ in equity_trace]
    equity = [value for _, value in equity_trace]
    by_exit = sorted(trades, key=lambda trade: trade["exited_at"])
    exits = [datetime.fromisoformat(trade["exited_at"]) for trade in by_exit]
    output = {}
    for group, spans in period_bounds(start, end).items():
        rows = []
        for begins, through, partial in spans:
            left, right = bisect_left(timestamps, begins), bisect_right(timestamps, through)
            opening = equity[left - 1] if left else initial_equity
            closing = equity[right - 1] if right else initial_equity
            peak = opening
            drawdown = 0.0
            for value in equity[left:right]:
                peak = max(peak, value)
                if peak > 0:
                    drawdown = max(drawdown, 1 - value / peak)
            first_exit = bisect_left(exits, begins)
            last_exit = bisect_right(exits, through)
            completed = by_exit[first_exit:last_exit]
            rows.append({
                "from": begins.isoformat(),
                "through": through.isoformat(),
                "partial": partial,
                "opening_equity": opening,
                "closing_equity": closing,
                "simple_return_pct_initial_capital": 100 * (closing - opening) / initial_equity,
                "window_return_pct": 100 * (closing - opening) / opening if opening > 0 else None,
                "max_drawdown_pct": 100 * drawdown,
                "carried_in_trade_exits": sum(datetime.fromisoformat(t["entered_at"]) < begins for t in completed),
                **trade_summary(completed),
            })
        output[group] = rows
    return output
