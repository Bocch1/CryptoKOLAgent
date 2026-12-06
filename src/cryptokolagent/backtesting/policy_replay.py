"""Closed-bar orchestration and consistent research reporting."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date, datetime, timezone
from math import fsum, sqrt
from statistics import stdev
from typing import TYPE_CHECKING

from cryptokolagent.domain.market_data import Candle
from cryptokolagent.domain.replay import Decision
from cryptokolagent.execution.paper_replay import COST_SCENARIOS, SPOT_COST_SCENARIOS, PaperAccount
from cryptokolagent.execution.spot_accumulation import SpotAccumulationAccount
from cryptokolagent.market_data.fear_greed import FearGreedSeries
from cryptokolagent.market_data.replay_source import CandleSeries
from cryptokolagent.market_data.spot_replay_source import SPOT_INTRAHOUR_TIMEFRAME
from cryptokolagent.strategies.swing.policy_timeline import PolicyTimeline

if TYPE_CHECKING:
    from cryptokolagent.strategies.replay_registry import ReplayStrategy

REPLAY_VERSION = "btc-4h-replay-v3"
SPOT_REPLAY_VERSION = "btc-spot-1h-replay-v2"
SPOT_INTRAHOUR_AUDIT_VERSION = "btc-spot-intrahour-audit-v1"
SPOT_ACCUMULATION_VERSION = "btc-spot-accumulation-v1"
PERPETUAL_HOURLY_AUDIT_VERSION = "btc-perpetual-1h-audit-v1"
TEST_FROM = datetime(2024, 1, 1, tzinfo=timezone.utc)
TRADE_FROM = datetime(2021, 1, 1, tzinfo=timezone.utc)
INITIAL_EQUITY = 10_000.0


def trade_metrics(trades: list[dict]) -> dict:
    wins = [trade["pnl"] for trade in trades if trade["pnl"] > 0]
    losses = [-trade["pnl"] for trade in trades if trade["pnl"] < 0]
    return {
        "completed_trades": len(trades),
        "win_rate_pct": 100 * len(wins) / len(trades) if trades else None,
        "profit_factor": fsum(wins) / fsum(losses) if losses else None,
        "total_net_r": fsum(trade["net_r"] for trade in trades),
        "realized_pnl": fsum(trade["pnl"] for trade in trades),
        "fees": fsum(trade["fees"] for trade in trades),
        "modeled_funding": fsum(trade["modeled_funding"] for trade in trades),
    }


def _risk_adjusted(daily_equity: dict[date, float]) -> dict:
    marks = (INITIAL_EQUITY, *daily_equity.values())
    returns = [after / before - 1 for before, after in zip(marks, marks[1:]) if before > 0]
    if len(returns) < 2:
        return {"daily_sharpe": None, "daily_sortino": None}
    mean = fsum(returns) / len(returns)
    deviation = stdev(returns)
    downside = sqrt(fsum(min(value, 0.0) ** 2 for value in returns) / len(returns))
    return {
        "daily_sharpe": sqrt(365) * mean / deviation if deviation else None,
        "daily_sortino": sqrt(365) * mean / downside if downside else None,
    }


def _annual_metrics(
    yearly_marks: dict[int, tuple[datetime, float]], ledger: list[dict], trade_from: datetime,
    *, accumulation: bool = False,
) -> list[dict]:
    by_year = defaultdict(list)
    ledger_date = "entered_at" if accumulation else "exited_at"
    for entry in ledger:
        by_year[int(entry[ledger_date][:4])].append(entry)
    years = []
    start_equity = INITIAL_EQUITY
    for year, (timestamp, ending_equity) in yearly_marks.items():
        entries = by_year[year]
        year_start = datetime(year, 1, 1, tzinfo=timezone.utc)
        full_year = (
            trade_from <= year_start
            and (timestamp.month, timestamp.day, timestamp.hour, timestamp.minute) == (12, 31, 23, 59)
        )
        years.append({
            "year": year,
            "partial": not full_year,
            **({
                "return_pct": 100 * (ending_equity / start_equity - 1),
                "purchases": len(entries),
                "cash_invested": fsum(row["cash_spent"] for row in entries),
            } if accumulation else {
                "simple_return_pct_initial_capital": 100 * (ending_equity - start_equity) / INITIAL_EQUITY,
                **trade_metrics(entries),
            }),
        })
        start_equity = ending_equity
    return years


def _replay_clock(h4: CandleSeries, execution: CandleSeries | None):
    if execution is None:
        for bar in h4.candles:
            yield bar, bar
        return
    signals = iter(h4.candles)
    signal = next(signals, None)
    for bar in execution.candles:
        if signal is not None and signal.close_time_utc < bar.close_time_utc:
            raise ValueError("A 4H close is missing from the separate execution series")
        if signal is not None and signal.close_time_utc == bar.close_time_utc:
            yield bar, signal
            signal = next(signals, None)
        else:
            yield bar, None
    if signal is not None:
        raise ValueError("The separate execution series does not cover the signal series")


def run_policy_replay(
    strategy: ReplayStrategy, h4: CandleSeries, d1: CandleSeries, dataset: dict, scenario: str,
    *, fear_greed: FearGreedSeries | None = None, trade_from: datetime = TRADE_FROM,
    execution: CandleSeries | None = None,
    equity_trace: list[tuple[datetime, float]] | None = None,
) -> dict:
    if strategy.needs_fear_greed != (fear_greed is not None):
        raise ValueError("The replay inputs do not match the strategy sentiment requirement")
    spot = strategy.market_type == "SPOT"
    accumulation = strategy.accumulate_spot
    if spot and execution is None:
        raise ValueError("Spot analysis requires a separate hourly execution series")
    if execution is not None and execution.timeframe != "1h" and (
        not spot or execution.timeframe != SPOT_INTRAHOUR_TIMEFRAME
    ):
        raise ValueError("Separate execution requires hourly data or reconciled spot quarters")
    perpetual_hourly = execution is not None and not spot
    version = REPLAY_VERSION
    if accumulation:
        if scenario != "base":
            raise ValueError("Spot accumulation supports only the gross base scenario")
        version = SPOT_ACCUMULATION_VERSION
    elif spot:
        version = SPOT_INTRAHOUR_AUDIT_VERSION if execution.timeframe == SPOT_INTRAHOUR_TIMEFRAME else SPOT_REPLAY_VERSION
    elif perpetual_hourly:
        version = PERPETUAL_HOURLY_AUDIT_VERSION
    if trade_from.tzinfo is None or trade_from > (execution or h4).candles[-1].close_time_utc:
        raise ValueError("Replay start is outside the available execution window")
    timeline = PolicyTimeline(
        strategy.factory(), d1.candles, sentiment_at=fear_greed.at if fear_greed is not None else None,
        reset_daily_swings_on_gap=spot,
    )
    account = (SpotAccumulationAccount(INITIAL_EQUITY) if accumulation else
               PaperAccount((SPOT_COST_SCENARIOS if spot else COST_SCENARIOS)[scenario], strategy.limits, INITIAL_EQUITY))
    pending = Decision()
    active_bars = trading_bars = execution_bars = 0
    peak = peak_h4 = INITIAL_EQUITY
    drawdown = drawdown_h4 = 0.0
    yearly_marks: dict[int, tuple[datetime, float]] = {}
    daily_marks: dict[date, float] = {}
    events: Counter[str] = Counter()
    sentiment_bars = 0
    for bar, signal in _replay_clock(h4, execution):
        if bar.open_time_utc >= trade_from:
            if execution is None or bar.volume > 0:
                account.execute(pending, bar)
                if perpetual_hourly:
                    # Keep a resting limit live for the full 4H decision interval.
                    limits = tuple(setup for setup in pending.setups if setup.limit is not None)
                    pending = Decision(setups=limits)
                else:
                    pending = Decision()
            marked = account.marked_equity(bar.close, bar.close_time_utc)
            if equity_trace is not None:
                equity_trace.append((bar.close_time_utc, marked))
            peak = max(peak, marked)
            drawdown = max(drawdown, 1 - marked / peak)
            if signal is not None:
                peak_h4 = max(peak_h4, marked)
                drawdown_h4 = max(drawdown_h4, 1 - marked / peak_h4)
            yearly_marks[bar.close_time_utc.year] = (bar.close_time_utc, marked)
            daily_marks[bar.close_time_utc.date()] = marked
            execution_bars += 1
        if signal is None:
            continue
        trading = signal.open_time_utc >= trade_from
        trading_bars += trading
        decision = timeline.close(signal)
        pending = decision if trading or not accumulation else Decision()
        if trading and timeline.context.sentiment is not None:
            sentiment_bars += 1
        if trading:
            active_bars += decision.regime_active
            events.update(decision.events)

    report = {
        "schema": "cka.research.replay.v1",
        "replay_version": version,
        "strategy_id": strategy.id,
        "strategy": strategy.name,
        "strategy_version": strategy.version,
        "status": "RESEARCH",
        "instrument": "BTCUSDT_SPOT" if spot else "BTCUSDT_PERPETUAL",
        "market_type": strategy.market_type,
        "execution_timeframe": execution.timeframe if execution is not None else "4h",
        "dataset": dataset,
        "data": [h4.provenance(), d1.provenance(), *([execution.provenance()] if execution is not None else [])],
        **({"sentiment_data": {**fear_greed.provenance(), "covered_trading_bars": sentiment_bars}}
           if fear_greed is not None else {}),
        "scenario": scenario,
        "initial_equity": INITIAL_EQUITY,
        "trade_from": trade_from.isoformat(),
    }
    if isinstance(account, SpotAccumulationAccount):
        final_bar = (execution or h4).candles[-1]
        ending_equity = account.marked_equity(final_bar.close, final_bar.close_time_utc)
        return {
            **report,
            "account_model": "SPOT_ACCUMULATION",
            "through": final_bar.close_time_utc.isoformat(),
            "metrics": {
                "purchases": len(account.purchases),
                "cash_invested": INITIAL_EQUITY - account.cash,
                "cash_remaining": account.cash,
                "btc_held": account.quantity,
                "average_entry": (INITIAL_EQUITY - account.cash) / account.quantity if account.quantity else None,
                "ending_marked_equity": ending_equity,
                "gross_return_pct": 100 * (ending_equity / INITIAL_EQUITY - 1),
                "buy_and_hold_return_pct": (100 * (final_bar.close / account.benchmark_entry - 1)
                                            if account.benchmark_entry is not None else None),
                "max_execution_close_drawdown_pct": 100 * drawdown,
                "execution_bars": execution_bars,
            },
            "diagnostics": {"strategy_events": dict(events)},
            "annual": _annual_metrics(yearly_marks, account.purchases, trade_from, accumulation=True),
            "purchases": account.purchases,
        }
    years = _annual_metrics(yearly_marks, account.completed, trade_from)
    full_years = [year["simple_return_pct_initial_capital"] for year in years if not year["partial"]]
    split = TEST_FROM.isoformat()
    by_setup = defaultdict(list)
    for trade in account.completed:
        by_setup[trade["setup_reason"]].append(trade)
    return {
        **report,
        "costs": asdict(account.costs),
        "max_planned_risk_fraction": strategy.limits.risk_fraction,
        "max_gross_entry_notional_to_equity": strategy.limits.max_entry_leverage,
        "max_positions": strategy.limits.max_positions,
        "split_at": split,
        "metrics": {
            **trade_metrics(account.completed),
            **_risk_adjusted(daily_marks),
            "ending_realized_equity": account.equity,
            "ending_marked_equity": next(reversed(daily_marks.values()), INITIAL_EQUITY),
            "max_4h_close_drawdown_pct": 100 * drawdown_h4,
            "max_execution_close_drawdown_pct": 100 * drawdown,
            "mean_full_year_simple_return_pct": fsum(full_years) / len(full_years) if full_years else None,
            "peak_entry_leverage": account.peak_entry_leverage,
            "open_positions": len(account.positions),
            "setup_or_regime_active_bars": active_bars,
            "trading_bars": trading_bars,
            "execution_bars": execution_bars,
        },
        "diagnostics": {
            "strategy_events": dict(events),
            "execution": dict(account.diagnostics),
            "exit_reasons": dict(Counter(trade["exit_reason"] for trade in account.completed)),
        },
        "holdout_entry_cohort": trade_metrics([trade for trade in account.completed if trade["entered_at"] >= split]),
        "setup_attribution": {reason: trade_metrics(trades) for reason, trades in sorted(by_setup.items())},
        "annual": years,
        "trades": account.completed,
    }
