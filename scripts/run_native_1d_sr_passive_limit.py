"""Local-only BTC 1D native-zone order-path audit; never runs legacy Evidence.

Exit uses 20% at 1 price-R, 40% at 2 price-R, 40% at 3 price-R,
progressive protected stops after TP1 and TP2, and 1R=3% of INITIAL account equity. PnL is net of modeled costs. 1D candles close before limit activation; subsequent
1H candles drive execution. No data downloading or historical cache writes.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from engine.risk_manager import RiskManager
from engine.strategies.swing.registry import build_swing_method
from scripts.native_stop_audit import analyze_native_stop_paths


def _utc(value):
    ts = pd.Timestamp(value)
    return ts.tz_localize('UTC') if ts.tzinfo is None else ts.tz_convert('UTC')


def run_frames(daily: pd.DataFrame, execution: pd.DataFrame, *, start, end,
               equity: float = 10000.0, out: str = 'cache/native_1d_sr_passive_limit_report.json',
               tick_size: float = 0.01) -> dict:
    if daily is None or daily.empty or execution is None or execution.empty:
        raise ValueError('NATIVE_1D_LOCAL_HISTORY_MISSING')
    if not {'datetime','close_time','open','high','low','close'}.issubset(daily.columns):
        raise ValueError('NATIVE_1D_LOCAL_DAILY_SCHEMA_INVALID')
    if not {'datetime','close_time','open','high','low','close'}.issubset(execution.columns):
        raise ValueError('NATIVE_1D_LOCAL_EXECUTION_SCHEMA_INVALID')
    start, end = _utc(start), _utc(end)
    if end <= start:
        raise ValueError('INVALID_DATE_RANGE')
    frame = daily.sort_values('close_time').reset_index(drop=True)
    hours = execution.sort_values('close_time').reset_index(drop=True)
    first = _utc(frame.iloc[0]['close_time'])
    if first.date() > pd.Timestamp('2020-01-01').date():
        raise ValueError('NATIVE_1D_BTC_2020_PREWARM_REQUIRED')
    engine = build_swing_method("NATIVE_1D_SR_PASSIVE_LIMIT", risk_manager=RiskManager(account_equity=equity),
                                     tick_size=tick_size)
    # Only replay daily structure through each closed candle; execution candles
    # are processed strictly before the daily decision when timestamps coincide.
    daily_rows = frame.loc[pd.to_datetime(frame['close_time'], utc=True) <= end]
    hour_rows = hours.loc[(pd.to_datetime(hours['close_time'], utc=True) >= start) &
                          (pd.to_datetime(hours['close_time'], utc=True) <= end)]
    d_iter = iter(daily_rows.to_dict('records'))
    next_d = next(d_iter, None)
    processed = 0
    for bar in hour_rows.to_dict('records'):
        t = _utc(bar['close_time'])
        # Daily closes before the current 1H close can create orders already
        # known when this 1H bar opened. At equal close, execute 1H first.
        while next_d is not None and _utc(next_d['close_time']) < t:
            dt = _utc(next_d['close_time'])
            engine.mark_historical_daily_touch(next_d) if dt < start else None
            # One new daily candle per call; stream maintains full history.
            snap = engine.screen.append_closed_daily(pd.DataFrame([next_d]), as_of=dt)
            engine.on_daily_snapshot(snap, allow_orders=dt >= start)
            processed += 1
            next_d = next(d_iter, None)
        engine.on_execution_bar(bar, timestamp=str(t.isoformat()))
        # A daily bar with exactly this close timestamp becomes observable only
        # after this hour has been executed.
        while next_d is not None and _utc(next_d['close_time']) == t:
            dt = _utc(next_d['close_time'])
            engine.mark_historical_daily_touch(next_d) if dt < start else None
            snap = engine.screen.append_closed_daily(pd.DataFrame([next_d]), as_of=dt)
            engine.on_daily_snapshot(snap, allow_orders=dt >= start)
            processed += 1
            next_d = next(d_iter, None)
    report = engine.report()
    report["post_stop_path_audit"] = analyze_native_stop_paths(report, hour_rows)
    report['parameters'] = {'start': start.isoformat(), 'end': end.isoformat(),
                             'initial_equity': equity, 'fixed_1r_usd': equity * .03, 'risk_fraction_of_initial_equity': 0.03,
                             'zone_timeframe': '1D', 'execution_timeframe': '1H',
                             'daily_bars_replayed': processed, 'hour_bars_replayed': len(hour_rows)}
    path = Path(out)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(f'NATIVE_1D_SR_PASSIVE_LIMIT | {report["order_status_counts"]} | {path}')
    return report
