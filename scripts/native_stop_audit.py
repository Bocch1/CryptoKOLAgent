"""Causal 1H OHLC post-stop autopsy for a native 1D-zone passive swing report.

Strictly descriptive. Does not change S/R, stops, TP, risk or position selection.
At each stopped-out trade, measures whether the original wick was broken on a
CLOSING basis, and if/when price subsequently reclaimed the wick/entry.
Never infer intrabar sequences or invent missing 1H candles. Only full
continuous windows are reported as comparable horizon statistics.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping
import pandas as pd

HORIZONS_H = (6, 24, 72)


def _utc(raw: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(raw)
    return stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')


def _first_hit(frame: pd.DataFrame, predicate) -> str | None:
    rows = frame.loc[predicate(frame)]
    return _utc(rows.iloc[0]['close_time']).isoformat() if not rows.empty else None


def _full_hours(frame: pd.DataFrame, t0: pd.Timestamp, count: int) -> bool:
    """Expect one closed bar each subsequent UTC hour, without silent gaps."""
    if len(frame) != count:
        return False
    stamps = pd.to_datetime(frame['close_time'], utc=True)
    expected = pd.date_range(t0 + pd.Timedelta(hours=1), periods=count, freq='h')
    return bool((stamps.reset_index(drop=True) == pd.Series(expected)).all())


def analyze_native_stop_paths(report: Mapping[str, Any], execution: pd.DataFrame,
                              horizons: tuple[int, ...] = HORIZONS_H) -> dict[str, Any]:
    if not {'close_time', 'open', 'high', 'low', 'close'}.issubset(execution.columns):
        raise ValueError('NATIVE_POST_STOP_REQUIRES_1H_OHLC_AND_CLOSE_TIME')
    hours = execution.copy().sort_values('close_time').drop_duplicates(subset=['close_time']).reset_index(drop=True)
    hours['close_time'] = pd.to_datetime(hours['close_time'], utc=True)
    for key in ('open','high','low','close'):
        hours[key] = pd.to_numeric(hours[key], errors='coerce')
    rows = []
    stopped = [o for o in report.get('orders', []) if o.get('status') == 'STOPPED_OUT']
    for order in stopped:
        stop_t = _utc(order['stop_time'])
        price = float(order['entry_price'])
        stop = float(order['stop_loss'])
        wick = float(order['wick_boundary'])
        direction = str(order['side']).upper()
        if direction not in {'LONG', 'SHORT'} or not (price > 0 and stop > 0):
            raise ValueError(f'INVALID_STOPPED_ORDER: {order.get("order_id")}')
        distance = abs(price - stop)
        stop_hour = hours.loc[hours['close_time'] == stop_t]
        has_stop_hour = len(stop_hour) == 1
        after = hours.loc[hours['close_time'] > stop_t]
        later_flip = [dict(role=o.get('role'), created_at=o.get('created_at'))
                      for o in report.get('orders', [])
                      if o.get('zone_id') == order['zone_id']
                      and o.get('role') != order.get('role')
                      and _utc(o['created_at']) > stop_t]
        item: dict[str, Any] = {
            'order_id': order['order_id'], 'zone_id': order['zone_id'],
            'algorithm': order['algorithm'], 'side': direction,
            'fill_time': order['fill_time'], 'stop_time': order['stop_time'],
            'entry_price': price, 'wick_boundary': wick,
            'stop_loss': stop, 'initial_price_r': distance,
            'planned_stop_to_wick_buffer_price': abs(stop-wick),
            'planned_stop_to_wick_buffer_r': round(abs(stop-wick)/distance, 6),
            'same_zone_opposite_role_events_after_stop': later_flip,
            'stop_hour_available': has_stop_hour,
            'horizons': {},
        }
        if has_stop_hour:
            candle = stop_hour.iloc[0]
            adverse_close_wick = float(candle['close']) < wick if direction == 'LONG' else float(candle['close']) > wick
            adverse_close_sl = float(candle['close']) < stop if direction == 'LONG' else float(candle['close']) > stop
            item['stop_hour'] = {
                'open': float(candle['open']), 'high': float(candle['high']),
                'low': float(candle['low']), 'close': float(candle['close']),
                'closed_adverse_to_original_wick': bool(adverse_close_wick),
                'closed_adverse_to_stop': bool(adverse_close_sl),
            }
        for h in horizons:
            h = int(h)
            window = after.head(h)
            full = _full_hours(window, stop_t, h)
            outcome: dict[str, Any] = {'window_hours': h, 'complete': full,
                                      'observed_hour_bars': len(window),
                                      'status': 'COMPLETE' if full else 'INSUFFICIENT_CONTIGUOUS_1H_DATA'}
            if full:
                # Only candle CLOSE is admissible for a sustained structural
                # break/reclaim. High/low are descriptive path extrema.
                if direction == 'LONG':
                    favorable_extreme = float(window['high'].max())
                    adverse_extreme = float(window['low'].min())
                    reclaimed_wick = window['close'] >= wick
                    reclaimed_entry = window['close'] >= price
                    adverse_closes = window['close'] < wick
                    reached_tp1 = bool((window['high'] >= float(order['tp1_price'])).any())
                    adverse_beyond_sl = max(0., stop-adverse_extreme)/distance
                else:
                    favorable_extreme = float(window['low'].min())
                    adverse_extreme = float(window['high'].max())
                    reclaimed_wick = window['close'] <= wick
                    reclaimed_entry = window['close'] <= price
                    adverse_closes = window['close'] > wick
                    reached_tp1 = bool((window['low'] <= float(order['tp1_price'])).any())
                    adverse_beyond_sl = max(0., adverse_extreme-stop)/distance
                # How far favorable prices recovered in ORIGINAL trade's R.
                recovered_r = ((favorable_extreme-price)/distance if direction == 'LONG'
                               else (price-favorable_extreme)/distance)
                consecutive, max_run = 0, 0
                for x in adverse_closes.tolist():
                    consecutive = consecutive + 1 if bool(x) else 0
                    max_run = max(max_run, consecutive)
                outcome.update({
                    'extreme_favorable_price': favorable_extreme,
                    'extreme_adverse_price': adverse_extreme,
                    'max_recovery_from_entry_r': round(recovered_r, 6),
                    'max_additional_adverse_beyond_sl_r': round(adverse_beyond_sl, 6),
                    'first_close_reclaimed_wick': _first_hit(window, lambda x: x['close'] >= wick if direction == 'LONG' else x['close'] <= wick),
                    'first_close_reclaimed_entry': _first_hit(window, lambda x: x['close'] >= price if direction == 'LONG' else x['close'] <= price),
                    'max_consecutive_closes_adverse_to_wick': max_run,
                    'subsequently_touched_original_tp1': reached_tp1,
                    'closed_on_adverse_wick_side_at_horizon': bool(adverse_closes.iloc[-1]),
                })
            item['horizons'][str(h)] = outcome
        if has_stop_hour and item.get('horizons',{}).get('24',{}).get('complete'):
            h24 = item['horizons']['24']
            if h24['first_close_reclaimed_entry'] is not None:
                item['diagnostic_cohort'] = 'ENTRY_RECLAIMED_AFTER_STOP_WITHIN_24H_POSSIBLE_STOP_SWEEP'
            elif h24['closed_on_adverse_wick_side_at_horizon'] and h24['max_consecutive_closes_adverse_to_wick'] >= 3:
                item['diagnostic_cohort'] = 'PERSISTENT_BREAK_BEYOND_ORIGINAL_WICK'
            else:
                item['diagnostic_cohort'] = 'MIXED_OR_UNRESOLVED_PRICE_PATH'
        else:
            item['diagnostic_cohort'] = 'INSUFFICIENT_1H_PATH_FOR_CLASSIFICATION'
        rows.append(item)
    counts = {str(h): {
        'complete_windows': sum(bool(r['horizons'][str(h)]['complete']) for r in rows),
        'entry_reclaimed_by_close': sum(bool(r['horizons'][str(h)].get('first_close_reclaimed_entry')) for r in rows),
        'original_tp1_touched_after_stop': sum(bool(r['horizons'][str(h)].get('subsequently_touched_original_tp1')) for r in rows),
    } for h in horizons}
    return {'version': 'native-1d-stop-path-audit-v23.59',
            'stop_count': len(rows), 'horizons_hours': list(horizons),
            'summary_by_horizon': counts, 'stops': rows,
            'interpretation': ('A price closing back through the entry after stop is evidence of a stop-out/reclaim path, '
                               'NOT proof that a wider stop would improve expectancy; persistent closes beyond the original '
                               'wick suggest structural failure, not a demonstrated optimal buffer. All windows use future data '
                               'for audit only and never feed the strategy.')}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', required=True, help='Existing native_1d_sr_passive_limit_report.json')
    p.add_argument('--execution_csv', required=True, help='Local cached 1H OHLC with close_time')
    p.add_argument('--out', default='cache/native_1d_stop_path_audit_v23_59.json')
    args = p.parse_args()
    report = json.loads(Path(args.report).read_text(encoding='utf-8'))
    audit = analyze_native_stop_paths(report, pd.read_csv(args.execution_csv))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'{audit["stop_count"]} original stops; post-stop audit saved: {args.out}')


if __name__ == '__main__':
    main()
