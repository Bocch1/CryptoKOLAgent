"""Full-funnel, read-only Swing candidate/future-path export.

Exports every candidate emitted by the SwingScreener at every decision time,
including candidates not scored, planned, or selected. No reason-code filtering
or profitable/rejected classification is performed.

Forward-path metrics are HINDSIGHT LABELS for offline analysis only. The first
subsequent 1h OPEN is a common comparison proxy, NOT an executable trade plan.
No hindsight value enters RecommendationEngine or its candidate decisions.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.schemas import MarketSnapshot, RecommendationRequest
from cryptokolagent.market_data.local_loader import LocalDataLoader
from engine.recommendation_engine import RecommendationEngine
from scripts.swing_backtest_observability import (
    CandidateFunnelRegistry, _dump, _walk_components, attach_observability,
    timed_recommend,
)

VERSION = 'swing-raw-forward-paths-2026-10-v23.31'


def ts(value: Any) -> pd.Timestamp:
    value = pd.to_datetime(value, utc=True, errors='coerce')
    if pd.isna(value):
        raise ValueError(f'invalid timestamp: {value!r}')
    return pd.Timestamp(value).tz_convert(None)


def frame_times(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    for c in ('datetime', 'open_time', 'close_time'):
        if c in f.columns:
            f[c] = pd.to_datetime(f[c], utc=True, errors='coerce').dt.tz_convert(None)
    return f


def as_json(value: Any) -> Any:
    """Make model/raw event payload serializable while preserving keys."""
    v = _dump(value)
    if isinstance(v, Mapping):
        return {str(k): as_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [as_json(x) for x in v]
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if v is None or isinstance(v, (str, bool, int)):
        return v
    return str(v)


def jid(value: Mapping[str, Any]) -> str:
    return str(value.get('candidate_id') or '').strip()


class RawRegistry(CandidateFunnelRegistry):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.scored: dict[str, dict] = {}
        self.planned: dict[str, dict] = {}
        self.selected: dict[str, Any] = {}

    def start_scan(self) -> None:
        self.scored.clear()
        self.planned.clear()
        self.selected.clear()

    def observe_evidence(self, candidate: Any, evidence: Any) -> None:
        super().observe_evidence(candidate, evidence)
        c = as_json(candidate)
        if isinstance(c, Mapping) and jid(c):
            self.scored[jid(c)] = {'candidate': c, 'evidence': as_json(evidence)}

    def observe_plan_build(self, candidate: Any, build_result: Any) -> None:
        super().observe_plan_build(candidate, build_result)
        c = as_json(candidate)
        if isinstance(c, Mapping) and jid(c):
            self.planned[jid(c)] = {'candidate': c, 'planner': as_json(build_result)}

    def observe_recommendation(self, result: Any) -> None:
        super().observe_recommendation(result)
        r = as_json(result)
        if isinstance(r, Mapping):
            self.selected = dict(r)


class ForwardPaths:
    """1h forward price-path outcomes, never consumed by recommendation logic."""
    def __init__(self, frame: pd.DataFrame) -> None:
        frame = frame_times(frame)
        required = {'close_time', 'open', 'high', 'low', 'close'}
        if not required.issubset(frame.columns):
            raise RuntimeError(f'1h data missing columns: {sorted(required - set(frame.columns))}')
        f = frame.dropna(subset=['close_time', 'open', 'high', 'low', 'close']).sort_values('close_time')
        if f.empty or f['close_time'].duplicated().any():
            raise RuntimeError('1h frame empty or duplicate close_time; refuse unreliable labels')
        self.close_ns = f['close_time'].to_numpy(dtype='datetime64[ns]')
        self.op = f['open'].to_numpy(dtype='float64')
        self.hi = f['high'].to_numpy(dtype='float64')
        self.lo = f['low'].to_numpy(dtype='float64')
        self.cl = f['close'].to_numpy(dtype='float64')

    def outcomes(self, time: pd.Timestamp, candidate: Mapping[str, Any], horizon: int) -> dict:
        result = dict(
            horizon_hours=horizon, label_available=False, missing_future_data=False,
            first_future_1h_close=None, last_future_1h_close=None,
            proxy_entry_price=None, proxy_entry_kind='NEXT_1H_OPEN_NOT_EXECUTABLE_PLAN',
            forward_close_return_pct=None, forward_mfe_pct=None, forward_mae_pct=None,
            invalidation_level=None, stop_geometry_valid=False, risk_pct=None,
            forward_mfe_r=None, forward_mae_r=None, first_touch_2r=None,
            simultaneous_2r_stop_and_target=False, bars_observed=0,
        )
        direction = str(candidate.get('direction') or '').upper()
        if direction not in ('LONG', 'SHORT'):
            return result
        n = np.datetime64(time.to_datetime64(), 'ns')
        start = int(np.searchsorted(self.close_ns, n, side='right'))
        cutoff = np.datetime64((time + pd.Timedelta(hours=horizon)).to_datetime64(), 'ns')
        end = int(np.searchsorted(self.close_ns, cutoff, side='right'))
        if start >= len(self.close_ns) or end <= start:
            result['missing_future_data'] = True
            return result
        chunk_ns = self.close_ns[start:end]
        result['bars_observed'] = len(chunk_ns)
        result['first_future_1h_close'] = pd.Timestamp(chunk_ns[0]).isoformat()
        result['last_future_1h_close'] = pd.Timestamp(chunk_ns[-1]).isoformat()
        # Refuse truncated/gapped horizons. The 4h decision close_time is
        # typically hh:59:59.999; require the expected 1h closes thereafter.
        one_hour_ns = int(pd.Timedelta(hours=1).value)
        good_spacing = not np.any(np.diff(chunk_ns.astype('int64')) != one_hour_ns)
        if len(chunk_ns) != horizon or not good_spacing:
            result['missing_future_data'] = True
            return result
        entry = float(self.op[start])
        if not math.isfinite(entry) or entry <= 0:
            result['missing_future_data'] = True
            return result
        result['label_available'] = True
        result['proxy_entry_price'] = entry
        highs = self.hi[start:end]
        lows = self.lo[start:end]
        final = float(self.cl[end - 1])
        sign = 1 if direction == 'LONG' else -1
        favorable = max(0.0, float(np.max(highs) - entry)) if sign == 1 else max(0.0, float(entry - np.min(lows)))
        adverse = max(0.0, float(entry - np.min(lows))) if sign == 1 else max(0.0, float(np.max(highs) - entry))
        result['forward_close_return_pct'] = round(100 * sign * (final-entry)/entry, 6)
        result['forward_mfe_pct'] = round(100 * favorable/entry, 6)
        result['forward_mae_pct'] = round(100 * adverse/entry, 6)
        try:
            stop = float(candidate.get('invalidation_level'))
        except (TypeError, ValueError, OverflowError):
            return result
        if not math.isfinite(stop) or stop <= 0:
            return result
        result['invalidation_level'] = stop
        risk = sign * (entry - stop)
        if risk <= 0:
            return result
        result['stop_geometry_valid'] = True
        result['risk_pct'] = round(100 * risk / entry, 6)
        result['forward_mfe_r'] = round(favorable / risk, 6)
        result['forward_mae_r'] = round(adverse / risk, 6)
        target = entry + sign * 2 * risk
        if sign == 1:
            stop_hit = lows <= stop
            target_hit = highs >= target
        else:
            stop_hit = highs >= stop
            target_hit = lows <= target
        for s, t in zip(stop_hit, target_hit):
            if s and t:
                result['first_touch_2r'] = 'AMBIGUOUS_SAME_BAR'
                result['simultaneous_2r_stop_and_target'] = True
                break
            if s:
                result['first_touch_2r'] = 'STOP_FIRST'
                break
            if t:
                result['first_touch_2r'] = 'TARGET_2R_FIRST'
                break
        if result['first_touch_2r'] is None:
            result['first_touch_2r'] = 'NEITHER_WITHIN_HORIZON'
        return result


def run() -> None:
    parser = argparse.ArgumentParser(description='Full raw candidate decision log plus hindsight future paths; no preclassification')
    parser.add_argument('--symbol', default='BTCUSDT')
    parser.add_argument('--market_type', default='PERPETUAL')
    parser.add_argument('--start', required=True)
    parser.add_argument('--end', required=True)
    parser.add_argument('--output_dir', default=str(ROOT / 'cache' / 'swing_raw_forward_paths'))
    parser.add_argument('--snapshot_bars', type=int, default=120)
    parser.add_argument('--step_hours', type=int, default=4)
    parser.add_argument('--horizons_hours', default='24,72,168')
    parser.add_argument('--equity', type=float, default=10000.0)
    args = parser.parse_args()
    start, end = ts(args.start), ts(args.end)
    if end <= start or args.step_hours < 4 or args.step_hours % 4:
        parser.error('invalid date range or --step_hours; step must be a positive multiple of 4')
    horizons = [int(v.strip()) for v in args.horizons_hours.split(',')]
    if not horizons or any(h <= 0 for h in horizons) or len(set(horizons)) != len(horizons):
        parser.error('--horizons_hours must be distinct positive integer hours')
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    loader = LocalDataLoader(symbol=args.symbol, market_type=args.market_type)
    h4 = frame_times(loader.load_timeframe('4h'))
    h1 = frame_times(loader.load_timeframe('1h'))
    times = list(h4.loc[(h4['close_time'] >= start) & (h4['close_time'] <= end), 'close_time'].iloc[::args.step_hours // 4])
    if not times:
        raise RuntimeError('no decision times in requested interval')
    future = ForwardPaths(h1)
    engine = RecommendationEngine()
    reg = RawRegistry(evidence_threshold=getattr(engine, 'minimum_swing_evidence_score', None))
    attach_observability(engine, reg)
    screened = [c for c in _walk_components(engine) if c.__class__.__name__ == 'SwingScreener']
    if not screened:
        raise RuntimeError('SwingScreener not discoverable; refuse incomplete full-funnel audit')
    rows = 0
    ids: set[str] = set()
    first_active_ids: set[str] = set()
    source_counts: Counter = Counter()
    outcome_counts: Counter = Counter()
    failures: list[dict] = []
    obs_path = outdir / 'candidate_observations.jsonl.gz'
    dec_path = outdir / 'decision_results.jsonl.gz'
    path_csv = outdir / 'forward_paths.csv.gz'
    first_csv = outdir / 'first_active_candidate_paths.csv.gz'
    fields = [
        'decision_time', 'candidate_id', 'candidate_stage', 'candidate_direction',
        'selected_candidate', 'planner_called', 'scorer_called',
        'horizon_hours', 'label_available', 'missing_future_data',
        'first_future_1h_close', 'last_future_1h_close',
        'proxy_entry_price', 'proxy_entry_kind', 'forward_close_return_pct',
        'forward_mfe_pct', 'forward_mae_pct', 'invalidation_level',
        'stop_geometry_valid', 'risk_pct', 'forward_mfe_r', 'forward_mae_r',
        'first_touch_2r', 'simultaneous_2r_stop_and_target', 'bars_observed',
    ]
    with gzip.open(obs_path, 'wt', encoding='utf-8') as observations, \
         gzip.open(dec_path, 'wt', encoding='utf-8') as decisions, \
         gzip.open(path_csv, 'wt', encoding='utf-8', newline='') as target, \
         gzip.open(first_csv, 'wt', encoding='utf-8', newline='') as first_target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        first_writer = csv.DictWriter(first_target, fieldnames=fields)
        first_writer.writeheader()
        for scan_index, raw_time in enumerate(times, 1):
            now = ts(raw_time)
            stamp = now.isoformat()
            try:
                snapshots = loader.get_snapshot(now, window_bars=args.snapshot_bars, timeframes=('4h', '1d'))
            except (FileNotFoundError, ValueError) as exc:
                failures.append({'decision_time':stamp, 'error':str(exc)})
                continue
            request = RecommendationRequest(
                symbol=args.symbol, strategy_style='SWING', market_type=args.market_type,
                as_of=stamp, account_equity=args.equity, refresh_data=False,
            )
            snap = MarketSnapshot(symbol=args.symbol, as_of=stamp, data_status='READY')
            reg.start_scan()
            result = timed_recommend(engine, reg, request, snapshots, snapshot=snap)
            rec = reg.selected
            chosen_payload = rec.get('candidate') or {}
            chosen = jid(chosen_payload) if isinstance(chosen_payload, Mapping) else ''
            decisions.write(json.dumps({'decision_time': stamp, 'recommendation': rec}, ensure_ascii=False, default=str) + '\n')
            candidates: dict[str, dict] = {}
            sources: dict[str, set[str]] = {}
            for screener in screened:
                for raw_candidate in (getattr(screener, 'last_candidates', None) or []):
                    c = as_json(raw_candidate)
                    if isinstance(c, Mapping) and jid(c):
                        candidates[jid(c)] = dict(c)
                        sources.setdefault(jid(c), set()).add('SCREENER')
            for cid, x in reg.scored.items():
                candidates.setdefault(cid, x['candidate'])
                sources.setdefault(cid, set()).add('SCORER')
            for cid, x in reg.planned.items():
                candidates.setdefault(cid, x['candidate'])
                sources.setdefault(cid, set()).add('PLANNER')
            if chosen:
                candidates.setdefault(chosen, dict(chosen_payload))
                sources.setdefault(chosen, set()).add('RECOMMENDATION')
            for cid, c in candidates.items():
                row = {
                    'decision_time':stamp, 'candidate_id':cid, 'sources':sorted(sources[cid]),
                    'candidate':c,
                    'evidence_result':reg.scored.get(cid, {}).get('evidence'),
                    'planner_result':reg.planned.get(cid, {}).get('planner'),
                    'selected':cid == chosen,
                    'recommendation_state_if_selected':rec.get('state') if cid == chosen else None,
                    'recommendation_reasons_if_selected':rec.get('reason_codes') if cid == chosen else None,
                }
                observations.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
                ids.add(cid)
                rows += 1
                for src in sources[cid]:
                    source_counts[src] += 1
                if str(c.get('stage') or '').upper() not in {'DETECTED', 'DEVELOPING', 'CONFIRMED'}:
                    # Terminal states are retained in raw observations, but
                    # they cannot be treated as live entry opportunities.
                    continue
                is_first_active = cid not in first_active_ids
                first_active_ids.add(cid)
                for horizon in horizons:
                    o = future.outcomes(now, c, horizon)
                    output_row = {
                        'decision_time':stamp, 'candidate_id':cid,
                        'candidate_stage':c.get('stage'), 'candidate_direction':c.get('direction'),
                        'selected_candidate':cid == chosen,
                        'planner_called':cid in reg.planned, 'scorer_called':cid in reg.scored,
                        **o,
                    }
                    writer.writerow(output_row)
                    if is_first_active:
                        first_writer.writerow(output_row)
                    outcome_counts['rows'] += 1
                    outcome_counts['label_available'] += int(o['label_available'])
                    outcome_counts['censored_or_missing'] += int(o['missing_future_data'])
            if scan_index % 250 == 0:
                print(f'scanned {scan_index}/{len(times)}, observations={rows}, unique={len(ids)}', flush=True)
    manifest = {
        'version':VERSION, 'purpose':'FULL RAW EXPORT - NO PRECLASSIFICATION',
        'strategy_modified':False, 'counterfactual_only':True,
        'proxy_is_executable_trade':False,
        'symbol':args.symbol, 'market_type':args.market_type,
        'start':start.isoformat(), 'end':end.isoformat(),
        'horizons_hours':horizons, 'decision_scans_requested':len(times),
        'snapshot_load_failures':failures, 'observations':rows,
        'distinct_candidate_ids':len(ids),
        'distinct_first_active_candidates':len(first_active_ids),
        'observation_source_counts':dict(source_counts),
        'path_coverage':dict(outcome_counts),
        'files':[p.name for p in (obs_path,dec_path,path_csv,first_csv)],
        'interpretation':('Future-path labels use next closed-signal 1h open as a benchmark, '
                          'not a strategy fill. No target/stop is inferred from future prices. '
                          '2R first-touch exists only if the contemporaneous invalidation level '
                          'is on the correct side. No candidate classified as good/bad by script.'),
    }
    (outdir / 'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k != 'snapshot_load_failures'},ensure_ascii=False,indent=2))
    print(f'Raw export: {outdir}')


if __name__ == '__main__':
    run()
