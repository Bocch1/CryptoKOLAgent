"""v23.53 regression: discover native entry zones without inventing targets.

Offline only. Native LuxAlgo zone construction / lifecycle is unchanged.
"""
from __future__ import annotations

import ast
import csv
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict, Mapping

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from cryptokolagent.analysis.market_structure.daily_candidate import NativeDailyZoneTape, active_from_events


def _z(name: str, role: str, low: float, high: float, wick_low: float, wick_high: float):
    return {
        'algorithm': name, 'zone_id': f'{"PPA" if name == "PURE" else "OBB"}:1D:LONG:TEST:1:2',
        'event': 'CREATE', 'timestamp': '2024-01-01', 'origin_at': '2023-12-01',
        'confirmed_at': '2024-01-01', 'role': role, 'low': low, 'high': high,
        'wick_low': wick_low, 'wick_high': wick_high, 'core_low': low, 'core_high': high,
        'source_tf': '1D',
    }


def test_support_does_not_require_resistance_to_be_discovered():
    tape = NativeDailyZoneTape()
    tape.active = lambda _: [_z('PURE', 'SUPPORT', 95, 97, 90, 98)]
    tape.atr = lambda _: 10.0
    facts = tape.facts(as_of='2024-01-11', close_price=101, atr_for_distance=7)
    assert facts['entry_zone_id'].startswith('PPA:')
    assert facts['trade_direction'] == 'LONG'
    assert facts['structural_invalidation'] == 90
    assert facts['native_stop_buffer_price'] == 1.5
    assert facts['location_qualified'] and facts['passive_eligible']
    assert facts['sr_target_zones'] == []
    assert facts['native_1d_opposing_target_available'] is False
    assert facts['opposing_zone_center'] is None


def test_resistance_does_not_require_support_to_be_discovered():
    tape = NativeDailyZoneTape()
    tape.active = lambda _: [_z('LOOKBACK', 'RESISTANCE', 104, 106, 102, 113)]
    tape.atr = lambda _: 8.0
    facts = tape.facts(as_of='2024-01-11', close_price=100, atr_for_distance=7)
    assert facts['trade_direction'] == 'SHORT'
    assert facts['structural_invalidation'] == 113
    assert facts['sr_target_zones'] == []


def test_with_opposing_native_resistance_preserves_target_provenance():
    tape = NativeDailyZoneTape()
    tape.active = lambda _: [
        _z('PURE', 'SUPPORT', 95, 97, 90, 98),
        _z('LOOKBACK', 'RESISTANCE', 112, 119, 109, 120),
    ]
    tape.atr = lambda _: 10.0
    facts = tape.facts(as_of='2024-01-11', close_price=101, atr_for_distance=7)
    assert facts['native_1d_opposing_target_available'] is True
    assert len(facts['sr_target_zones']) == 1
    assert facts['sr_target_zones'][0]['zone_id'].startswith('OBB:')


def _planner_target_record_helper():
    path = ROOT / 'src/cryptokolagent/strategies/swing/trade_planner.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_target_candidate_records')
    called = {'fallback': 0}

    def _native_targets(candidate, **kwargs):
        return list(candidate.native_targets)

    def _bad_fallback(*args, **kwargs):
        called['fallback'] += 1
        raise RuntimeError('Non-native target source consulted')

    env = {
        'SwingCandidate': object, 'Mapping': Mapping, 'Dict': Dict, 'Any': Any,
        '_timeframe_features': lambda bundle, key: {},
        '_atr_from_features': lambda bundle: 7.0,
        '_sr_engine_target_zones': _native_targets,
        '_setup_facts': lambda candidate: candidate.setup,
        '_mapping': lambda v: dict(v) if isinstance(v, Mapping) else {},
        '_swing_target_records': _bad_fallback,
        '_liquidity_target_records': _bad_fallback,
        '_period_target_records': _bad_fallback,
        '_candidate_event_target_records': _bad_fallback,
        '_fib_extension_target_records': _bad_fallback,
    }
    code = compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), '<planner_ast>', 'exec')
    exec(code, env)
    return env['_target_candidate_records'], called


def test_native_no_opposing_target_does_not_fallback_to_4h_weekly_or_fib():
    fn, called = _planner_target_record_helper()
    candidate = SimpleNamespace(
        direction='LONG', setup={'native_1d_zone': {'zone_id': 'PPA:1D:TEST'}},
        native_targets=[])
    assert fn(candidate, entry=100, feature_bundle={'h4': {'close': 100}}) == []
    assert called['fallback'] == 0


def test_native_opposing_target_preserved_without_fallback():
    fn, called = _planner_target_record_helper()
    target={'price': 120.0, 'source': 'LOOKBACK'}
    candidate = SimpleNamespace(direction='LONG', setup={'native_1d_zone': {'zone_id': 'PPA:1D:TEST'}},
                                native_targets=[target])
    assert fn(candidate, entry=100, feature_bundle={}) == [target]
    assert called['fallback'] == 0


def test_planner_explicit_native_missing_target_reason():
    source = (ROOT / 'src/cryptokolagent/strategies/swing/trade_planner.py').read_text(encoding='utf-8')
    assert 'NATIVE_1D_NO_OPPOSING_TARGET_ZONE' in source
    assert 'NATIVE_1D_OPPOSING_ZONE_ONLY' in source


def test_real_2025_january_has_only_supports_and_yields_entry_zone_fact_when_available():
    csv_path = Path('/mnt/data/native_daily_events_v23_48.csv')
    if not csv_path.exists():
        pytest.skip('v23.48 real event CSV not bundled in patch')
    with csv_path.open(encoding='utf-8-sig', newline='') as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row['timestamp'] = row['confirmed_at']
    daily = active_from_events(rows, '2025-01-01T23:59:59.999Z')
    assert len(daily) == 43
    assert {z['role'] for z in daily} == {'SUPPORT'}
    tape = NativeDailyZoneTape()
    tape.active = lambda _: daily
    tape.atr = lambda _: 2000.0
    facts = tape.facts(as_of='2025-01-01', close_price=94580.9, atr_for_distance=2000.0)
    assert facts is not None
    assert facts['entry_zone_id'].startswith('PPA:')
    assert facts['sr_target_zones'] == []
