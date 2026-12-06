"""Root execution: python -m pytest tests/test_native_1d_wick_stop.py -q"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptokolagent.analysis.market_structure.zone_stop import (
    NativeZoneStopError, stop_outside_native_wick,
)

TIME = "2025-03-01T23:59:59.999Z"


def pure(role="SUPPORT"):
    return dict(
        algorithm="PURE", source_tf="1D", zone_id="PPA:1D:LONG:BULLISH:1:12",
        event="CREATE", role=role, confirmed_at="2025-02-01T23:59:59.999Z",
        low=100, high=104, core_low=100, core_high=104,
        wick_low=95, wick_high=108,
    )


def calc(z, side="LONG", **k):
    return stop_outside_native_wick(
        zone=z, side=side, entry=110 if side == "LONG" else 90,
        expected_zone_id=z["zone_id"], decision_time=TIME,
        daily_atr=10, **k,
    )


def test_pure_long_uses_wick_not_body():
    r=calc(pure())
    assert r.structural_boundary==95
    assert r.buffer_price==pytest.approx(1.5)
    assert r.stop==pytest.approx(93.5)
    assert r.stop < 95 < 100


def test_pure_short_wick_above():
    z=pure("RESISTANCE")
    r=calc(z, side="SHORT")
    assert r.structural_boundary==108
    assert r.stop==pytest.approx(109.5)


def test_lookback_original_full_candle():
    z=pure()
    z.update(algorithm="LOOKBACK", zone_id="OBB:1D:LOOKBACK_10:BULLISH:1:12", low=95, high=108)
    r=calc(z)
    assert r.stop==pytest.approx(93.5)


@pytest.mark.parametrize("mutation,error", [
    ({"role": "RESISTANCE"}, "NATIVE_ZONE_ROLE_MISMATCH"),
    ({"event": "REMOVE"}, "NATIVE_ZONE_REMOVED"),
    ({"confirmed_at": "2025-03-02T23:59:59.999Z"}, "NATIVE_ZONE_FUTURE_EVENT"),
    ({"wick_low": 101}, "INVALID_NATIVE_WICK_GEOMETRY"),
    ({"low": 95}, "NATIVE_BOUNDS_PROVENANCE_MISMATCH"),
    ({"source_tf": "4H"}, "NATIVE_ZONE_NOT_1D"),
    ({"algorithm": "LOOKBACK"}, "NATIVE_ALGORITHM_ID_MISMATCH"),
    ({"confirmed_at": None}, "MISSING_NATIVE_CONFIRMATION_TIME"),
])
def test_native_invalid_zones_fail_closed(mutation,error):
    z=pure();z.update(mutation)
    with pytest.raises(NativeZoneStopError,match=error):calc(z)


def test_mismatched_zone_id_rejected():
    with pytest.raises(NativeZoneStopError,match="NATIVE_ZONE_ID_MISMATCH"):
        stop_outside_native_wick(zone=pure(),side="LONG",entry=110,
             expected_zone_id="another-id",decision_time=TIME,daily_atr=10)


def test_no_buffer_is_rejected():
    with pytest.raises(NativeZoneStopError,match="MISSING_NATIVE_1D_BUFFER"):
        stop_outside_native_wick(zone=pure(),side="LONG",entry=110,
             expected_zone_id=pure()["zone_id"],decision_time=TIME)


def test_tick_size_overrides_small_atr_buffer():
    r=calc(pure(), tick_size=2.5)
    assert r.stop==pytest.approx(92.5)


def test_explicit_buffer_overrides_atr():
    r=calc(pure(), explicit_buffer_price=2.0)
    assert r.stop==pytest.approx(93.0)


def _planner_function():
    """Test the actual planner helper while isolating unrelated trading deps."""
    source=(Path(__file__).resolve().parents[1] / 'src' / 'cryptokolagent' / 'strategies' / 'swing' / 'trade_planner.py').read_text(encoding="utf-8")
    tree=ast.parse(source)
    f=next(x for x in tree.body if isinstance(x,ast.FunctionDef)
           and x.name=="_stop_geometry_native_aware")
    f.decorator_list=[]
    namespace={
       "Mapping":__import__("typing").Mapping,
       "Any":__import__("typing").Any,
       "Optional":__import__("typing").Optional,
       "SwingCandidate":object,
       "_setup_facts":lambda candidate:candidate.facts,
       "_mapping":lambda v: dict(v) if isinstance(v,dict) else {},
       "_positive":lambda v: float(v) if v is not None and float(v)>0 else None,
       "_stop_geometry":lambda *args,**kwargs:(92.0,[]),
       "stop_outside_native_wick":stop_outside_native_wick,
       "NativeZoneStopError":NativeZoneStopError,
       "STOP_BUFFER_ATR":0.15,
    }
    exec(compile(ast.Module(body=[f], type_ignores=[]),"<planner>","exec"),namespace)
    return namespace["_stop_geometry_native_aware"]


def test_planner_uses_daily_wick_when_native_setup_present():
    helper=_planner_function()
    z=pure()
    obj=SimpleNamespace(direction="LONG",facts={"zone_id":z["zone_id"],"native_1d_zone":z})
    stop,reasons=helper(obj,entry=110,atr=0.01,
                        feature_bundle={"daily":{"atr":10}},decision_time=TIME)
    assert stop==pytest.approx(93.5)
    assert reasons==[]


def test_planner_rejects_missing_native_event():
    helper=_planner_function()
    obj=SimpleNamespace(direction="LONG",facts={"native_1d_zone_required":True})
    assert helper(obj,entry=110,atr=1,feature_bundle={},decision_time=TIME)==(None,["MISSING_NATIVE_1D_ZONE"])


def test_planner_retains_legacy_for_non_native_candidate():
    helper=_planner_function()
    obj=SimpleNamespace(direction="LONG",facts={})
    assert helper(obj,entry=110,atr=1,feature_bundle={},decision_time=TIME)==(92.0,[])


def test_planner_rejects_invalid_explicit_native_buffer():
    helper=_planner_function();z=pure()
    obj=SimpleNamespace(direction="LONG",facts={"zone_id":z["zone_id"],"native_1d_zone":z,
                                               "stop_buffer_price":-1})
    stop,reasons=helper(obj,entry=110,atr=1,feature_bundle={"daily":{"atr":10}},decision_time=TIME)
    assert stop is None and reasons==["INVALID_NATIVE_BUFFER_PRICE"]


def test_native_real_asof_output_if_available():
    """Regression with the user's v23.48 as-of zone metadata, not a backtest."""
    import csv
    path=Path('/mnt/data/native_daily_asof_zones_v23_48.csv')
    if not path.exists():
        pytest.skip('historical input CSV not part of checked-in project')
    with path.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    assert rows
    for z in rows:
        if z['role']=='SUPPORT':
            entry=float(z['wick_high'])+10000
            side='LONG'
        else:
            entry=max(float(z['wick_low'])-10000,1)
            side='SHORT'
        result=stop_outside_native_wick(zone=z,side=side,entry=entry,
                expected_zone_id=z['zone_id'],decision_time=TIME,daily_atr=1000)
        assert (result.stop<float(z['wick_low']) if side=='LONG'
                else result.stop>float(z['wick_high']))
