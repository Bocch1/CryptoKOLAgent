"""v23.54: Swing method isolation, native wick risk, causal pending orders."""
from __future__ import annotations
import ast
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
from cryptokolagent.strategies.swing.native_sr_passive.planner import NativeSwingPassivePlanner
from engine.strategies.swing.native_1d_sr_passive_limit import Native1DSRPassiveLimit
from cryptokolagent.strategies.swing.native_sr_passive.screener import NativeSwingZoneScreener, NativeZoneSnapshot


class FakeRisk:
    account_state=SimpleNamespace(equity=10000.0)
    policy=SimpleNamespace(max_open_risk_fraction=0.05)
    def calculate_position(self, entry_price, stop_loss, action, style, **k):
        assert k['risk_pct']==0.03 and k['require_full_risk_budget'] is True
        assert k['confidence_score'] is None
        assert k['market_type']=='PERPETUAL'
        return dict(position_quantity=30.0, risk_budget_usd=300., actual_stop_risk_usd=300.,
                    selected_leverage=1, is_liquidation_safe=True, rejection_reason='')


def pure(role='SUPPORT', event='CREATE', time='2024-01-01T23:59:59.999+00:00'):
    return dict(algorithm='PURE', zone_id='PPA:1D:LONG:BULLISH:7:17', role=role,
                low=95.,high=97.,core_low=95.,core_high=97.,wick_low=90.,wick_high=100.,
                source_tf='1D',event=event,timestamp=time,confirmed_at=time)


def lookback(role='RESISTANCE', event='CREATE', time='2024-01-01T23:59:59.999+00:00'):
    return dict(algorithm='LOOKBACK',zone_id='OBB:1D:LOOKBACK_10:BEARISH:7:17',role=role,
                low=110.,high=116.,core_low=111.,core_high=115.,wick_low=110.,wick_high=116.,
                source_tf='1D',event=event,timestamp=time,confirmed_at=time)


def snap(zones, *, close=103, day='2024-01-02T23:59:59.999+00:00'):
    return NativeZoneSnapshot(day, close, 10.0, tuple(zones))


def test_long_only_native_support_places_limit_without_target_or_evidence():
    planner=NativeSwingPassivePlanner(FakeRisk(),tick_size=0.01)
    order=planner.plan(pure(), decision_time='2024-01-02T23:59:59.999+00:00',
                       market_close=103,daily_atr=10,active_zones=(pure(),))
    assert order.status=='PENDING'
    assert order.entry_price==97
    assert order.stop_loss < 90
    assert order.risk_budget_usd==300
    assert order.optional_native_target is None
    assert order.method=='NATIVE_1D_SR_PASSIVE_LIMIT'
    assert 'confidence' not in order.diagnostics


def test_short_lookback_limit_stop_above_original_wick():
    order=NativeSwingPassivePlanner(FakeRisk()).plan(lookback(),
        decision_time='2024-01-02T23:59:59.999+00:00',
        market_close=102,daily_atr=10,active_zones=(lookback(),))
    assert order.entry_price==110
    assert order.stop_loss > 116
    assert order.status=='PENDING'


def test_non_passive_order_never_hypothetically_filled():
    with pytest.raises(ValueError,match='MARKETABLE'):
        NativeSwingPassivePlanner(FakeRisk()).plan(pure(),
            decision_time='2024-01-02T23:59:59.999+00:00',
            market_close=96,daily_atr=10)


def test_native_flip_remove_does_not_manage_posted_gtc_order():
    eng=Native1DSRPassiveLimit(risk_manager=FakeRisk())
    eng.on_daily_snapshot(snap([pure()]))
    old=next(iter(eng.orders.values()))
    assert old.status=='PENDING'
    eng.on_daily_snapshot(snap([pure('RESISTANCE',event='FLIP',time='2024-01-03T23:59:59.999+00:00')],
                               close=80, day='2024-01-03T23:59:59.999+00:00'))
    assert old.status=='PENDING'
    assert len(eng.orders)==1
    eng.on_daily_snapshot(snap([], day='2024-01-04T23:59:59.999+00:00'))
    assert old.status=='PENDING'
    assert old.entry_price==97
    assert len(eng.orders)==1


def test_execution_first_future_hour_cannot_retroactively_fill():
    eng=Native1DSRPassiveLimit(risk_manager=FakeRisk())
    eng.on_daily_snapshot(snap([pure()]))
    order=next(iter(eng.orders.values()))
    bar={'open':103,'low':96,'high':105,'close':104}
    eng.on_execution_bar(bar,timestamp='2024-01-02T23:59:59.999+00:00')
    assert order.status=='PENDING'
    eng.on_execution_bar(bar,timestamp='2024-01-03T00:59:59.999+00:00')
    assert order.status=='FILLED' and order.fill_time is not None
    assert len(eng.orders)==1
    eng.on_execution_bar({'open':92,'low':88,'high':100,'close':90},timestamp='2024-01-03T01:59:59.999+00:00')
    assert order.status=='STOPPED_OUT'
    assert eng.report()['completed_trade_win_rate'] == 0.0


def test_same_hour_fill_and_sl_is_conservative_stop_first():
    eng=Native1DSRPassiveLimit(risk_manager=FakeRisk())
    eng.on_daily_snapshot(snap([pure()]))
    order=next(iter(eng.orders.values()))
    eng.on_execution_bar({'open':100,'high':105,'low':85}, timestamp='2024-01-03T00:59:59.999+00:00')
    assert order.status=='STOPPED_OUT' and order.diagnostics['same_hour_fill_stop']


def test_portfolio_overlap_caps_exposure_without_making_second_fill():
    eng=Native1DSRPassiveLimit(risk_manager=FakeRisk())
    eng.on_daily_snapshot(snap([pure(),lookback()],close=103))
    assert sorted(o.status for o in eng.orders.values()) == ['PENDING','PENDING']
    assert sum(o.estimated_stop_risk_usd for o in eng.orders.values() if o.status=='PENDING')==600


def test_missing_native_daily_warmup_is_not_mislabeled_trade():
    engine=NativeSwingZoneScreener()
    t=pd.Timestamp('2020-01-01',tz='UTC')
    row=pd.DataFrame([dict(datetime=t,close_time=t+pd.Timedelta(days=1)-pd.Timedelta(milliseconds=1),
                           open=100.,high=105.,low=95.,close=101.)])
    s=engine.append_closed_daily(row,as_of=row.iloc[0]['close_time'])
    assert s.daily_atr==0.0 and len(s.zones)==0


def test_contract_keeps_swing_module_layout_and_no_legacy_gate():
    name=ROOT/'engine/strategies/swing/native_1d_sr_passive_limit.py'
    text=name.read_text(encoding='utf-8')
    assert 'minimum_evidence_score' not in text and 'BOS' not in text.replace('no 4H BOS/MSS dependency.','')
    script=(ROOT/'scripts/backtest_swing.py').read_text(encoding='utf-8')
    assert 'native_1d_sr_passive_limit' in script
    assert 'run_native_1d_sr_passive_limit' in script


def test_native_zone_generation_identity_stable_for_same_1d_create():
    z=pure()
    assert Native1DSRPassiveLimit.generation(z)==Native1DSRPassiveLimit.generation(dict(z))
    assert Native1DSRPassiveLimit.generation(z)==Native1DSRPassiveLimit.generation(dict(z,role='RESISTANCE'))


def test_method_registry_is_extensible_and_does_not_alias_old_style():
    from engine.strategies.swing.registry import available_swing_methods, build_swing_method
    assert 'NATIVE_1D_SR_PASSIVE_LIMIT' in available_swing_methods()
    obj=build_swing_method('native_1d_sr_passive_limit',risk_manager=FakeRisk())
    assert isinstance(obj, Native1DSRPassiveLimit)
    with pytest.raises(ValueError,match='UNKNOWN_SWING_METHOD'):
        build_swing_method('UNKNOWN_MODE',risk_manager=FakeRisk())


def test_gap_slippage_can_exceed_budget_and_is_reported():
    eng=Native1DSRPassiveLimit(risk_manager=FakeRisk())
    eng.on_daily_snapshot(snap([pure()]))
    order=next(iter(eng.orders.values()))
    eng.on_execution_bar({'open':75,'high':104,'low':70},timestamp='2024-01-03T00:59:59.999+00:00')
    assert order.status=='STOPPED_OUT'
    assert order.diagnostics['gap_through_stop'] is True
    assert order.diagnostics['estimated_stop_loss_usd'] > order.risk_budget_usd
