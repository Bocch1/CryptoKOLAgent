"""v23.59 user contract: one native zone, one GTC; no rebalance; 1H stop path."""
from __future__ import annotations
from types import SimpleNamespace
from datetime import timedelta
import pandas as pd
import pytest
from engine.strategies.swing.native_1d_sr_passive_limit import Native1DSRPassiveLimit
from cryptokolagent.strategies.swing.native_sr_passive.screener import NativeZoneSnapshot
from scripts.native_stop_audit import analyze_native_stop_paths

T0='2024-01-01T23:59:59.999+00:00'
T1='2024-01-02T23:59:59.999+00:00'

class FixedFakeRisk:
    def __init__(self, margin=1000):
        self.account_state=SimpleNamespace(equity=10000.0,available_balance=10000.0)
        self.margin=margin
        self.calls=[]
    def calculate_position(self,entry_price,stop_loss,action,style,**kwargs):
        self.calls.append(kwargs['risk_pct'])
        budget=self.account_state.equity*kwargs['risk_pct']
        return dict(position_quantity=budget/abs(entry_price-stop_loss),risk_budget_usd=budget,
                    actual_stop_risk_usd=budget,selected_leverage=2,is_liquidation_safe=True,
                    rejection_reason='',required_margin_usd=self.margin)
    def update_account_state(self,**kwargs):
        for k,v in kwargs.items():setattr(self.account_state,k,v)
    def record_trade_result(self,pnl): pass


def z(identity,role='SUPPORT',low=90,high=97):
    return dict(algorithm='PURE',zone_id=f'PPA:1D:LONG:BULLISH:{identity}:19',
                role=role,low=float(low),high=float(high),
                core_low=float(low),core_high=float(high),
                wick_low=float(low-4),wick_high=float(high+4),
                source_tf='1D',event='CREATE',timestamp=T0,confirmed_at=T0)


def snap(zones,at=T0,close=105):
    return NativeZoneSnapshot(at,float(close),10.0,tuple(zones))


def test_each_native_zone_posts_independent_gtc_no_day_to_day_reselection():
    e=Native1DSRPassiveLimit(risk_manager=FixedFakeRisk(margin=1000))
    first,second=z(1),z(2,low=87,high=94)
    e.on_daily_snapshot(snap([first,second]))
    assert len(e.orders)==2
    assert all(o.status=='PENDING' for o in e.orders.values())
    orig={i:(o.created_at,o.entry_price,o.stop_loss,o.quantity) for i,o in e.orders.items()}
    e.on_daily_snapshot(snap([second],at=T1,close=95))
    assert len(e.orders)==2
    assert {i:(o.created_at,o.entry_price,o.stop_loss,o.quantity) for i,o in e.orders.items()}==orig
    assert e.report()['active_gtc_count']==2


def test_flip_does_not_create_opposite_order_or_cancel_existing_gtc():
    e=Native1DSRPassiveLimit(risk_manager=FixedFakeRisk())
    a=z(1)
    e.on_daily_snapshot(snap([a]))
    pre=next(iter(e.orders.values()))
    flipped=dict(a,role='RESISTANCE',event='FLIP',confirmed_at=T1)
    e.on_daily_snapshot(snap([flipped],at=T1,close=80))
    assert len(e.orders)==1
    assert pre.status=='PENDING' and pre.side=='LONG'
    e.on_daily_snapshot(snap([],at='2024-01-03T23:59:59.999+00:00',close=120))
    assert pre.status=='PENDING'


def test_margin_shortage_is_explicit_rejection_and_never_filled():
    e=Native1DSRPassiveLimit(risk_manager=FixedFakeRisk(margin=7000))
    first,second=z(1),z(2,low=87,high=94)
    e.on_daily_snapshot(snap([first,second]))
    assert e.orders[first['zone_id']].status=='PENDING'
    assert e.orders[second['zone_id']].status=='REJECTED_MARGIN'
    rejected=e.orders[second['zone_id']]
    assert rejected.rejection_reason=='INSUFFICIENT_FREE_MARGIN'
    e.on_execution_bar(dict(open=100,high=105,low=80), timestamp='2024-01-02T00:59:59.999+00:00')
    assert rejected.fill_time is None
    e.on_daily_snapshot(snap([first,second],at=T1,close=105))
    assert e.orders[second['zone_id']] is rejected


def _report_for_stop():
    return {'orders':[dict(order_id='A',zone_id='A',algorithm='LOOKBACK',side='SHORT',
                            status='STOPPED_OUT',entry_price=100.0,stop_loss=110.,
                            wick_boundary=108.,tp1_price=90.,
                            stop_time='2024-02-01T00:59:59.999+00:00',
                            fill_time='2024-01-31T23:59:59.999+00:00',
                            created_at='2024-01-01T23:59:59.999+00:00'),
                      dict(order_id='B',zone_id='A',role='SUPPORT',status='PENDING',
                           created_at='2024-02-02T23:59:59.999+00:00')]}


def _frame(num=72,reclaim=True):
    t=pd.Timestamp('2024-02-01T00:59:59.999+00:00')
    bars=[dict(close_time=t,open=109,high=112,low=107,close=109)]
    for n in range(1,num+1):
        close=99.0 if reclaim and n==5 else 112.0
        low=89.0 if reclaim and n==6 else min(close,110.0)
        bars.append(dict(close_time=t+pd.Timedelta(hours=n),open=110,high=115,
                         low=low,close=close))
    return pd.DataFrame(bars)


def test_stop_path_captures_wick_close_entry_reclaim_and_same_zone_flip():
    r=analyze_native_stop_paths(_report_for_stop(),_frame())
    assert r['stop_count']==1
    s=r['stops'][0]
    assert s['stop_hour']['closed_adverse_to_original_wick'] is True
    assert s['horizons']['6']['complete'] is True
    assert s['horizons']['24']['first_close_reclaimed_entry'] is not None
    assert s['horizons']['24']['subsequently_touched_original_tp1'] is True
    assert s['diagnostic_cohort'].startswith('ENTRY_RECLAIMED')
    assert s['same_zone_opposite_role_events_after_stop'][0]['role']=='SUPPORT'


def test_stop_path_never_invents_missing_history_or_overrides_trade():
    report=_report_for_stop()
    r=analyze_native_stop_paths(report,_frame(num=6,reclaim=False))
    s=r['stops'][0]
    assert s['horizons']['6']['complete'] is True
    assert s['horizons']['24']['complete'] is False
    assert 'first_close_reclaimed_entry' not in s['horizons']['24']
    assert report['orders'][0]['status']=='STOPPED_OUT'
    assert s['diagnostic_cohort']=='INSUFFICIENT_1H_PATH_FOR_CLASSIFICATION'


def test_stop_path_detects_persistent_structural_break():
    r=analyze_native_stop_paths(_report_for_stop(),_frame(num=72,reclaim=False))
    s=r['stops'][0]
    assert s['horizons']['24']['complete']
    assert s['horizons']['24']['max_consecutive_closes_adverse_to_wick']>=3
    assert s['horizons']['24']['first_close_reclaimed_entry'] is None
    assert s['diagnostic_cohort']=='PERSISTENT_BREAK_BEYOND_ORIGINAL_WICK'
