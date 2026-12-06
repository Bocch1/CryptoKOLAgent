"""Synthetic causality/geometry regression for the native Swing three-TP method.

No dependency on another pytest module's import path; no network access.
"""
from types import SimpleNamespace
import pytest
from engine.strategies.swing.exit_policy import NativePassiveExitPolicy
from engine.strategies.swing.native_1d_sr_passive_limit import Native1DSRPassiveLimit
from cryptokolagent.strategies.swing.native_sr_passive.screener import NativeZoneSnapshot

T0='2024-01-02T23:59:59.999+00:00'
T1='2024-01-03T00:59:59.999+00:00'
T2='2024-01-03T01:59:59.999+00:00'
T3='2024-01-03T02:59:59.999+00:00'
T4='2024-01-03T03:59:59.999+00:00'


class Risk:
    def __init__(self):
        self.account_state=SimpleNamespace(equity=10000.,available_balance=10000.)
        self.pnl=[]
    def calculate_position(self,entry_price,stop_loss,action,style,**kw):
        budget=self.account_state.equity*kw['risk_pct']
        return dict(position_quantity=budget/abs(entry_price-stop_loss),
                    risk_budget_usd=budget,actual_stop_risk_usd=budget,
                    selected_leverage=2,is_liquidation_safe=True,rejection_reason='')
    def update_account_state(self,**kw):
        for k,v in kw.items(): setattr(self.account_state,k,v)
    def record_trade_result(self,pnl): self.pnl.append(pnl)


def eng(side='LONG'):
    role='SUPPORT' if side=='LONG' else 'RESISTANCE'
    zone=dict(algorithm='PURE',zone_id='PPA:1D:LONG:BULLISH:7:17',role=role,
              low=95.,high=97.,core_low=95.,core_high=97.,wick_low=90.,wick_high=100.,
              source_tf='1D',event='CREATE',timestamp=T0,confirmed_at=T0)
    r=Native1DSRPassiveLimit(risk_manager=Risk())
    close=102. if side=='LONG' else 90.
    r.on_daily_snapshot(NativeZoneSnapshot(T0,close,10.,(zone,)))
    order=next(iter(r.orders.values()))
    assert order.status=='PENDING'
    if side=='LONG':
        r.on_execution_bar(dict(open=102,low=96,high=103),timestamp=T1)
    else:
        r.on_execution_bar(dict(open=90,low=89.5,high=96),timestamp=T1)
    assert order.status=='FILLED' and order.tp1_time is None
    return r,order


def test_default_policy_three_tranches_and_gross_math():
    p=NativePassiveExitPolicy()
    assert (p.tp1_r,p.tp2_r,p.tp3_r)==(1.,2.,3.)
    assert (p.tp1_fraction,p.tp2_fraction,p.tp3_fraction)==pytest.approx((.2,.4,.4))
    assert sum([p.tp1_r*p.tp1_fraction,p.tp2_r*p.tp2_fraction,p.tp3_r*p.tp3_fraction])==pytest.approx(2.2)


@pytest.mark.parametrize('params',[
    dict(tp1_fraction=.9,tp2_fraction=.2),
    dict(tp1_fraction=0),
    dict(tp3_r=1.9),
    dict(tp2_protected_stop_r=1.2),
    dict(tp1_r=float('nan')),
])
def test_policy_rejects_inconsistent_tranches(params):
    with pytest.raises(ValueError): NativePassiveExitPolicy(**params)


def test_tp2_protection_catches_reversal_and_books_each_tranche_once():
    e,o=eng()
    d=o.entry_price-o.stop_loss
    e.on_execution_bar(dict(open=102,low=101,high=o.tp1_price+.01),timestamp=T2)
    assert o.tp1_time==T2 and o.tp2_time is None
    first=o.booked_pnl_usd
    assert o.remaining_quantity==pytest.approx(o.quantity*.8,rel=1e-5)
    e.on_execution_bar(dict(open=o.tp1_price,low=o.tp1_price-.01,high=o.tp2_price+.01),timestamp=T3)
    assert o.tp2_time==T3 and o.status=='FILLED'
    assert o.remaining_quantity==pytest.approx(o.quantity*.4,rel=1e-5)
    assert o.active_stop==o.tp2_protected_stop
    assert o.tp2_protected_stop==pytest.approx(o.entry_price+.9*d,abs=.011)
    after_tp2=o.booked_pnl_usd
    assert after_tp2>first
    e.on_execution_bar(dict(open=o.tp2_price,low=o.tp2_protected_stop-.01,high=o.tp2_price+.01),timestamp=T4)
    assert o.status=='PROTECTION_STOP' and o.tp3_time is None
    assert 1.25<o.net_r<1.37
    assert o.booked_pnl_usd==pytest.approx(o.realized_pnl_usd)
    assert e.report()['completed_trade_count']==1
    assert e.report()['tp2_hit_count']==1
    assert e.report()['tp3_hit_count']==0
    assert e.report()['theoretical_full_tp_gross_r']==pytest.approx(2.2)


def test_three_targets_crossed_in_one_hour_without_active_stop_touch():
    e,o=eng()
    e.on_execution_bar(dict(open=102,low=101,high=o.tp3_price+.01),timestamp=T2)
    assert o.status=='TAKE_PROFIT_3'
    assert o.tp1_time==o.tp2_time==o.tp3_time==T2
    assert o.remaining_quantity==0
    assert 2.05<o.net_r<2.21
    assert e.report()['tp3_hit_count']==1
    assert e.report()['completed_trade_count']==1


def test_same_hour_stop_takes_priority_over_all_three_tp_levels():
    e,o=eng()
    e.on_execution_bar(dict(open=102,low=o.stop_loss-.01,high=o.tp3_price+.01),timestamp=T2)
    assert o.status=='STOPPED_OUT'
    assert not o.tp1_time and not o.tp2_time and not o.tp3_time
    assert o.net_r<0


def test_short_side_targets_and_progressive_stop():
    e,o=eng('SHORT')
    d=o.stop_loss-o.entry_price
    assert o.tp1_price==pytest.approx(o.entry_price-d,abs=.011)
    assert o.tp2_price==pytest.approx(o.entry_price-2*d,abs=.011)
    assert o.tp3_price==pytest.approx(o.entry_price-3*d,abs=.011)
    assert o.protected_stop==pytest.approx(o.entry_price+.1*d,abs=.011)
    assert o.tp2_protected_stop==pytest.approx(o.entry_price-.9*d,abs=.011)
    e.on_execution_bar(dict(open=90,high=91,low=o.tp1_price-.01),timestamp=T2)
    assert o.tp1_time and o.status=='FILLED'
    e.on_execution_bar(dict(open=o.tp1_price,high=o.tp1_price+.01,low=o.tp2_price-.01),timestamp=T3)
    assert o.tp2_time and o.status=='FILLED'
    e.on_execution_bar(dict(open=o.tp2_price,high=o.tp2_price+.01,low=o.tp3_price-.01),timestamp=T4)
    assert o.status=='TAKE_PROFIT_3' and o.net_r>2


def test_fixed_r_budget_does_not_compound_after_partial_realization():
    e,o=eng()
    e.on_execution_bar(dict(open=102,low=101,high=o.tp1_price+.01),timestamp=T2)
    assert e.initial_r_usd==300
    assert e.report()['fixed_1r_usd']==300
    assert e.planner.risk_manager.account_state.equity>10000
    assert e.report()['completed_trade_count']==0
