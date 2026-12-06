"""v23.57: account-initial R and conservative three-tranche 1H execution."""
from __future__ import annotations
from dataclasses import replace
from types import SimpleNamespace
import pytest
from engine.strategies.swing.exit_policy import NativePassiveExitPolicy
from engine.strategies.swing.native_1d_sr_passive_limit import Native1DSRPassiveLimit
from cryptokolagent.strategies.swing.native_sr_passive.screener import NativeZoneSnapshot

DAY1='2024-01-02T23:59:59.999+00:00'
DAY2='2024-01-03T23:59:59.999+00:00'


def z(role='SUPPORT'):
    return dict(algorithm='PURE', zone_id='PPA:1D:LONG:BULLISH:7:17',
                role=role, low=95.0, high=97.0, core_low=95.0,
                core_high=97.0, wick_low=90.0, wick_high=100.0,
                source_tf='1D', event='CREATE', timestamp=DAY1, confirmed_at=DAY1)


def snap(time=DAY1, close=102):
    return NativeZoneSnapshot(time, close, 10.0, (z(),))


class FakeRisk:
    def __init__(self, equity=10000):
        self.account_state=SimpleNamespace(equity=float(equity), available_balance=float(equity))
        self.policy=SimpleNamespace(max_open_risk_fraction=.05)
        self.calls=[]
        self.pnl=[]
    def calculate_position(self, entry_price, stop_loss, action, style, **kw):
        budget=self.account_state.equity * kw['risk_pct']
        self.calls.append((budget, kw['risk_pct']))
        return dict(position_quantity=budget / abs(entry_price-stop_loss),
                    risk_budget_usd=budget, actual_stop_risk_usd=budget,
                    selected_leverage=1, is_liquidation_safe=True, rejection_reason='')
    def update_account_state(self, **values):
        for key, value in values.items():
            setattr(self.account_state, key, value)
    def record_trade_result(self, pnl):
        self.pnl.append(pnl)


def fill(eng):
    order=next(iter(eng.orders.values()))
    eng.on_execution_bar(dict(open=102, high=103, low=96),timestamp='2024-01-03T00:59:59.999+00:00')
    assert order.status=='FILLED'
    return order


def test_tp1_20_tp2_40_tp3_40_correct_net_r():
    eng=Native1DSRPassiveLimit(risk_manager=FakeRisk())
    eng.on_daily_snapshot(snap())
    order=fill(eng)
    d=order.entry_price - order.stop_loss
    assert order.risk_budget_usd == pytest.approx(300)
    assert order.tp1_price == pytest.approx(order.entry_price+d)
    assert order.tp2_price == pytest.approx(order.entry_price+2*d)
    assert order.tp3_price == pytest.approx(order.entry_price+3*d)
    assert order.protected_stop == pytest.approx(order.entry_price-0.1*d)
    assert order.tp2_protected_stop == pytest.approx(order.entry_price+0.9*d, abs=.011)
    eng.on_execution_bar(dict(open=103, high=order.tp1_price+0.1, low=102),
                         timestamp='2024-01-03T01:59:59.999+00:00')
    assert order.status=='FILLED' and order.tp1_time
    assert order.remaining_quantity == pytest.approx(order.quantity*.8, rel=1e-5)
    assert order.active_stop == order.protected_stop
    eng.on_execution_bar(dict(open=110, high=order.tp2_price+1, low=109),
                         timestamp='2024-01-03T02:59:59.999+00:00')
    assert order.status == 'FILLED' and order.tp2_time
    assert order.remaining_quantity == pytest.approx(order.quantity*.4, rel=1e-5)
    assert order.active_stop == order.tp2_protected_stop
    eng.on_execution_bar(dict(open=order.tp2_price, high=order.tp3_price+1,
                              low=order.tp2_price-.1),
                         timestamp='2024-01-03T03:59:59.999+00:00')
    assert order.status=='TAKE_PROFIT_3' and order.tp3_time
    assert order.realized_pnl_usd>0 and 2.05 < order.net_r < 2.21
    rep=eng.report()
    assert rep['completed_trade_count']==1 and rep['completed_trade_win_rate']==1
    assert rep['fixed_1r_usd']==300
    assert rep['ending_equity_usd']>10000


def test_partial_tp_then_protected_stop_wins_after_fee():
    eng=Native1DSRPassiveLimit(risk_manager=FakeRisk())
    eng.on_daily_snapshot(snap())
    order=fill(eng)
    eng.on_execution_bar(dict(open=102,high=order.tp1_price+0.01,low=101),
                         timestamp='2024-01-03T01:59:59.999+00:00')
    eng.on_execution_bar(dict(open=101,high=102,low=order.protected_stop-0.01),
                         timestamp='2024-01-03T02:59:59.999+00:00')
    assert order.status=='PROTECTION_STOP'
    assert order.net_r is not None and 0.06 < order.net_r < 0.14
    assert eng.report()['win_count']==1


def test_same_hour_tp_stop_ambiguous_is_stop_first():
    eng=Native1DSRPassiveLimit(risk_manager=FakeRisk())
    eng.on_daily_snapshot(snap())
    order=next(iter(eng.orders.values()))
    eng.on_execution_bar(dict(open=102,high=order.tp2_price+1,low=order.stop_loss-1),
                         timestamp='2024-01-03T00:59:59.999+00:00')
    assert order.status=='STOPPED_OUT' and order.tp1_time is None
    assert order.realized_pnl_usd<0 and order.net_r<0


def test_tp1_protective_stop_not_retroactive_same_hour():
    eng=Native1DSRPassiveLimit(risk_manager=FakeRisk())
    eng.on_daily_snapshot(snap())
    order=fill(eng)
    eng.on_execution_bar(dict(open=102,high=order.tp1_price+0.1,low=order.protected_stop-0.2),
                         timestamp='2024-01-03T01:59:59.999+00:00')
    assert order.status=='FILLED' and order.tp1_time
    eng.on_execution_bar(dict(open=100,high=102,low=order.protected_stop-0.1),
                         timestamp='2024-01-03T02:59:59.999+00:00')
    assert order.status=='PROTECTION_STOP'


def test_fixed_initial_r_after_equity_increases_or_decreases():
    risk=FakeRisk()
    eng=Native1DSRPassiveLimit(risk_manager=risk)
    eng.on_daily_snapshot(snap())
    old=next(iter(eng.orders.values()))
    assert old.risk_budget_usd==300
    # A previously posted GTC order is immutable. Different native zones get
    # newly sized orders whose dollar risk still equals 3% of INITIAL equity.
    risk.account_state.equity=8000
    risk.account_state.available_balance=8000
    other=z();other['zone_id']='PPA:1D:LONG:BULLISH:8:18'
    eng.on_daily_snapshot(NativeZoneSnapshot(DAY2,102,10.,(other,)))
    assert risk.calls[-1][1] == pytest.approx(300/8000)
    assert eng.orders[other['zone_id']].risk_budget_usd == pytest.approx(300)
    assert old.created_at==DAY1
    risk.account_state.equity=12500
    risk.account_state.available_balance=12500
    third=z();third['zone_id']='PPA:1D:LONG:BULLISH:9:19'
    eng.on_daily_snapshot(NativeZoneSnapshot('2024-01-04T23:59:59.999+00:00',102,10.,(third,)))
    assert risk.calls[-1][1] == pytest.approx(300/12500)
    assert eng.orders[third['zone_id']].risk_budget_usd == pytest.approx(300)


def test_three_tp_levels_not_optional_native_target():
    eng=Native1DSRPassiveLimit(risk_manager=FakeRisk(),
          exit_policy=NativePassiveExitPolicy(tp1_r=1, tp1_fraction=.25,
                                              tp2_r=2.5, tp2_fraction=.35, tp3_r=4))
    eng.on_daily_snapshot(snap())
    o=next(iter(eng.orders.values()))
    d=abs(o.entry_price-o.stop_loss)
    assert o.optional_native_target is None
    assert o.tp2_price == pytest.approx(o.entry_price + 2.5*d)
    assert o.tp1_fraction == .25
    assert o.tp2_fraction == .35
    assert o.tp3_price == pytest.approx(o.entry_price + 4*d)


def test_real_risk_manager_does_not_use_5_percent_open_cap(monkeypatch):
    # Load the actual user's RiskManager rather than only a stubbed facade.
    # Never import a sibling test module as a top-level package: under pytest's
    # importlib import mode on Windows that module name is not on sys.path.
    import importlib.util
    import sys
    import types
    from pathlib import Path
    import config
    fake=types.ModuleType('config.settings')
    fake.settings=types.SimpleNamespace(
        MAX_LEVERAGE=3, RISK_PER_TRADE_PERCENT=1.0,
        MAX_OPEN_RISK_PERCENT=5.0, MAX_DAILY_LOSS_PERCENT=5.0,
        MAX_MARGIN_FRACTION=0.5, MAX_POSITION_NOTIONAL_MULTIPLE=3.0)
    monkeypatch.setitem(sys.modules,'config.settings',fake)
    p=(Path(__file__).resolve().parents[1] / 'src' / 'cryptokolagent' / 'risk' / 'portfolio_limits.py')
    spec=importlib.util.spec_from_file_location('_native_risk_test_v2357',p)
    rm=importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules,spec.name,rm)
    spec.loader.exec_module(rm)
    risk=rm.RiskManager(account_equity=10000,
        policy=rm.RiskPolicy(max_open_risk_fraction=.05, max_daily_loss_fraction=.05,
                             max_margin_fraction=.5),
        instrument=rm.InstrumentSpec(max_leverage=3),
        cost_model=rm.CostModel())
    eng=Native1DSRPassiveLimit(risk_manager=risk)
    native_risk=eng.planner.risk_manager
    assert native_risk is not risk
    assert native_risk.account_state is not risk.account_state
    assert risk.policy.max_open_risk_fraction == .05
    assert native_risk.policy.max_open_risk_fraction == 1
    assert native_risk.policy.max_daily_loss_fraction == 1
    assert native_risk.policy.max_margin_fraction == 1
    eng.on_daily_snapshot(snap())
    o=next(iter(eng.orders.values()))
    assert o.status=='PENDING'
    assert o.risk_budget_usd==pytest.approx(300)
    assert o.estimated_stop_risk_usd <= 300
    assert o.leverage<=o.diagnostics['risk_metrics']['max_safe_leverage']
    # Subsequent drawdown retains the initial $300 risk budget (not $240).
    native_risk.update_account_state(equity=8000,available_balance=8000)
    eng.on_daily_snapshot(snap(DAY2))
    assert next(iter(eng.orders.values())).risk_budget_usd==pytest.approx(300)


def test_tp1_partial_booked_but_trade_not_yet_completed():
    risk=FakeRisk()
    eng=Native1DSRPassiveLimit(risk_manager=risk)
    eng.on_daily_snapshot(snap())
    o=fill(eng)
    eng.on_execution_bar(dict(open=102,high=o.tp1_price+.01,low=101),
        timestamp='2024-01-03T01:59:59.999+00:00')
    rep=eng.report()
    assert o.status=='FILLED' and o.booked_pnl_usd==pytest.approx(o.tp1_realized_pnl_usd)
    assert rep['completed_trade_count']==0
    assert rep['completed_trade_win_rate'] is None
    assert rep['open_position_realized_partial_pnl_usd'] > 0
    assert rep['ending_equity_usd'] == pytest.approx(10000+o.tp1_realized_pnl_usd)
    eng.on_execution_bar(dict(open=101,high=103,low=o.protected_stop-.01),
        timestamp='2024-01-03T02:59:59.999+00:00')
    assert o.status=='PROTECTION_STOP'
    assert eng.report()['ending_equity_usd'] == pytest.approx(10000+o.realized_pnl_usd)
    assert o.booked_pnl_usd==pytest.approx(o.realized_pnl_usd)
