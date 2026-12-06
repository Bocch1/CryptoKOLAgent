"""Regression for zone-order intent selection without stale risk reservations."""
from __future__ import annotations
from types import SimpleNamespace
from engine.strategies.swing.native_1d_sr_passive_limit import Native1DSRPassiveLimit
from cryptokolagent.strategies.swing.native_sr_passive.screener import NativeZoneSnapshot

T1='2024-01-02T23:59:59.999+00:00'
T2='2024-01-03T23:59:59.999+00:00'
T3='2024-01-04T23:59:59.999+00:00'

def zone(alg, role, lo, hi, wick_lo, wick_hi):
    return dict(algorithm=alg, zone_id=('PPA:1D:LONG:BULLISH:7:17' if alg == 'PURE'
                 else 'OBB:1D:LOOKBACK_10:BEARISH:7:17'), role=role,
                low=lo, high=hi, core_low=lo if alg=='PURE' else lo+1,
                core_high=hi if alg=='PURE' else hi-1,
                wick_low=wick_lo, wick_high=wick_hi, source_tf='1D',
                event='CREATE', timestamp='2024-01-01T23:59:59.999+00:00',
                confirmed_at='2024-01-01T23:59:59.999+00:00')

SUPPORT=zone('PURE','SUPPORT',95,97,90,100)
RESISTANCE=zone('LOOKBACK','RESISTANCE',110,116,110,116)

def snap(t, close, zones=(SUPPORT,RESISTANCE)):
    return NativeZoneSnapshot(t, close, 10.0, tuple(zones))

class FakeRisk:
    def __init__(self):
        self.account_state=SimpleNamespace(equity=10000.0)
        self.policy=SimpleNamespace(max_open_risk_fraction=0.05)
        self.calls=[]
    def calculate_position(self, entry_price, stop_loss, action, style, **kwargs):
        self.calls.append((entry_price, action, float(self.account_state.equity)))
        risk=self.account_state.equity * kwargs["risk_pct"]
        assert kwargs['risk_pct'] > 0 and kwargs['require_full_risk_budget'] is True
        return dict(position_quantity=risk / abs(entry_price-stop_loss),
                    risk_budget_usd=risk, actual_stop_risk_usd=risk,
                    selected_leverage=1, is_liquidation_safe=True, rejection_reason='')

def test_two_native_zone_orders_posted_without_daily_rotation():
    engine=Native1DSRPassiveLimit(risk_manager=FakeRisk())
    engine.on_daily_snapshot(snap(T1, 102))
    long=next(x for x in engine.orders.values() if x.side=='LONG')
    short=next(x for x in engine.orders.values() if x.side=='SHORT')
    assert long.status==short.status=='PENDING'
    entry_times=(long.created_at,short.created_at)
    engine.on_daily_snapshot(snap(T2,108))
    assert (long.status,short.status)==('PENDING','PENDING')
    assert (long.created_at,short.created_at)==entry_times
    assert engine.report()['posting_policy'].startswith('ONE_NATIVE_ZONE_ONE_GTC_ORDER')


def test_filled_order_does_not_disarm_another_submitted_order():
    engine=Native1DSRPassiveLimit(risk_manager=FakeRisk())
    engine.on_daily_snapshot(snap(T1, 102))
    long=next(x for x in engine.orders.values() if x.side=='LONG')
    short=next(x for x in engine.orders.values() if x.side=='SHORT')
    engine.on_execution_bar({'open':102,'high':105,'low':96},
                            timestamp='2024-01-03T00:59:59.999+00:00')
    assert long.status=='FILLED' and short.status=='PENDING'
    engine.on_daily_snapshot(snap(T2,108))
    assert short.status=='PENDING'
    engine.on_execution_bar({'open':108,'high':112,'low':105},
                            timestamp='2024-01-04T00:59:59.999+00:00')
    assert short.status=='FILLED'


def test_both_funded_limits_can_fill_in_one_hour():
    engine=Native1DSRPassiveLimit(risk_manager=FakeRisk())
    engine.on_daily_snapshot(snap(T1, 102))
    long=next(x for x in engine.orders.values() if x.side=='LONG')
    short=next(x for x in engine.orders.values() if x.side=='SHORT')
    engine.on_execution_bar({'open':102,'high':112,'low':96},
                            timestamp='2024-01-03T00:59:59.999+00:00')
    assert long.status==short.status=='FILLED'
    assert long.fill_time==short.fill_time


def test_gtc_no_repricing_when_equity_changes():
    risk=FakeRisk()
    engine=Native1DSRPassiveLimit(risk_manager=risk)
    engine.on_daily_snapshot(snap(T1,102))
    old=next(x for x in engine.orders.values() if x.side=='LONG')
    assert old.risk_budget_usd==300
    risk.account_state.equity=8000
    engine.on_daily_snapshot(snap(T2,108))
    assert engine.orders[old.zone_id] is old
    assert old.risk_budget_usd==300 and old.created_at==T1
