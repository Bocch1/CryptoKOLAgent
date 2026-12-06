"""v23.58: passive entry-hour OHLC ambiguity and unfilled-position accounting.

Only 1D native zones and 1H candle execution; no external data or network.
"""
from types import SimpleNamespace
import pytest

from engine.strategies.swing.native_1d_sr_passive_limit import Native1DSRPassiveLimit
from cryptokolagent.strategies.swing.native_sr_passive.screener import NativeZoneSnapshot

T0 = '2024-01-01T23:59:59.999+00:00'
T1 = '2024-01-02T00:59:59.999+00:00'
T2 = '2024-01-02T01:59:59.999+00:00'

class Risk:
    def __init__(self):
        self.account_state = SimpleNamespace(equity=10000., available_balance=10000.)
    def calculate_position(self, entry_price, stop_loss, action, style, **kw):
        budget = self.account_state.equity * kw['risk_pct']
        return dict(position_quantity=budget / abs(entry_price - stop_loss),
                    risk_budget_usd=budget, actual_stop_risk_usd=budget,
                    selected_leverage=1, is_liquidation_safe=True, rejection_reason='')
    def update_account_state(self, **kw):
        for key, value in kw.items(): setattr(self.account_state, key, value)
    def record_trade_result(self, pnl):
        pass


def method(side):
    role = 'SUPPORT' if side == 'LONG' else 'RESISTANCE'
    zone = dict(algorithm='PURE', zone_id='PPA:1D:LONG:BULLISH:7:17',
                role=role, low=95.0 if side == 'LONG' else 105.0,
                high=97.0 if side == 'LONG' else 107.0,
                core_low=95.0 if side == 'LONG' else 105.0,
                core_high=97.0 if side == 'LONG' else 107.0,
                wick_low=90.0 if side == 'LONG' else 102.0,
                wick_high=100.0 if side == 'LONG' else 112.0,
                source_tf='1D', event='CREATE', timestamp=T0, confirmed_at=T0)
    e = Native1DSRPassiveLimit(risk_manager=Risk())
    e.on_daily_snapshot(NativeZoneSnapshot(T0, 102.0 if side == 'LONG' else 100.0,
                                            10.0, (zone,)))
    o = next(iter(e.orders.values()))
    assert o.status == 'PENDING'
    return e, o


@pytest.mark.parametrize('side', ['LONG','SHORT'])
def test_unfilled_orders_do_not_have_open_position_quantity(side):
    e,o=method(side)
    assert o.quantity > 0
    assert o.remaining_quantity == 0
    assert e.report()['orders'][0]['remaining_quantity'] == 0

@pytest.mark.parametrize('side', ['LONG','SHORT'])
def test_new_fill_cannot_use_favorable_prefill_high_or_low_as_tp(side):
    e,o=method(side)
    # This single 1H candle could reach all three TPs BEFORE it touches
    # the entry limit. Treating TP3 as realized is an OHLC ordering error.
    if side == 'LONG':
        bar=dict(open=102.0, high=o.tp3_price+1.0, low=o.entry_price-0.01,
                 close=o.entry_price)
    else:
        bar=dict(open=100.0, high=o.entry_price+0.01, low=o.tp3_price-1.0,
                 close=o.entry_price)
    e.on_execution_bar(bar, timestamp=T1)
    assert o.status == 'FILLED' and o.fill_time == T1
    assert o.remaining_quantity == pytest.approx(o.quantity)
    assert o.tp1_time is o.tp2_time is o.tp3_time is None
    assert o.realized_pnl_usd == 0
    assert e.report()['tp1_hit_count'] == 0
    # From the next hour, all targets may be realized if prices touch.
    if side == 'LONG':
        next_bar=dict(open=o.entry_price, high=o.tp3_price+1.0, low=o.entry_price)
    else:
        next_bar=dict(open=o.entry_price, high=o.entry_price, low=o.tp3_price-1.0)
    e.on_execution_bar(next_bar, timestamp=T2)
    assert o.status == 'TAKE_PROFIT_3'
    assert o.tp1_time == o.tp2_time == o.tp3_time == T2


@pytest.mark.parametrize('side', ['LONG','SHORT'])
def test_new_fill_same_hour_adverse_stop_keeps_stop_first(side):
    e,o=method(side)
    if side == 'LONG':
        bar=dict(open=102.0, high=o.tp3_price+1, low=o.stop_loss-1)
    else:
        bar=dict(open=100.0, high=o.stop_loss+1, low=o.tp3_price-1)
    e.on_execution_bar(bar, timestamp=T1)
    assert o.status == 'STOPPED_OUT'
    assert o.tp1_time is o.tp2_time is o.tp3_time is None
    assert o.remaining_quantity == 0
    assert o.realized_pnl_usd < 0
