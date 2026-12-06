"""Run from project root: python -m pytest tests/test_native_daily_geometry.py -q"""
import math
import pandas as pd
from tests.references.pure_price_action import generate_events as old_pure
from tests.references.order_blocks import generate_lookback_events as old_lookback
from cryptokolagent.analysis.market_structure.price_action import generate_events as new_pure
from cryptokolagent.analysis.market_structure.order_blocks import generate_lookback_events as new_lookback


def candles():
    rows=[]
    for i in range(240):
        c=100+0.13*i+14*math.sin(i*0.23)
        op=c-1.3*math.cos(i*0.41)
        rows.append(dict(datetime=f'{(pd.Timestamp("2022-01-01")+pd.Timedelta(days=i)).date()} 00:00:00',
            close_time=f'{(pd.Timestamp("2022-01-01")+pd.Timedelta(days=i)).date()} 23:59:59',
            open=op, close=c, low=min(op,c)-2.5, high=max(op,c)+2.5))
    return pd.DataFrame(rows)


def check(a,b):
    assert len(a)==len(b)
    old_keys=('timestamp','zone_id','event','role','rank','zone_type','low','high','source_tf',
              'origin_at','created_at','source_origin_index','source_created_index')
    for x,y in zip(a,b):
        assert {k:x[k] for k in old_keys}=={k:y[k] for k in old_keys}
        assert y['wick_low'] <= y['core_low'] <= y['core_high'] <= y['wick_high']
        assert y['structural_low']==y['wick_low']
        assert y['structural_high']==y['wick_high']

def test_pure_native_lifecycle_unchanged():
    f=candles();check(old_pure(f,rank='LONG',source_tf='1D'),new_pure(f,rank='LONG',source_tf='1D'))

def test_lookback_native_lifecycle_unchanged():
    f=candles();check(old_lookback(f,length=10,source_tf='1D'),new_lookback(f,length=10,source_tf='1D'))

def test_pure_full_candle_mode_lifecycle_unchanged():
    f=candles();check(old_pure(f,rank='LONG',use_body=False,source_tf='1D'),new_pure(f,rank='LONG',use_body=False,source_tf='1D'))


def test_origin_wick_geometry():
    from cryptokolagent.analysis.market_structure.price_action import PurePriceActionStream
    s=PurePriceActionStream(rank='LONG',use_body=True,source_tf='1D')
    for i,(o,h,l,c) in enumerate(((100,108,97,104),(104,112,99,101),(101,110,94,105),(105,120,100,110))):
        s.update(open_time=f'2022-01-0{i+1} 00:00:00',close_time=f'2022-01-0{i+1} 23:59:59',open=o,high=h,low=l,close=c)
    z=s._make_zone(3,0,'bullish')
    assert z is not None
    assert z.core_low == 101 and z.core_high == 104
    assert z.wick_low == 99 and z.wick_high == 112
    assert z.low == 101 and z.high == 104
