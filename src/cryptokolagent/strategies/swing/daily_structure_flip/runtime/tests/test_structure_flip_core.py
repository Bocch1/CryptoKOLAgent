"""BTC v34 paper strategy: reproducibility, data-clock, execution, portfolio contracts."""
from __future__ import annotations
import copy
from pathlib import Path
import unittest
import os
import sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from engine.strategies.swing.structure_flip_core import (Complementary1DFlipV34,
      Opportunity, V34Config,utc)
from scripts.backtest_core import run


def sample_hour(iso, op, hi, lo, cl):
    t=utc(iso)
    return dict(open_time=t.isoformat(),close_time=(t+pd.Timedelta(hours=1)-pd.Timedelta(milliseconds=1)).isoformat(),
                open=op,high=hi,low=lo,close=cl)


def manual_order(side='LONG', signal='2024-01-01T23:59:59.999Z'):
    t=utc(signal)
    direction=1 if side=='LONG' else -1
    entry=100.0
    stop=99.0 if side=='LONG' else 101.0
    return Opportunity('test:'+side, 'PURE','PPA:TEST',side,t,t+pd.Timedelta(hours=48),
         99,100,entry,stop,1,100,100,100,
         tuple(entry+direction*x for x in (1,2,3)),'FIXED_R_BENCHMARK',
         original_stop=stop,active_stop=stop)

class TestV34Contracts(unittest.TestCase):
    def test_entry_cannot_collect_same_hour_favorable_wick(self):
        st=Complementary1DFlipV34();o=manual_order()
        st.orders[o.opportunity_id]=o;st.reserved_risk_usd=100;st.reserved_margin_usd=100
        st._last_hour_end=utc('2024-01-01T23:59:59.999Z')
        st.on_hourly_closed_bar(sample_hour('2024-01-02T00:00:00Z',100.5,104,99.5,102))
        self.assertEqual(o.status,'FILLED')
        self.assertEqual(o.hit_tp,[False,False,False])
        st.on_hourly_closed_bar(sample_hour('2024-01-02T01:00:00Z',102,104,101.5,103))
        self.assertEqual(o.status,'CLOSED')
        self.assertTrue(all(o.hit_tp))
        self.assertAlmostEqual(o.gross_r,2.2,places=5)
        self.assertAlmostEqual(st.cash,10000+o.net_r*100,places=5)
        self.assertEqual(st.reserved_margin_usd,0)

    def test_stop_priority_same_entry_hour_and_fee(self):
        st=Complementary1DFlipV34();o=manual_order()
        st.orders[o.opportunity_id]=o;st.reserved_risk_usd=100;st.reserved_margin_usd=100
        st._last_hour_end=utc('2024-01-01T23:59:59.999Z')
        st.on_hourly_closed_bar(sample_hour('2024-01-02T00:00:00Z',100,104,98.0,103))
        self.assertEqual(o.exit_reason,'STOP_OR_PROTECTED')
        self.assertTrue(o.net_r < -1)
        self.assertEqual(o.hit_tp,[False,False,False])

    def test_posting_clock_expiry_and_multiple_pending(self):
        s=Complementary1DFlipV34()
        s._last_hour_end=utc('2024-01-01T23:59:59.999Z')
        a=manual_order();b=manual_order('SHORT');b.opportunity_id='test:second'
        for o in (a,b):
            s.orders[o.opportunity_id]=o;s.reserved_risk_usd+=o.risk_usd;s.reserved_margin_usd+=o.margin_usd
        s.on_hourly_closed_bar(sample_hour('2024-01-02T00:00:00Z',100.2,100.5,100.1,100.2))
        self.assertEqual(a.status,'PENDING');self.assertEqual(b.status,'FILLED')
        for hour in range(1,49):
            t=utc('2024-01-02T00:00:00Z')+pd.Timedelta(hours=hour)
            s.on_hourly_closed_bar(sample_hour(t,100.2,100.5,100.1,100.2))
        self.assertEqual(a.status,'CANCELLED')
        self.assertIn('EXPIRED',a.exit_reason)
        self.assertEqual(b.status,'FILLED')

    def test_noncontiguous_hour_rejected(self):
        s=Complementary1DFlipV34()
        s.on_hourly_closed_bar(sample_hour('2024-01-01T00:00:00Z',100,101,99,100))
        with self.assertRaises(ValueError):
            s.on_hourly_closed_bar(sample_hour('2024-01-01T02:00:00Z',100,101,99,100))

    def test_pure_priority_no_duplicate_and_combined_risk(self):
        at='2024-03-01 23:59:59.999'
        def event(alg, zone, role, low, high, wick_low, wick_high):
            return dict(timestamp=at,zone_id=zone,event='FLIP',role=role,
                        low=low,high=high,wick_low=wick_low,wick_high=wick_high)
        class Stub:
            def __init__(self, event):self.items=[event];self.events=[]
            def update(self, **kwargs):self.events.extend(self.items);return self.items
        e1=event('PURE','PPA:test','SUPPORT',99,100,97.5,101)
        e2=event('LOOKBACK','OBB:duplicate','SUPPORT',99.5,100.5,98,102)
        e3=event('LOOKBACK','OBB:independent','RESISTANCE',128,130,127,132)
        c=V34Config(start='2021-01-01',max_aggregate_risk_fraction=.01)
        st=Complementary1DFlipV34(c)
        st.pure=Stub(e1)
        st.lookback=Stub(e2)
        st._atr_samples=20;st._atr=10
        st._last_hour_end=utc(at)
        st.on_daily_closed_bar(dict(datetime='2024-03-01',close_time=at,
                                    open=110,high=115,low=105,close=110))
        self.assertEqual(len(st.orders),1)
        o=next(iter(st.orders.values()))
        self.assertEqual(o.algorithm,'PURE')
        self.assertTrue(any(a.get('reason')=='SAME_CLOSE_OVERLAP' for a in st.actions))
        # A second, independent rectangle can be detected, but another full
        # 1% allocation cannot be posted when the aggregate risk cap is 1%.
        st2=Complementary1DFlipV34(c)
        st2.pure=Stub(e1);st2.lookback=Stub(e3)
        st2._atr_samples=20;st2._atr=10;st2._last_hour_end=utc(at)
        st2.on_daily_closed_bar(dict(datetime='2024-03-01',close_time=at,
                                    open=110,high=115,low=105,close=110))
        self.assertEqual(len(st2.orders),1)
        self.assertTrue(any(a.get('reason')=='COMBINED_RISK_OR_MARGIN' for a in st2.actions))

    def test_structure_requires_actual_opposite_zone(self):
        from dataclasses import replace
        at='2024-03-01 23:59:59.999'
        e=dict(timestamp=at,zone_id='PPA:test',event='FLIP',role='SUPPORT',
               low=99,high=100,wick_low=97,wick_high=102)
        class Stub:
            def __init__(self, items):self.items=items;self.events=[]
            def update(self,**kw):self.events.extend(self.items);return self.items
        st=Complementary1DFlipV34(V34Config(tp_mode='structure'))
        st.pure=Stub([e]);st.lookback=Stub([])
        st._atr_samples=20;st._atr=10;st._last_hour_end=utc(at)
        st.on_daily_closed_bar(dict(datetime='2024-03-01',close_time=at,
                                    open=110,high=115,low=105,close=110))
        self.assertFalse(st.orders)
        self.assertTrue(any(a.get('reason')=='NO_CONFIRMED_OPPOSING_ZONE' for a in st.actions))

    def test_registry_and_paper_only(self):
        from engine.strategies.swing.registry import build_swing_method,available_swing_methods
        self.assertIn('COMPLEMENTARY_1D_FLIP_V34',available_swing_methods())
        st=build_swing_method('COMPLEMENTARY_1D_FLIP_V34')
        self.assertTrue(st.report()['paper_only'])

class TestHistoricalReproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        here=Path(os.environ.get('CKA_DATA_DIR', 'data/rawdata'))/'strategy-a-v35'
        cls.d=here/'BTC_USDT_PERPETUAL_1d.csv'
        cls.h=here/'BTC_USDT_PERPETUAL_1h.csv'
        if not cls.d.exists() or not cls.h.exists():
            raise unittest.SkipTest('BTC offline CSV fixtures absent')
        cls.daily=pd.read_csv(cls.d)
        cls.hourly=pd.read_csv(cls.h)

    def test_native_event_parity_with_previously_published_data(self):
        from market_structure.price_action import PurePriceActionStream
        from market_structure.order_blocks import OrderBlocksLookbackStream
        p=PurePriceActionStream(rank='LONG',use_body=True,source_tf='1D')
        l=OrderBlocksLookbackStream(length=10,use_body=False,source_tf='1D')
        for r in self.daily.itertuples(index=False):
            kw=dict(open_time=str(r.datetime),close_time=str(r.close_time),open=float(r.open),
                    high=float(r.high),low=float(r.low),close=float(r.close))
            p.update(**kw);l.update(**kw)
        actual=pd.DataFrame([dict(e,algorithm='PURE') for e in p.events] +
                            [dict(e,algorithm='LOOKBACK') for e in l.events])
        expected=pd.read_csv(ROOT/'tests/fixtures/native_1d_event_reference.csv')
        cols=['algorithm','timestamp','zone_id','event','role','low','high','wick_low','wick_high']
        pd.testing.assert_frame_equal(actual[cols].sort_values(cols[:4]).reset_index(drop=True),
            expected[cols].sort_values(cols[:4]).reset_index(drop=True),check_dtype=False)

    def test_identical_replay_and_prefix_invariance(self):
        full=run(self.daily,self.hourly)
        again=run(self.daily,self.hourly)
        self.assertEqual(full['orders'],again['orders'])
        self.assertEqual(full['actions'],again['actions'])
        self.assertEqual(full['completed_count'],21)
        self.assertEqual(full['win_count'],14)
        self.assertAlmostEqual(full['completed_total_net_r'],17.280564023459505,places=6)
        cutoff=utc('2023-12-31T23:59:59.999Z')
        d=self.daily[pd.to_datetime(self.daily.close_time,utc=True)<=cutoff]
        h=self.hourly[pd.to_datetime(self.hourly.close_time,utc=True)<=cutoff]
        early=run(d,h)
        full_actions=[x for x in full['actions'] if utc(x['time'])<=cutoff]
        self.assertEqual(full_actions,early['actions'])
        # Completed trades before prefix cutoff cannot change when later history appended.
        done=lambda r:[(o['id'],o['net_r']) for o in r['orders'] if o['exit_at'] and utc(o['exit_at'])<=cutoff and o['status']=='CLOSED']
        self.assertEqual(done(full),done(early))

if __name__=='__main__':unittest.main()
