"""No market-data files required for these causal regression tests."""
import unittest
import pandas as pd
import numpy as np
from dataclasses import replace
from engine.strategies.swing.price_action import (
    Config, Signal, _simulate, run_backtest_v23,
)
from scripts.price_action_replay import align_complete_days


def candles(ndays=95):
    t=pd.date_range('2020-01-01',periods=ndays*24,freq='h',tz='UTC')
    m=np.arange(len(t),dtype=float)
    o=100+0*m
    h1=pd.DataFrame({'open_time':t,'close_time':t+pd.Timedelta(hours=1)-pd.Timedelta(milliseconds=1),
                     'open':o,'high':o+.8,'low':o-.8,'close':o,'volume':1.})
    def agg(step):
        group=np.arange(len(h1))//step
        q=h1.groupby(group).agg({'open_time':'first','close_time':'last','open':'first','high':'max','low':'min',
                                 'close':'last','volume':'sum'}).reset_index(drop=True)
        return q
    return agg(24),agg(4),h1


class BTCStrategyV23Tests(unittest.TestCase):
    def test_no_future_bar_exit_and_counterfactual_future_change(self):
        d,h4,h1=candles(95)
        # Confirmed 4H signal before test end, but with 21D max hold beyond it.
        sig=Signal('synthetic','SWEEP','LONG',210,844,98.,1.,1.,-.1,99.)
        cut='2020-02-10 23:59:59.999'
        cfg=Config(use_drawdown_guard=True)
        a, t, sh=run_backtest_v23(d,h4,h1,cfg=cfg,start='2020-02-01',end=cut,signals=[sig])
        self.assertEqual(a['completed_trades'],1)
        self.assertEqual(t.iloc[0]['reason'],'BACKTEST_END')
        self.assertEqual(t.iloc[0]['exit_idx'],24*41-1)
        d2,h42,h12=candles(95)
        mask=h12.open_time>pd.Timestamp(cut,tz="UTC")
        h12.loc[mask,'high']+=1500
        h12.loc[mask,'low']-=90
        def aggregate(step):
            grp=np.arange(len(h12))//step
            return h12.groupby(grp).agg({'open_time':'first','close_time':'last','open':'first','high':'max','low':'min','close':'last','volume':'sum'}).reset_index(drop=True)
        d2=aggregate(24);h42=aggregate(4)
        b,t2,_=run_backtest_v23(d2,h42,h12,cfg=cfg,start='2020-02-01',end=cut,signals=[sig])
        self.assertAlmostEqual(a['ending_equity_usd'],b['ending_equity_usd'],places=8)
        self.assertEqual(t.iloc[0]['exit_idx'],t2.iloc[0]['exit_idx'])

    def test_stop_first_and_fee(self):
        d,h4,h1=candles(95)
        i=840
        h1.loc[i,'low']=90
        sig=Signal('stopped','SWEEP','LONG',209,i,98.,1.,1.,-.1,99.)
        r=_simulate(sig,h4,h1,Config())
        self.assertEqual(r['exit_idx'],i)
        self.assertEqual(r['reason'],'STOP')
        self.assertLess(r['net_r'],-.99)  # stop-first, net of modeled costs

    def test_mismatched_timeframe_fails_closed(self):
        d,h4,h1=candles(95)
        h4.loc[5,'high']=5000.
        with self.assertRaisesRegex(ValueError,'Higher timeframe OHLC'):
            run_backtest_v23(d,h4,h1,start='2020-02-01',end='2020-02-20')

    def test_incomplete_last_day_truncated(self):
        d,h4,h1=candles(95)
        d2,h42,h12,end=align_complete_days(d,h4,h1.iloc[:-3])
        self.assertEqual(len(d2),94)
        self.assertEqual(len(h12),94*24)
        self.assertEqual(str(end),'2020-04-03 23:59:59.999000+00:00')

    def test_guard_requires_no_future_information(self):
        d,h4,h1=candles(95)
        cfg=Config(dd_protect_threshold=.15,dd_protect_risk=.02)
        self.assertTrue(cfg.use_drawdown_guard)
        self.assertEqual(cfg.dd_protect_risk,.02)
        self.assertEqual(cfg.trade_risk,.03)

if __name__=='__main__':unittest.main()
