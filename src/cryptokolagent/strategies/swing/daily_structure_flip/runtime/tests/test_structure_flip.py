"""BTC v35: causal participation evidence, regression parity, future prefix."""
import unittest
from pathlib import Path
import os
import sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from engine.strategies.swing.structure_flip import V35Config, Complementary1DFlipV35
from engine.strategies.swing.structure_flip_core import utc
from scripts.backtest import run as run35
from scripts.backtest_core import run as run34
from tests.test_structure_flip_core import manual_order

class TestVolumeDecision(unittest.TestCase):
    def test_lookback_rejects_weak_participation_but_preserves_pure(self):
        st=Complementary1DFlipV35(V35Config(participation_days=5))
        st._prior_day_volumes.extend([100,100,100,100,100]);st._signal_volume=99
        lookback=manual_order();lookback.algorithm='LOOKBACK'
        self.assertFalse(st._allow_new_candidate(lookback,utc('2024-01-02T23:59:59.999Z')))
        self.assertTrue(st._allow_new_candidate(manual_order(),utc('2024-01-02T23:59:59.999Z')))
        st._signal_volume=100
        self.assertTrue(st._allow_new_candidate(lookback,utc('2024-01-02T23:59:59.999Z')))
        self.assertEqual(st.actions[0]['reason'],'V35_LOW_PARTICIPATION')

    def test_denominator_excludes_signal_day_and_does_not_peek(self):
        st=Complementary1DFlipV35(V35Config(participation_days=5))
        st._prior_day_volumes.extend([100,100,100,100,100]);st._signal_volume=99
        o=manual_order();o.algorithm='LOOKBACK'
        t=utc('2024-01-02T23:59:59.999Z')
        a=st._allow_new_candidate(o,t)
        # Changes to observations AFTER signal may never change the signal itself.
        st._signal_volume=101
        b=st._allow_new_candidate(o,t)
        self.assertFalse(a);self.assertTrue(b)
        # Requires current CLOSE; confirmed data never inferred from an intraday bar.
        with self.assertRaises(ValueError):
            st.on_daily_closed_bar(dict(datetime='2024-01-03',close_time='2024-01-03 23:59:59.999',
                                        open=100,high=101,low=99,close=100,volume=float('nan')))

    def test_invalid_hyperparameters_and_registry(self):
        with self.assertRaises(ValueError):V35Config(participation_days=0)
        with self.assertRaises(ValueError):V35Config(minimum_relative_volume=0)
        from engine.strategies.swing.registry import available_swing_methods,build_swing_method
        self.assertIn('COMPLEMENTARY_1D_FLIP_V35',available_swing_methods())
        self.assertTrue(build_swing_method('COMPLEMENTARY_1D_FLIP_V35').report()['paper_only'])

class TestHistoricalEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        here=Path(os.environ.get('CKA_DATA_DIR', 'data/rawdata'))/'strategy-a-v35'
        try:
            cls.d=pd.read_csv(here/'BTC_USDT_PERPETUAL_1d.csv')
            cls.h=pd.read_csv(here/'BTC_USDT_PERPETUAL_1h.csv')
        except FileNotFoundError as exc:
            raise unittest.SkipTest('Run cka-research prepare-frozen first') from exc

    def test_off_switch_exact_v34_parity(self):
        old=run34(self.d,self.h)
        off=run35(self.d,self.h,V35Config(lookback_volume_confirmation=False))
        self.assertEqual(old['orders'],off['orders'])
        self.assertEqual(old['actions'],off['actions'])
        self.assertAlmostEqual(old['completed_total_net_r'],off['completed_total_net_r'],places=8)

    def test_integrated_positive_r_and_prefix_invariance(self):
        full=run35(self.d,self.h)
        self.assertEqual(full['completed_count'],17)
        self.assertEqual(full['win_count'],14)
        self.assertAlmostEqual(full['completed_total_net_r'],21.338228492361026,places=6)
        self.assertEqual(sum(x.get('reason')=='V35_LOW_PARTICIPATION' for x in full['actions']),7)
        cutoff=utc('2023-12-31T23:59:59.999Z')
        prefix=run35(self.d[pd.to_datetime(self.d.close_time,utc=True)<=cutoff],
                     self.h[pd.to_datetime(self.h.close_time,utc=True)<=cutoff])
        self.assertEqual([x for x in full['actions'] if utc(x['time'])<=cutoff],prefix['actions'])
        self.assertEqual([(o['id'],o['net_r']) for o in full['orders'] if o['status']=='CLOSED' and utc(o['exit_at'])<=cutoff],
                         [(o['id'],o['net_r']) for o in prefix['orders'] if o['status']=='CLOSED' and utc(o['exit_at'])<=cutoff])

if __name__=='__main__':unittest.main()
