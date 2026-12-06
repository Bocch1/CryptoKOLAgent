from decimal import Decimal as D
import unittest
from cryptokolagent.analysis.market_structure.zone_geometry import (
    Candle, zone_geometry, structural_stop, size_at_fixed_equity_risk
)


class GeometryAndRiskTests(unittest.TestCase):
    def test_body_and_wicks_differ(self):
        z = zone_geometry(Candle.from_ohlc('60606.3', '61297', '58900', '60293.2'))
        self.assertEqual((z.core_low, z.core_high), (D('60293.2'), D('60606.3')))
        self.assertEqual((z.full_low, z.full_high), (D('58900'), D('61297')))
        self.assertEqual(structural_stop('LONG', z, buffer_price='50').stop, D('58850'))
        self.assertEqual(structural_stop('SHORT', z, buffer_price='50').stop, D('61347'))

    def test_multicandle_structure_extend(self):
        z = zone_geometry(Candle.from_ohlc('100', '110', '90', '105'))
        self.assertEqual(structural_stop('LONG', z, structure_low='87', buffer_price='1').stop, D('86'))
        self.assertEqual(structural_stop('SHORT', z, structure_high='113', buffer_price='1').stop, D('114'))

    def test_three_percent_account_loss(self):
        p = size_at_fixed_equity_risk(side='LONG', equity='10000', entry='100000',
                                      stop='98500', leverage='5')
        self.assertEqual(p.risk_budget, D('300.00'))
        self.assertEqual(p.notional, D('20000'))
        self.assertEqual(p.margin, D('4000'))
        self.assertEqual(p.expected_stop_loss_including_estimated_costs, D('300.00'))

    def test_costs_reduce_notional(self):
        p = size_at_fixed_equity_risk(side='SHORT', equity='10000', entry='100000',
                                      stop='102000', leverage='5',
                                      estimated_round_trip_cost_fraction='0.001')
        self.assertAlmostEqual(float(p.expected_stop_loss_including_estimated_costs), 300.0, places=8)
        self.assertLess(p.notional, D('15000'))

    def test_auto_leverage(self):
        p = size_at_fixed_equity_risk(side='LONG', equity='10000', entry='100000', stop='98500')
        self.assertEqual(p.leverage, D(2))

    def test_invalid_geometry_or_no_buffer(self):
        z = zone_geometry(Candle.from_ohlc('100', '110', '90', '105'))
        with self.assertRaises(ValueError):
            structural_stop('LONG', z)
        with self.assertRaises(ValueError):
            size_at_fixed_equity_risk(side='LONG', equity='10000', entry='100', stop='101', leverage='3')
        with self.assertRaises(ValueError):
            size_at_fixed_equity_risk(side='LONG', equity='10000', entry='100', stop='99', leverage='1')


if __name__ == '__main__':
    unittest.main()
