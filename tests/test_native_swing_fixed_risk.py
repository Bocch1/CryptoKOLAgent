"""Root execution: python -m pytest tests/test_native_swing_fixed_risk.py -q

Isolate settings to test the real RiskManager without changing local .env.
Tests use synthetic prices and are not historical trading assertions.
"""
from __future__ import annotations
import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def manager_module(monkeypatch):
    import config
    fake = types.ModuleType('config.settings')
    fake.settings = types.SimpleNamespace(
        MAX_LEVERAGE=3, RISK_PER_TRADE_PERCENT=1.0,
        MAX_OPEN_RISK_PERCENT=5.0, MAX_DAILY_LOSS_PERCENT=5.0,
        MAX_MARGIN_FRACTION=0.5, MAX_POSITION_NOTIONAL_MULTIPLE=3.0,
    )
    monkeypatch.setitem(sys.modules,'config.settings',fake)
    spec = importlib.util.spec_from_file_location('_tested_risk_manager_2350', (ROOT / 'src' / 'cryptokolagent' / 'risk' / 'portfolio_limits.py'))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules,spec.name,module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def risk(monkeypatch):
    return manager_module(monkeypatch)


def standard(risk, *, equity=10000, policy=None, inst=None, cost=None, balance=None):
    return risk.RiskManager(
        account_equity=equity,
        account_state=risk.AccountState(equity=equity,available_balance=balance),
        instrument=inst or risk.InstrumentSpec(max_leverage=3),
        cost_model=cost or risk.CostModel(maker_fee_rate=0,taker_fee_rate=0,slippage_rate=0),
        policy=policy or risk.RiskPolicy(),
    )


def calc(mgr, *, entry=100, stop=98, action='LONG', strict=True, risk_pct=0.03, confidence=None, style='SWING'):
    return mgr.calculate_position(entry,stop,action,style,
        risk_pct=risk_pct, confidence_score=confidence,
        require_full_risk_budget=strict)


def test_fixed_3_percent_long_and_leverage(risk):
    mgr=standard(risk)
    v=calc(mgr)
    assert v['rejection_reason']==''
    assert v['risk_budget_usd']==300
    assert v['risk_pct']==pytest.approx(.03)
    assert v['actual_stop_risk_usd']==pytest.approx(300,abs=.001)
    assert v['position_quantity']==pytest.approx(150)
    assert v['notional_usd']==pytest.approx(15000)
    assert v['selected_leverage']==3
    assert v['required_margin_usd']==pytest.approx(5000)


def test_short_and_wider_wick_stop_preserves_equity_risk(risk):
    mgr=standard(risk)
    v=calc(mgr,entry=100,stop=110,action='SHORT')
    assert v['rejection_reason']==''
    assert v['actual_stop_risk_usd']==pytest.approx(300,abs=.001)
    assert v['position_quantity']==pytest.approx(30)
    assert v['selected_leverage']==1


def test_tight_stop_rejects_instead_of_silently_sizing_down(risk):
    mgr=standard(risk)
    strict=calc(mgr,stop=99.9)
    legacy=calc(mgr,stop=99.9,strict=False)
    assert strict['rejection_reason']=='FIXED_RISK_LEVERAGE_LIMIT'
    assert legacy['rejection_reason']==''
    assert legacy['actual_stop_risk_usd']<300


def test_costs_included_once_and_quantity_rounding(risk):
    mgr=standard(risk,cost=risk.CostModel())
    v=calc(mgr)
    assert v['rejection_reason']==''
    assert v['estimated_cost_usd']>0
    assert v['actual_stop_risk_usd']<=300.0000001
    assert v['actual_stop_risk_usd']>=300-(.000001*(2+100*.002))-.001
    # expected initial risk includes estimated fees, NOT a second copy of fees
    assert v['risk_amount_usd']+v['estimated_cost_usd']==pytest.approx(v['actual_stop_risk_usd'],abs=.000001)


def test_tier_cap_rejected_not_resized(risk):
    instrument=risk.InstrumentSpec(max_leverage=3,
        margin_tiers=(risk.MarginTier(max_notional_usd=2000,maintenance_margin_rate=.005),))
    v=calc(standard(risk,inst=instrument))
    assert v['rejection_reason']=='FIXED_RISK_TIER_LIMIT'


def test_restricted_available_margin_rejects_not_resizes(risk):
    v=calc(standard(risk,balance=1000))
    assert v['rejection_reason']=='FIXED_RISK_LEVERAGE_LIMIT'


def test_existing_non_native_default_risk_remains_one_percent(risk):
    mgr=standard(risk)
    v=calc(mgr,strict=False,risk_pct=None)
    assert v['risk_budget_usd']==100
    assert v['risk_pct']==pytest.approx(.01)
    assert v['actual_stop_risk_usd']==pytest.approx(100,abs=.001)


def test_explicit_risk_ignores_confidence_multiplier(risk):
    mgr=standard(risk)
    v=calc(mgr,confidence=.1)
    assert v['risk_pct']==pytest.approx(.03)
    assert v['risk_budget_usd']==300
    unforced=calc(mgr,risk_pct=None,strict=False,confidence=.1)
    assert unforced['risk_budget_usd']==55


def test_alternative_percentage_3_dot_zero_means_three_percent(risk):
    mgr=standard(risk)
    v=calc(mgr,risk_pct=3.)
    assert v['risk_budget_usd']==300


def test_planner_passes_strict_native_risk_and_no_double_count():
    source=(ROOT / 'src' / 'cryptokolagent' / 'strategies' / 'swing' / 'trade_planner.py').read_text(encoding='utf-8')
    tree=ast.parse(source)
    calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call)
           and isinstance(node.func,ast.Attribute) and node.func.attr=='calculate_position']
    assert len(calls)==1
    kw={k.arg: k.value for k in calls[0].keywords}
    assert 'risk_pct' in kw and 'require_full_risk_budget' in kw
    assert isinstance(kw['require_full_risk_budget'],ast.Name) and kw['require_full_risk_budget'].id=='native_risk_mode'
    assert not any(isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add)
                   and isinstance(node.left,ast.Name) and node.left.id=='estimated_stop_risk'
                   and isinstance(node.right,ast.Name) and node.right.id=='estimated_cost'
                   for node in ast.walk(tree))


def test_pure_wick_stop_flows_into_three_percent_risk(risk):
    from cryptokolagent.analysis.market_structure.zone_stop import stop_outside_native_wick
    zone=dict(algorithm="PURE", source_tf="1D",
              zone_id="PPA:1D:LONG:BULLISH:1:12",event="CREATE",
              role="SUPPORT",confirmed_at="2025-02-01T23:59:59.999Z",
              low=100,high=104,core_low=100,core_high=104,
              wick_low=95,wick_high=108)
    stop=stop_outside_native_wick(side="LONG",entry=110,zone=zone,
        expected_zone_id=zone["zone_id"],decision_time="2025-03-01T23:59:59.999Z",
        daily_atr=10).stop
    assert stop==pytest.approx(93.5) and stop<zone['wick_low']
    result=calc(standard(risk),entry=110,stop=stop)
    assert result['rejection_reason']==''
    assert result['risk_budget_usd']==300
    assert result['actual_stop_risk_usd']==pytest.approx(300,abs=.001)
