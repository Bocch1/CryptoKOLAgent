"""Static and semantic contracts for read-only S/R candidate visualization."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import shutil
import tempfile
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _html():
    return (ROOT/'web'/'dashboard.html').read_text(encoding='utf-8')


def test_structure_card_and_chart_controls():
    s=_html()
    for id_ in ('sr-section','sr-facts','sr-events','sr-caveat','chart-structure'):
        assert f'id="{id_}"' in s
    assert 'data-i18n="srTitle"' in s
    assert 'data-i18n="srOverlay"' in s


def test_candidate_only_structure_no_synthetic_orders():
    s=_html()
    assert "const candidate=data?.candidate, sr=srFacts(candidate)" in s
    assert 'e?.details?.structure_zone_facts' in s
    assert 'sr_target_zones' in s
    assert "panel.hidden=!candidate" in s
    assert "!result||result.state!=='ACTIONABLE'" in s
    assert 'Not an executable trade plan' in s


def test_unrated_not_conflated_with_empirical_weakness():
    s=_html()
    assert "!sr.grade && scoreNotes.includes('SR_ZONE_WEAK')" in s
    assert 'this does not prove the area is weak' in s
    assert 'SR_ZONE_WEAK' in s


def test_three_locales_cover_dynamic_reason_codes():
    s=_html()
    for l in ("dictionary['en-US']", "dictionary['zh-CN']", "dictionary['ja-JP']"):
        assert f'Object.assign({l}' in s
    for code in ('WAITING_SR_HOLD_AFTER_CONFIRMATION','PRICE_ACTION_CONFIRMED',
                 'INSUFFICIENT_EVIDENCE','WAITING_SR_CONFIRMATION'):
        assert f"code === '{code}'" in s


def test_javascript_syntax_when_node_available():
    """Syntax-check JavaScript without piping stdin to Node on Windows.

    Node is optional for self-hosted users. A hung or unavailable Node
    executable must not block all installer tests indefinitely; syntax errors
    from a responding Node process still fail this contract.
    """
    executable = shutil.which('node.exe' if __import__('os').name == 'nt' else 'node')
    if not executable:
        pytest.skip('Optional Node.js executable is not installed')
    source = _html()
    code = source.split('<script>', 1)[1].split('</script>', 1)[0]
    with tempfile.TemporaryDirectory(prefix='cka-js-check-') as folder:
        script = Path(folder) / 'dashboard_inline.js'
        script.write_text(code, encoding='utf-8')
        try:
            proc = subprocess.run(
                [executable, '--check', str(script)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            pytest.skip('Optional Node.js syntax checker unavailable or unresponsive: '
                        + type(exc).__name__)
    assert proc.returncode == 0, proc.stderr


def _module():
    path=ROOT/'scripts'/'audit_sr_candidate_contract.py'
    spec=importlib.util.spec_from_file_location('sr_contract_audit_test',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_audit_distinguishes_missing_grade_from_weakness():
    mod=_module()
    data={'state':'WATCH','action':'LONG','reason_codes':['INSUFFICIENT_EVIDENCE'],
          'candidate':{'candidate_id':'test','stage':'DEVELOPING','direction':'LONG',
                       'reason_codes':['PRICE_ACTION_CONFIRMED'],
                       'events':[{'details':{'structure_zone_facts':{'zone_low':80,'zone_high':90,
                           'location_qualified':True,'entry_zone_class':'','entry_zone_id':'support'}}}],
                       'evidence':{'total_score':.35,'components':{'location':0},'evidence':['SR_ZONE_WEAK']}}}
    result=mod.analyze(data)
    assert result['zone_grade_status']=='MISSING'
    assert result['zone_grade_interpretation']=='UNRATED_LABELED_WEAK_BY_LEGACY_SCORER'
    assert result['stage']=='DEVELOPING'
    assert result['no_strategy_decision_modified']
    data['candidate']['events'][0]['details']['structure_zone_facts']['entry_zone_class']='STRONG'
    result=mod.analyze(data)
    assert result['zone_grade_status']=='GRADED'
    assert result['zone_grade_interpretation']=='SCORER_CLASSIFIED_WEAK_UNVALIDATED'


def test_no_active_candidate_and_empty_events():
    mod=_module()
    assert not mod.analyze({'state':'NO_TRADE','candidate':None})['has_candidate']
    result=mod.analyze({'state':'WATCH','candidate':{'events':[]}})
    assert result['zone_grade_status']=='MISSING'
    assert result['zone_low'] is None
