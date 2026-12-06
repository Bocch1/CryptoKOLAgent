"""Dashboard localization and price/time crosshair interface contracts."""
from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

HTML = Path(__file__).resolve().parents[1] / 'web' / 'dashboard.html'


class Index(HTMLParser):
    """Collect controls by their stable element identifiers."""

    def __init__(self):
        super().__init__()
        self.elements = {}

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        if data.get('id'):
            self.elements[data['id']] = (tag, data)


def _html():
    return HTML.read_text(encoding='utf-8')


def test_english_is_default_and_language_choice_is_a_select():
    text = _html()
    idx = Index(); idx.feed(text)
    assert '<html lang="en-US">' in text
    assert idx.elements['locale-select'][0] == 'select'
    assert 'value="en-US" selected' in text
    assert 'value="zh-CN"' in text
    assert 'value="ja-JP"' in text
    assert "return 'en-US'" in text


def test_all_three_locales_have_the_no_active_candidate_reason():
    text = _html()
    assert "'zh-CN':" in text and "'en-US':" in text and "'ja-JP':" in text
    assert 'No active Swing trade candidate is currently available.' in text
    assert '当前没有有效的 Swing 交易候选。' in text
    assert '現在、有効なスイング取引候補はありません。' in text
    assert "if (code === 'NO_ACTIVE_CANDIDATE')" in text


def test_engine_prose_not_used_as_visible_decision_reason_or_explanation():
    text = _html()
    assert "messageNode.append(node('div',hint||t('explanationGeneric')))" in text
    assert "el('explanation').textContent = localizedExplanation(data);" in text
    assert 'Engine prose is not a localization source.' in text
    assert "el('windows').textContent = pretty(snapshot)" in text
    assert 'data-i18n="rawNotice"' in text


def test_locale_switch_keeps_response_without_network_requery():
    text = _html()
    assert "localStorage.setItem(localeKey, locale)" in text
    assert "if (lastResponse) renderResponse(lastResponse);" in text
    assert "if (lastResponse) renderChart();" in text
    assert "el('locale-select').addEventListener('change'" in text


def test_crosshair_has_horizontal_vertical_price_and_time_labels():
    text = _html()
    idx = Index(); idx.feed(text)
    assert idx.elements['chart-crosshair-price'][0] == 'span'
    assert idx.elements['chart-crosshair-time'][0] == 'span'
    assert 'ctx.lineTo(width-right,cursorY+.5)' in text
    assert 'ctx.lineTo(x+.5,height-bottom)' in text
    assert 'crosshairPrice.textContent=axisPriceText(cursorPrice);' in text
    assert 'crosshairTime.textContent=chartTimeLabel(bar.time);' in text


def test_mouse_touch_and_keyboard_chart_inspection_is_available():
    text = _html()
    assert "chartCanvas.addEventListener('pointermove',updateChartPointer)" in text
    assert "chartCanvas.addEventListener('pointerdown'" in text
    assert "chartCanvas.addEventListener('keydown'" in text
    assert "['ArrowLeft','ArrowRight','Home','End','Escape']" in text
    assert 'tabindex="0" aria-describedby="chart-readout"' in text


def test_source_remains_read_only_and_backend_signals_are_authoritative():
    text = _html()
    assert "fetch('/api/v1/recommendations'" in text
    assert "fetch('/api/v1/market/candles?" in text
    assert "fetch('/api/v1/market/refresh'" in text
    assert 'const action=result.plan.plan;' in text
    assert '/api/v1/orders' not in text
    assert 'innerHTML' not in text
    assert '<script src=' not in text
