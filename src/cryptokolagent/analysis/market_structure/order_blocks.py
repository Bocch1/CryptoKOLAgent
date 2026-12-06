"""Research-only adaptation: *Order Blocks & Breaker Blocks [LuxAlgo]*.

Original Pine Script supplied by user, © LuxAlgo, CC BY-NC-SA 4.0:
https://www.tradingview.com/script/piIbWMpY-Order-Blocks-Breaker-Blocks-LuxAlgo/
https://creativecommons.org/licenses/by-nc-sa/4.0/

Unlike LuxAlgo Pure Price Action's tiered fractal vectors, this algorithm uses
`swings(length)` with `ta.highest(length)` / `ta.lowest(length)` and a persistent
trend-state flip. Original OB selection and breaker lifecycle are shared with
its other algorithm, so substantial rectangle overlap is expected.

Noncommercial derivative. TradingView runtime parity not yet established.
The origin candle may predate detection; events ALWAYS use the detecting closed
bar's close_time, never the painted historical pivot/origin time.
"""
from __future__ import annotations

from typing import Optional
import math

from cryptokolagent.analysis.market_structure.price_action import PurePriceActionStream, _Swing


class _LookbackSwings:
    def __init__(self, length: int):
        if not 3 <= int(length) <= 10000:
            raise ValueError('Swing Lookback length must be an integer >= 3')
        self.length = int(length)
        self.hi: list[float] = []
        self.lo: list[float] = []
        self.os = 0  # Pine: var os = 0
        self.top: Optional[_Swing] = None
        self.btm: Optional[_Swing] = None

    def push(self, *, high: float, low: float) -> tuple[Optional[_Swing],Optional[_Swing]]:
        i = len(self.hi)
        if not (math.isfinite(high) and math.isfinite(low)):
            raise ValueError('Nonfinite OHLC')
        self.hi.append(float(high))
        self.lo.append(float(low))
        if i < self.length:
            return self.top, self.btm
        # Pine ta.highest(length)/lowest(length): last `length` completed bars,
        # including THIS bar, hence excluding historical candidate [length].
        upper = max(self.hi[i - self.length + 1:i + 1])
        lower = min(self.lo[i - self.length + 1:i + 1])
        previous = self.os
        candidate = i - self.length
        # Match Pine ternary precedence: when both conditions true, high wins.
        if self.hi[candidate] > upper:
            self.os = 0
        elif self.lo[candidate] < lower:
            self.os = 1
        if self.os == 0 and previous != 0:
            self.top = _Swing(price=self.hi[candidate], index=candidate)
        if self.os == 1 and previous != 1:
            self.btm = _Swing(price=self.lo[candidate], index=candidate)
        return self.top, self.btm


class OrderBlocksLookbackStream(PurePriceActionStream):
    """LuxAlgo's *Order Blocks & Breaker Blocks* with exact native lookback.

    `length=10`, `use_body=False` are ORIGINAL Pine defaults (not tuned).
    The rank `LOOKBACK_10` is a provenance key, NOT a claimed strength tier.
    """
    def __init__(self, length: int = 10, use_body: bool = False, source_tf: str = '4H'):
        super().__init__(rank='SHORT', use_body=use_body, source_tf=source_tf)
        self.lookback_length = int(length)
        self.rank = f'LOOKBACK_{length}'
        self._lookback = _LookbackSwings(length)

    def _make_zone(self, now_idx: int, pivot_idx: int, direction: str):
        zone = super()._make_zone(now_idx, pivot_idx, direction)
        if zone is not None:
            zone.id = zone.id.replace('PPA:', 'OBB:', 1)
        return zone

    def _detect_swings(self, high: float, low: float, bar_index: int):
        assert bar_index == len(self._lookback.hi)
        return self._lookback.push(high=high, low=low)


def generate_lookback_events(frame, length=10, use_body=False, source_tf='4H'):
    required = {'datetime','close_time','open','high','low','close'}
    if not required <= set(frame.columns):
        raise ValueError(f'Missing required OHLC/time fields: {sorted(required - set(frame.columns))}')
    stream=OrderBlocksLookbackStream(length=length,use_body=use_body,source_tf=source_tf)
    for r in frame.itertuples(index=False):
        stream.update(open_time=str(r.datetime),close_time=str(r.close_time),
                      open=float(r.open),high=float(r.high),
                      low=float(r.low),close=float(r.close))
    return stream.events
