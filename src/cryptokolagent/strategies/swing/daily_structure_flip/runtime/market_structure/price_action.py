"""Noncommercial research port of *Pure Price Action Order & Breaker Blocks*.

Source: LuxAlgo, Pine Script v5 supplied by user on 2026-10-15.
Original: https://www.tradingview.com/script/5PB593yX-Pure-Price-Action-Order-Breaker-Blocks-LuxAlgo/
Original and this adaptation: CC BY-NC-SA 4.0, © LuxAlgo.
https://creativecommons.org/licenses/by-nc-sa/4.0/

The swing extraction, OB search and polarity lifecycle follow the supplied Pine
logic. No additional SR clustering, ZigZag, ATR, or wick scoring is performed.
The display-only 'Show Last' count and historically backpainted labels are
omitted deliberately. TradingView runtime parity is *not* yet independently
confirmed; compare emitted events against original Pine for production use.

All events are timestamped when the corresponding source candle CLOSES, never
at the earlier candle where the rectangle is visually anchored.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence
import math

RANK_DEPTH = {"SHORT": 1, "INTERMEDIATE": 2, "LONG": 3}
FIELDS = ("timestamp", "zone_id", "event", "role", "rank", "zone_type", "low", "high", "source_tf")


@dataclass
class _Swing:
    price: float
    index: int
    crossed: bool = False


@dataclass
class _Zone:
    id: str
    low: float
    high: float
    origin_index: int
    origin_time: str
    created_index: int
    created_time: str
    direction: str               # bullish or bearish at creation
    breaker: bool = False
    core_low: float = 0.0
    core_high: float = 0.0
    wick_low: float = 0.0
    wick_high: float = 0.0


class _FractalVector:
    """A Pine `array<vector>` with a persistent `var swingLevel` per call site."""

    def __init__(self, depth: int, mode: str):
        self.depth = depth
        self.mode = mode
        self.vectors: list[list[_Swing]] = [[] for _ in range(depth)]
        self.level: Optional[_Swing] = None

    def push(self, value: float, index: int) -> Optional[_Swing]:
        base = self.vectors[0]
        base.insert(0, _Swing(value, index))
        if len(base) > 3:
            base.pop()
        for i in range(self.depth):
            vec = self.vectors[i]
            if len(vec) != 3:
                continue
            vals = [s.price for s in vec]
            pivot_price = max(vals) if self.mode == 'high' else min(vals)
            if pivot_price == vec[1].price:
                chosen = vec[1]
                if i < self.depth - 1:
                    nxt = self.vectors[i + 1]
                    nxt.insert(0, chosen)
                    if len(nxt) > 3:
                        nxt.pop()
                else:
                    self.level = _Swing(chosen.price, chosen.index)
                vec.pop()  # old sample
                vec.pop()  # middle sample; retain most recent
        return self.level


class PurePriceActionStream:
    """A deterministic, append-only stream translating the supplied Pine logic.

    OHLC/clock inputs must be FINAL CLOSED candles at the caller's timeframe.
    Passing in-progress bars would reproduce Pine's realtime repaint behavior.
    """

    def __init__(self, rank: str = 'LONG', use_body: bool = True, source_tf: str = '4H'):
        rank = rank.upper()
        if rank not in RANK_DEPTH:
            raise ValueError(f'rank must be one of {sorted(RANK_DEPTH)}')
        self.rank = rank
        self.use_body = bool(use_body)
        self.source_tf = source_tf.upper()
        self.hi_swing = _FractalVector(RANK_DEPTH[rank], 'high')
        self.lo_swing = _FractalVector(RANK_DEPTH[rank], 'low')
        self.bullish: list[_Zone] = []
        self.bearish: list[_Zone] = []
        self.body_low: list[float] = []
        self.body_high: list[float] = []
        self.raw_body_low: list[float] = []
        self.raw_body_high: list[float] = []
        self.wick_low: list[float] = []
        self.wick_high: list[float] = []
        self.open_times: list[str] = []
        self.close_times: list[str] = []
        self.events: list[dict] = []

    def _event(self, now: str, zone: _Zone, kind: str) -> dict:
        # Geometry is metadata only: native rectangle/lifecycle remain unchanged.
        role = ('RESISTANCE' if zone.breaker else 'SUPPORT') if zone.direction == 'bullish' else ('SUPPORT' if zone.breaker else 'RESISTANCE')
        return dict(timestamp=now, zone_id=zone.id, event=kind, role=role,
                    rank=self.rank, zone_type=('BREAKER' if zone.breaker else 'OB'),
                    low=zone.low, high=zone.high, source_tf=self.source_tf,
                    origin_at=zone.origin_time, created_at=zone.created_time,
                    source_origin_index=zone.origin_index, source_created_index=zone.created_index,
                    core_low=zone.core_low, core_high=zone.core_high,
                    wick_low=zone.wick_low, wick_high=zone.wick_high,
                    structural_low=zone.wick_low, structural_high=zone.wick_high)

    def _detect_swings(self, high: float, low: float, bar_index: int):
        """Closed-bar swing hook; default is LuxAlgo Pure's tiered vectors.

        Override ONLY for the separate LuxAlgo Swing Lookback indicator. Both
        indicators retain the same original OB construction/lifecycle rules.
        """
        return (self.hi_swing.push(float(high), bar_index),
                self.lo_swing.push(float(low), bar_index))

    def update(self, *, open_time: str, close_time: str, open: float, high: float,
               low: float, close: float) -> list[dict]:
        values = (open, high, low, close)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ValueError('Nonfinite OHLC')
        if low <= 0 or low > min(open, close) or high < max(open, close):
            raise ValueError('Invalid OHLC')
        if self.close_times and not close_time > self.close_times[-1]:
            raise ValueError('Candles must be appended in increasing close_time order')
        i = len(self.close_times)
        a = float(min(open, close) if self.use_body else low)
        b = float(max(open, close) if self.use_body else high)
        self.open_times.append(open_time)
        self.close_times.append(close_time)
        self.body_low.append(a)
        self.body_high.append(b)
        self.raw_body_low.append(float(min(open, close)))
        self.raw_body_high.append(float(max(open, close)))
        self.wick_low.append(float(low))
        self.wick_high.append(float(high))
        top, btm = self._detect_swings(float(high), float(low), i)
        fresh = []
        # Pine bullish block: close > detected top. Origin is the *lowest body*
        # between the swing candle and the prior bar, using historical candles.
        if top is not None and close > top.price and not top.crossed:
            top.crossed = True
            z = self._make_zone(i, top.index, direction='bullish')
            if z is not None:
                self.bullish.insert(0, z)
                fresh.append(self._event(close_time, z, 'CREATE'))
        # Pine checks all previously created bullish blocks even if a new one
        # was created on this same source candle.
        for j in range(len(self.bullish) - 1, -1, -1):
            zone = self.bullish[j]
            if not zone.breaker:
                if min(open, close) < zone.low:
                    zone.breaker = True
                    fresh.append(self._event(close_time, zone, 'FLIP'))
            elif close > zone.high:
                fresh.append(self._event(close_time, zone, 'REMOVE'))
                self.bullish.pop(j)
        # Pine bearish block: close < detected bottom, opposite origin search.
        if btm is not None and close < btm.price and not btm.crossed:
            btm.crossed = True
            z = self._make_zone(i, btm.index, direction='bearish')
            if z is not None:
                self.bearish.insert(0, z)
                fresh.append(self._event(close_time, z, 'CREATE'))
        for j in range(len(self.bearish) - 1, -1, -1):
            zone = self.bearish[j]
            if not zone.breaker:
                if max(open, close) > zone.high:
                    zone.breaker = True
                    fresh.append(self._event(close_time, zone, 'FLIP'))
            elif close < zone.low:
                fresh.append(self._event(close_time, zone, 'REMOVE'))
                self.bearish.pop(j)
        self.events.extend(fresh)
        return fresh

    def _make_zone(self, now_idx: int, pivot_idx: int, direction: str) -> Optional[_Zone]:
        # Pine loops historical offsets `i = 1 to (n - swing.x) - 1`, so the
        # origin candle lies STRICTLY AFTER the pivot and BEFORE current bar.
        if now_idx - pivot_idx < 2:
            return None
        selected = None
        chosen_extreme = None
        # Pine scans from most recent to oldest; equal extremes choose the
        # oldest candidate because it overwrites the previously selected one.
        for ix in range(now_idx - 1, pivot_idx, -1):
            extreme = self.body_low[ix] if direction == 'bullish' else self.body_high[ix]
            if chosen_extreme is None or (extreme <= chosen_extreme if direction == 'bullish' else extreme >= chosen_extreme):
                selected = ix
                chosen_extreme = extreme
        assert selected is not None
        zone_id = f'PPA:{self.source_tf}:{self.rank}:{direction.upper()}:{selected}:{now_idx}'
        return _Zone(id=zone_id, low=self.body_low[selected],
                     high=self.body_high[selected], origin_index=selected,
                     origin_time=self.open_times[selected], created_index=now_idx,
                     created_time=self.close_times[now_idx], direction=direction,
                     core_low=self.raw_body_low[selected], core_high=self.raw_body_high[selected],
                     wick_low=self.wick_low[selected], wick_high=self.wick_high[selected])


def generate_events(frame, rank='LONG', use_body=True, source_tf='4H'):
    """Accept pandas DataFrame containing open/high/low/close + timestamps.

    Requires an *actual* `close_time` column for causal as-of use. The exporter
    validates source time grid before invoking this function.
    """
    if not {'datetime','close_time','open','high','low','close'} <= set(frame.columns):
        raise ValueError('Expected datetime,close_time,open,high,low,close')
    stream = PurePriceActionStream(rank, use_body, source_tf)
    for r in frame.itertuples(index=False):
        stream.update(open_time=str(r.datetime), close_time=str(r.close_time),
                      open=float(r.open), high=float(r.high),
                      low=float(r.low), close=float(r.close))
    return stream.events
