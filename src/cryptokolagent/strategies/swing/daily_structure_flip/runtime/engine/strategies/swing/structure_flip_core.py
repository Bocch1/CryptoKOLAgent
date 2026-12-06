"""Causal BTC 1D PURE/LOOKBACK FLIP opportunity and multi-order paper executor.

LuxAlgo derived structure streams are noncommercial (CC BY-NC-SA 4.0); this
adapter neither predicts reversals nor backpaints orders at visual origin bars.
Experimental PAPER/RESEARCH only: no exchange-order submission API.

Clock contract: on_hourly_closed_bar() *before* on_daily_closed_bar() at
identical close timestamps. Orders accepted at daily close only become eligible
at the opening of the NEXT complete hourly candle. A limit order may be
resting alongside other positions; risk and margin are reserved at POSTING.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Iterable
import pandas as pd
from market_structure.price_action import PurePriceActionStream
from market_structure.order_blocks import OrderBlocksLookbackStream

VERSION = 'complementary-1d-flip-v34.0-paper'
EPS = 1e-9


def utc(t: Any) -> pd.Timestamp:
    x = pd.Timestamp(t)
    return x.tz_localize('UTC') if x.tzinfo is None else x.tz_convert('UTC')


@dataclass(frozen=True)
class V34Config:
    start: str = '2021-01-01T00:00:00+00:00'
    # 48h is PRIOR exploratory choice, not a proven optimal window.
    expiry_hours: int = 48
    initial_equity: float = 10000.0
    risk_fraction: float = .01
    max_aggregate_risk_fraction: float = .03
    max_leverage: float = 3.0
    max_margin_fraction: float = .85
    entry_maker_fee: float = .0002
    tp_maker_fee: float = .0002
    stop_taker_fee: float = .0004
    stop_slippage: float = .0005
    atr_buffer: float = .15
    tp_mode: str = 'fixed'          # fixed benchmark or observable structural cap
    max_holding_days: int = 90

    def __post_init__(self) -> None:
        if not (0 < self.risk_fraction <= self.max_aggregate_risk_fraction <= 1):
            raise ValueError('invalid aggregate risk budget')
        if self.expiry_hours < 1 or self.max_holding_days < 1:
            raise ValueError('invalid lifecycle')
        if self.max_leverage <= 0 or not (0 < self.max_margin_fraction <= 1):
            raise ValueError('invalid leverage/margin')
        if self.tp_mode not in ('fixed', 'structure'):
            raise ValueError('unknown target mode')


@dataclass
class Opportunity:
    opportunity_id: str
    algorithm: str
    zone_id: str
    direction: str
    signal_at: pd.Timestamp
    expires_at: pd.Timestamp
    rect_low: float
    rect_high: float
    entry: float
    stop: float
    initial_distance: float
    risk_usd: float
    margin_usd: float
    qty: float
    targets: tuple[float, float, float]
    target_kind: str
    status: str = 'PENDING'
    fill_at: pd.Timestamp | None = None
    exit_at: pd.Timestamp | None = None
    exit_reason: str | None = None
    original_stop: float = 0.0
    active_stop: float = 0.0
    remaining: float = 1.0
    hit_tp: list[bool] = field(default_factory=lambda: [False, False, False])
    gross_r: float = 0.0
    fee_r: float = 0.0
    book_r: float = 0.0
    booked_pnl_usd: float = 0.0
    trigger_bar_index: int = -1

    @property
    def net_r(self) -> float:
        return self.gross_r - self.fee_r

    @property
    def filled(self) -> bool:
        return self.fill_at is not None


class Complementary1DFlipV34:
    """Streaming event registry and independent bracket orders; paper-only."""

    def __init__(self, config: V34Config | None = None):
        self.config = config or V34Config()
        c = self.config
        self.pure = PurePriceActionStream(rank='LONG', use_body=True, source_tf='1D')
        self.lookback = OrderBlocksLookbackStream(length=10, use_body=False, source_tf='1D')
        self.orders: dict[str, Opportunity] = {}
        self.actions: list[dict] = []
        self.cash = c.initial_equity
        self.reserved_risk_usd = 0.0
        self.reserved_margin_usd = 0.0
        self._daily_closes: list[pd.Timestamp] = []
        self._last_hour_end: pd.Timestamp | None = None
        self._last_daily_end: pd.Timestamp | None = None
        self._daily_count = 0
        self._prev_day_close: float | None = None
        self._atr: float | None = None
        self._atr_samples = 0
        self._hour_count = 0
        self._last_price: float | None = None
        self._equity_peak = self.cash
        self._max_mark_drawdown_pct = 0.0
        self._closed_events: dict[tuple[str, str], dict] = {}

    def _audit(self, action: str, time: Any, key: str, **details: Any) -> None:
        self.actions.append({'time': utc(time).isoformat(), 'action': action,
                             'opportunity_id': key, 'cash_equity_after': round(self.cash, 8),
                             'reserved_risk_after': round(self.reserved_risk_usd, 8),
                             'reserved_margin_after': round(self.reserved_margin_usd, 8), **details})

    def _active(self) -> Iterable[Opportunity]:
        return (o for o in self.orders.values() if o.status in ('PENDING', 'FILLED'))

    def _release(self, o: Opportunity) -> None:
        self.reserved_risk_usd = max(0.0, self.reserved_risk_usd - o.risk_usd)
        self.reserved_margin_usd = max(0.0, self.reserved_margin_usd - o.margin_usd)

    def _cancel(self, o: Opportunity, at: Any, reason: str) -> None:
        if o.status != 'PENDING':
            return
        o.status = 'CANCELLED'
        o.exit_at = utc(at)
        o.exit_reason = reason
        self._release(o)
        self._audit('CANCEL', at, o.opportunity_id, reason=reason)

    @staticmethod
    def _overlap(a: Opportunity, b: Opportunity) -> bool:
        return max(a.rect_low, b.rect_low) <= min(a.rect_high, b.rect_high)

    def _opposite_target(self, direction: str, entry: float, events: list[dict]) -> float | None:
        # Only active, already confirmed native rectangles. No historical targets
        # created later are permitted to affect the immutable order.
        blockers = []
        for z in events:
            if z['event'] == 'REMOVE':
                continue
            if direction == 'LONG' and z['role'] == 'RESISTANCE' and float(z['low']) > entry:
                blockers.append(float(z['low']))
            if direction == 'SHORT' and z['role'] == 'SUPPORT' and float(z['high']) < entry:
                blockers.append(float(z['high']))
        if not blockers:
            return None
        return min(blockers) if direction == 'LONG' else max(blockers)

    def _allow_new_candidate(self, opportunity: Opportunity, at: pd.Timestamp) -> bool:
        """Extension point for causally known signal-close evidence. V34 accepts all."""
        return True

    def _current_active_rectangles(self) -> list[dict]:
        # Reuse the already-confirmed native streaming state; no query to future data.
        entries = {}
        for alg, stream in (('PURE', self.pure), ('LOOKBACK', self.lookback)):
            for ev in stream.events:
                key = (alg, ev['zone_id'])
                if ev['event'] == 'REMOVE':
                    entries.pop(key, None)
                else:
                    entries[key] = dict(ev, algorithm=alg)
        return list(entries.values())

    def on_daily_closed_bar(self, bar: dict, *, allow_orders: bool = True) -> None:
        now = utc(bar['close_time'])
        if self._last_daily_end is not None and now - self._last_daily_end != pd.Timedelta(days=1):
            raise ValueError('non-contiguous or non-monotonic 1D candles')
        if self._last_hour_end is not None and now > self._last_hour_end:
            raise ValueError('daily candle cannot arrive ahead of hourly execution clock')
        op, high, low, close = [float(bar[k]) for k in ('open','high','low','close')]
        if not all(map(isfinite, (op, high, low, close))) or low <= 0 or low > min(op, close) or high < max(op, close):
            raise ValueError('bad daily OHLC')
        tr = (max(high-low, abs(high-self._prev_day_close), abs(low-self._prev_day_close))
              if self._prev_day_close is not None else None)
        if tr is not None:
            self._atr = tr if self._atr is None else (13*self._atr+tr)/14
            self._atr_samples += 1
        self._daily_count += 1
        self._prev_day_close = close
        self._last_daily_end = now
        self._daily_closes.append(now)
        kwargs = dict(open_time=str(bar['datetime']), close_time=str(bar['close_time']),
                      open=op, high=high, low=low, close=close)
        todays = []
        for algorithm, stream in [('PURE', self.pure), ('LOOKBACK', self.lookback)]:
            for ev in stream.update(**kwargs):
                todays.append(dict(ev, algorithm=algorithm))
        # Causally cancel earlier pending orders when their OWN zone flips/removes.
        for ev in todays:
            if ev['event'] not in ('FLIP','REMOVE'):
                continue
            for o in self._active():
                if (o.status == 'PENDING' and o.algorithm == ev['algorithm'] and
                        o.zone_id == ev['zone_id'] and o.signal_at < now):
                    self._cancel(o, now, 'NATIVE_ZONE_'+ev['event'])
        # A daily close on wrong side of the entry shows acceptance failure;
        # cancellation is effective for NEXT hour (not backdated intrabar).
        for o in list(self._active()):
            if o.status != 'PENDING' or o.signal_at >= now:
                continue
            wrong = close < o.entry if o.direction == 'LONG' else close > o.entry
            if wrong:
                self._cancel(o, now, 'DAILY_ACCEPTANCE_INVALIDATED')
        if not allow_orders or now < utc(self.config.start) or self._atr_samples < 20:
            return
        new = [ev for ev in todays if ev['event'] == 'FLIP']
        new.sort(key=lambda e: (e['algorithm'] != 'PURE', e['zone_id']))
        eligible = []
        for ev in new:
            side = 'LONG' if ev['role'] == 'SUPPORT' else 'SHORT'
            entry = float(ev['high'] if side == 'LONG' else ev['low'])
            stop = float(ev['wick_low'] - self.config.atr_buffer*self._atr if side == 'LONG'
                         else ev['wick_high'] + self.config.atr_buffer*self._atr)
            direction = 1 if side == 'LONG' else -1
            dist = direction*(entry-stop)
            if not (dist > 0 and .002 <= dist/entry <= .20 and
                    (entry < close if side == 'LONG' else entry > close)):
                self._audit('REJECT', now, ev['zone_id'], reason='INVALID_PASSIVE_GEOMETRY', source=ev['algorithm'])
                continue
            candidate = Opportunity(
                opportunity_id=f"{ev['algorithm']}:{ev['zone_id']}:{now.isoformat()}",
                algorithm=ev['algorithm'], zone_id=str(ev['zone_id']), direction=side,
                signal_at=now, expires_at=now+pd.Timedelta(hours=self.config.expiry_hours),
                rect_low=float(ev['low']), rect_high=float(ev['high']), entry=round(entry,2),
                stop=round(stop,2), original_stop=round(stop,2), active_stop=round(stop,2),
                initial_distance=dist, risk_usd=0, margin_usd=0, qty=0,
                targets=(0,0,0), target_kind='UNSET')
            if any(o.direction == side and self._overlap(o,candidate) for o in eligible):
                self._audit('REJECT', now, candidate.opportunity_id, reason='SAME_CLOSE_OVERLAP', source=ev['algorithm'])
                continue
            eligible.append(candidate)
        active_rects = self._current_active_rectangles()
        for o in eligible:
            if not self._allow_new_candidate(o, now):
                continue
            # Earlier posted order in SAME direction and overlapping native rectangle
            # is not another independent exposure; preserve older order, do not
            # retroactively select by profitability.
            if any(a.status=='PENDING' and a.direction==o.direction and self._overlap(a,o)
                   for a in self._active()):
                self._audit('REJECT', now, o.opportunity_id, reason='EXISTING_OVERLAPPING_PENDING',source=o.algorithm)
                continue
            risk = self.config.initial_equity*self.config.risk_fraction
            quantity = risk/o.initial_distance
            margin = quantity*o.entry/self.config.max_leverage
            if (self.reserved_risk_usd+risk > self.config.initial_equity*self.config.max_aggregate_risk_fraction+EPS or
                self.reserved_margin_usd+margin > self.cash*self.config.max_margin_fraction+EPS):
                self._audit('REJECT', now, o.opportunity_id, reason='COMBINED_RISK_OR_MARGIN',source=o.algorithm)
                continue
            direction = 1 if o.direction == 'LONG' else -1
            targets_r = (1.0, 2.0, 3.0)
            target_kind = 'FIXED_R_BENCHMARK'
            if self.config.tp_mode == 'structure':
                opposing = self._opposite_target(o.direction, o.entry, active_rects)
                if opposing is None:
                    self._audit('REJECT', now, o.opportunity_id, reason='NO_CONFIRMED_OPPOSING_ZONE',source=o.algorithm)
                    continue
                rr = direction*(opposing-o.entry)/o.initial_distance
                if rr <= 1.0:
                    self._audit('REJECT', now, o.opportunity_id, reason='INSUFFICIENT_STRUCTURAL_TARGET_SPACE', source=o.algorithm)
                    continue
                # Structural TP is fixed at signal creation from the FIRST
                # known opposite zone, with a 2% buffer before its near edge.
                # Unlike the fixed benchmark there is no artificial 3R ceiling.
                terminal = .98*rr
                targets_r = (min(1.0,terminal/3), min(2.0,2*terminal/3), terminal)
                target_kind = 'NATIVE_OPPOSING_ZONE'
            o.targets = tuple(o.entry+direction*k*o.initial_distance for k in targets_r)
            o.target_kind = target_kind
            o.qty = quantity
            o.risk_usd = risk
            o.margin_usd = margin
            self.reserved_risk_usd += risk
            self.reserved_margin_usd += margin
            self.orders[o.opportunity_id] = o
            self._audit('POST', now, o.opportunity_id, source=o.algorithm, entry=o.entry,
                        stop=o.stop, expiry=o.expires_at.isoformat(), target_kind=target_kind)

    def _book(self, o: Opportunity, delta_r: float) -> None:
        o.book_r += delta_r
        delta_usd = delta_r*o.risk_usd
        o.booked_pnl_usd += delta_usd
        self.cash += delta_usd

    def _mark_equity(self) -> float:
        unrealized = 0.0
        if self._last_price is not None:
            for o in self.orders.values():
                if o.status == 'FILLED':
                    sign = 1 if o.direction == 'LONG' else -1
                    unrealized += o.remaining*sign*(self._last_price-o.entry)*o.qty
        return self.cash + unrealized

    def _finish(self, o: Opportunity, t: pd.Timestamp, reason: str) -> None:
        o.status = 'CLOSED'
        o.exit_at = t
        o.exit_reason = reason
        self._release(o)
        self._audit('EXIT', t, o.opportunity_id, reason=reason, net_r=round(o.net_r,8))

    def on_hourly_closed_bar(self, bar: dict) -> None:
        begin, end = utc(bar['open_time']), utc(bar['close_time'])
        if end<=begin or (self._last_hour_end is not None and begin != self._last_hour_end+pd.Timedelta(milliseconds=1)):
            raise ValueError('non-contiguous or non-monotonic 1H candles')
        op, high, low, close = [float(bar[k]) for k in ('open','high','low','close')]
        if not all(map(isfinite, (op,high,low,close))) or low <= 0 or low > min(op,close) or high < max(op,close):
            raise ValueError('bad hourly OHLC')
        self._last_hour_end = end
        self._hour_count += 1
        self._last_price = close
        for o in list(self._active()):
            if o.status == 'PENDING':
                if begin >= o.expires_at:
                    self._cancel(o, begin, 'TTL_EXPIRED')
                    continue
                if begin <= o.signal_at:  # do not fill on signal's own hour
                    continue
                touched = low<=o.entry if o.direction=='LONG' else high>=o.entry
                if not touched:
                    continue
                o.status = 'FILLED'
                o.fill_at = begin
                o.trigger_bar_index = self._hour_count
                o.fee_r += self.config.entry_maker_fee*o.entry/o.initial_distance
                self._book(o, -self.config.entry_maker_fee*o.entry/o.initial_distance)
                self._audit('FILL', begin, o.opportunity_id, price=o.entry)
            if o.status != 'FILLED':
                continue
            direction = 1 if o.direction=='LONG' else -1
            hit_stop = low<=o.active_stop if direction==1 else high>=o.active_stop
            if hit_stop:
                stop_fill = min(op,o.active_stop)*(1-self.config.stop_slippage) if direction==1 else max(op,o.active_stop)*(1+self.config.stop_slippage)
                delta = o.remaining*direction*(stop_fill-o.entry)/o.initial_distance
                fee = o.remaining*self.config.stop_taker_fee*stop_fill/o.initial_distance
                o.gross_r += delta
                o.fee_r += fee
                self._book(o,delta-fee)
                o.remaining = 0.0
                self._finish(o,end,'STOP_OR_PROTECTED')
                continue
            if o.trigger_bar_index == self._hour_count:
                continue    # cannot award favorable entry-bar wick
            next_stop = o.active_stop
            for i,target in enumerate(o.targets):
                if o.hit_tp[i]:continue
                touched = high>=target if direction==1 else low<=target
                if not touched:continue
                o.hit_tp[i] = True
                fraction=(.2,.4,.4)[i]
                delta=fraction*direction*(target-o.entry)/o.initial_distance
                fee=fraction*self.config.tp_maker_fee*target/o.initial_distance
                o.gross_r += delta
                o.fee_r += fee
                self._book(o,delta-fee)
                o.remaining=max(0.0,o.remaining-fraction)
                if i==0:
                    next_stop=o.entry-direction*.1*o.initial_distance
                if i==1:
                    next_stop=o.entry+direction*min(.9, max(0.0, .5*direction*(o.targets[1]-o.entry)/o.initial_distance))*o.initial_distance
                self._audit('TP', end, o.opportunity_id, index=i+1, price=target)
            o.active_stop=next_stop   # protection active NEXT hour only
            if o.remaining <= 1e-7:
                self._finish(o,end,'TP3')
                continue
            if end-o.fill_at>=pd.Timedelta(days=self.config.max_holding_days):
                delta=o.remaining*direction*(close-o.entry)/o.initial_distance
                fee=o.remaining*self.config.stop_taker_fee*close/o.initial_distance
                o.gross_r+=delta;o.fee_r+=fee
                self._book(o,delta-fee)
                o.remaining=0
                self._finish(o,end,'TIME_EXIT')
        current = self._mark_equity()
        self._equity_peak=max(self._equity_peak,current)
        if self._equity_peak>0:
            self._max_mark_drawdown_pct=max(self._max_mark_drawdown_pct, 100*(self._equity_peak-current)/self._equity_peak)

    def report(self) -> dict:
        orders=[]
        for o in self.orders.values():
            orders.append(dict(id=o.opportunity_id,algorithm=o.algorithm,zone_id=o.zone_id,
                side=o.direction, signal_at=o.signal_at.isoformat(), fill_at=o.fill_at.isoformat() if o.fill_at else None,
                exit_at=o.exit_at.isoformat() if o.exit_at else None,
                expiry_at=o.expires_at.isoformat(),status=o.status, exit_reason=o.exit_reason,
                entry=o.entry,stop=o.original_stop,active_stop=o.active_stop,
                tp1=o.targets[0],tp2=o.targets[1],tp3=o.targets[2],target_kind=o.target_kind,
                tp1_hit=o.hit_tp[0],tp2_hit=o.hit_tp[1],tp3_hit=o.hit_tp[2],
                risk_usd=o.risk_usd,margin_usd=o.margin_usd,qty=o.qty,
                gross_r=round(o.gross_r,8),net_r=round(o.net_r,8) if o.filled else None,
                booked_pnl_usd=round(o.booked_pnl_usd,8)))
        done=[o for o in self.orders.values() if o.status=='CLOSED']
        won=[o for o in done if o.net_r>0]
        losses=[o for o in done if o.net_r<=0]
        # Mark open positions separately; do NOT count partial realized cash as
        # terminal completed-trade performance.
        marked=self._mark_equity()-self.cash
        return dict(version=VERSION, paper_only=True,config=vars(self.config),
                    data_end=self._last_hour_end.isoformat() if self._last_hour_end else None,
                    completed_count=len(done),win_count=len(won),loss_count=len(losses),
                    win_rate=100*len(won)/len(done) if done else None,
                    completed_total_net_r=sum(o.net_r for o in done),
                    completed_mean_net_r=sum(o.net_r for o in done)/len(done) if done else None,
                    completed_net_pnl_usd=sum(o.booked_pnl_usd for o in done),
                    initial_equity=self.config.initial_equity,
                    realized_cash_equity=self.cash,
                    marked_equity=self.cash+marked,
                    max_hourly_mark_drawdown_pct=self._max_mark_drawdown_pct,
                    open_positions=sum(o.status=='FILLED' for o in self.orders.values()),
                    pending_orders=sum(o.status=='PENDING' for o in self.orders.values()),
                    aggregate_reserved_risk_usd=self.reserved_risk_usd,
                    margin_reserved_usd=self.reserved_margin_usd,
                    orders=orders,actions=self.actions)
