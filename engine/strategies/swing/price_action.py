"""BTC Swing v23: native 4H structure signals, 1H stop-first execution, portfolio risk guard.

No labels, archived candidate records or precomputed R are used to create trades.
All signals require a closed 4H candle; daily data are as-of joined at its close.
Every exit and training label is observed only after its actual exit 1H bar.
This is independently backtested code, not a restoration of the lost v20 research source.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class Config:
    initial_equity: float=10000.
    trade_risk: float=.03
    leverage_cap: float=3.
    fee_each_side: float=.001
    stop_slippage: float=.0005
    sweep_trailing_atr: float=3.5
    breakout_trailing_atr: float=3.5
    sweep_arm_r: float=1.
    max_hold_hours: int=21*24
    min_structure_stop_atr: float=.30
    max_structure_stop_atr: float=4.
    dd_protect_threshold: float=.15
    dd_protect_risk: float=.02
    use_drawdown_guard: bool=True
    adverse_funding_per_8h: float=0.0

@dataclass(frozen=True)
class Signal:
    ident: str
    kind: str
    side: str
    idx4: int
    entry_idx: int
    stop: float
    atr4: float
    range_atr: float
    bbw_change6: float
    level: float


def load_bars(file: str|Path, timeframe: str) -> pd.DataFrame:
    d=pd.read_csv(file)
    required={'open_time','close_time','open','high','low','close','volume'}
    if not required.issubset(d.columns): raise ValueError(f'{file}: missing {required-set(d.columns)}')
    for c in ['open_time','close_time']:
        d[c]=pd.to_datetime(d[c],utc=True,errors='raise')
    for c in ['open','high','low','close','volume']:
        d[c]=pd.to_numeric(d[c],errors='raise').astype(float)
    step={'1h':'1h','4h':'4h','1d':'1d'}[timeframe]
    delta=pd.Timedelta(step)
    if not d.open_time.is_monotonic_increasing or d.open_time.duplicated().any(): raise ValueError('Unsorted/duplicate OHLCV time')
    if len(d)>1 and not (d.open_time.diff().iloc[1:]==delta).all(): raise ValueError(f'Missing {timeframe} bars; refusing execution')
    if not ((d.close_time-d.open_time)==delta-pd.Timedelta(milliseconds=1)).all():raise ValueError('Bar closes do not match timeframe')
    if (d.low>d[['open','close']].min(axis=1)).any() or (d.high<d[['open','close']].max(axis=1)).any():raise ValueError('Invalid OHLC extreme')
    if (d.low<=0).any() or (d.volume<0).any():raise ValueError('Invalid OHLCV')
    return d


def _atr(df:pd.DataFrame, n=14) -> np.ndarray:
    tr=pd.concat([(df.high-df.low),(df.high-df.close.shift()).abs(),(df.low-df.close.shift()).abs()],axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False, min_periods=n).mean().to_numpy(float)


def generate_signals(daily:pd.DataFrame, fourh:pd.DataFrame, *, cfg=Config()) -> list[Signal]:
    """All decisions are made at the *close* of 4H candle i; next 1H open = (i+1)*4."""
    h=fourh;d=daily
    n=len(h)
    hi=h.high.to_numpy(float);lo=h.low.to_numpy(float);cl=h.close.to_numpy(float);op=h.open.to_numpy(float)
    atr=_atr(h)
    mean=h.close.rolling(20,min_periods=20).mean()
    sd=h.close.rolling(20,min_periods=20).std(ddof=0)
    bb_width=((4*sd)/mean).to_numpy(float)
    width6=np.full(n,np.nan)
    width6[6:]=(bb_width[6:]/np.maximum(bb_width[:-6],1e-12))-1
    # Daily indicators may be queried only after a fully closed daily candle.
    dret=d.close.pct_change(20).to_numpy(float)
    ix4=h.close_time.values.astype('datetime64[ns]')
    ixday=d.close_time.values.astype('datetime64[ns]')
    daypos=np.searchsorted(ixday,ix4,side='right')-1
    daily20=np.full(n,np.nan);m=daypos>=0;daily20[m]=dret[daypos[m]]
    # Rolling ranges exclude the current 4H signal candle by construction.
    prev_hi=h.high.shift(1).rolling(30,min_periods=30).max().to_numpy(float)
    prev_lo=h.low.shift(1).rolling(30,min_periods=30).min().to_numpy(float)
    p_hi=p_lo=None
    last_sweep=set(); last_break={} ; signals=[]
    for i in range(210,n-1):
        a=atr[i];r=hi[i]-lo[i]
        if not np.isfinite(a) or a<=0 or r<=0:continue
        j=i-3
        if hi[j]==np.max(hi[j-3:i+1]) and np.sum(hi[j-3:i+1]==hi[j])==1:p_hi=(hi[j],j)
        if lo[j]==np.min(lo[j-3:i+1]) and np.sum(lo[j-3:i+1]==lo[j])==1:p_lo=(lo[j],j)
        # Structural sweep requires a confirmed pivot, real sweep, and genuine close reclaim.
        for side,pivot,sgn in [('LONG',p_lo,1),('SHORT',p_hi,-1)]:
            if pivot is None: continue
            lv,pid=pivot
            if i-pid>120 or (side,pid) in last_sweep:continue
            penetration=(lv-lo[i] if sgn==1 else hi[i]-lv)
            restore=(cl[i]>lv if sgn==1 else cl[i]<lv)
            location=(cl[i]-lo[i])/r if sgn==1 else (hi[i]-cl[i])/r
            if penetration<=.06*a or not restore or location<.65:continue
            # Contraction context. Negative bandwidth delta expresses pre-entry volatility compression.
            if not np.isfinite(width6[i]) or width6[i]>-.05:continue
            sl=lo[i]-.15*a if sgn==1 else hi[i]+.15*a
            signals.append(Signal(f'sweep:{side}:{pid}', 'SWEEP',side,i,(i+1)*4,sl,a,r/a,float(width6[i]),float(lv)))
            last_sweep.add((side,pid))
        # Structural expansion: sufficient body, strong close, 30-bar range breakout,
        # with last CLOSED daily 20-session momentum from the original v12/v13 idea.
        if not np.isfinite(daily20[i]):continue
        body=(cl[i]-op[i])/a
        location=(cl[i]-lo[i])/r
        er=abs(cl[i]-cl[max(i-18,0)]) / max(np.abs(np.diff(cl[i-18:i+1])).sum(),1e-8)
        for side,sgn in [('LONG',1),('SHORT',-1)]:
            allowed=(daily20[i]>.02 if sgn==1 else -.10 <= daily20[i] <= .03)
            if not allowed: continue
            level=prev_hi[i] if sgn==1 else prev_lo[i]
            if not np.isfinite(level):continue
            cross=(cl[i]>level+.08*a if sgn==1 else cl[i]<level-.08*a)
            quality=(sgn*body>.55 and (location>=.65 if sgn==1 else location<=.35) and er>.20)
            if not cross or not quality:continue
            if i-last_break.get(side,-10000)<4:continue
            sl=(min(lo[i],np.min(lo[max(i-3,0):i+1]))-.15*a if sgn==1 else
                max(hi[i],np.max(hi[max(i-3,0):i+1]))+.15*a)
            signals.append(Signal(f'break:{side}:{i}','BREAK',side,i,(i+1)*4,sl,a,r/a,float(width6[i]),float(level)))
            last_break[side]=i
    return sorted(signals,key=lambda a:(a.entry_idx, 0 if a.kind=='BREAK' else 1, a.ident))


def _simulate(s:Signal, h4:pd.DataFrame,h1:pd.DataFrame,cfg:Config, end_idx: int|None=None) -> dict|None:
    k=s.entry_idx
    if k>=len(h1):return None
    sign=1 if s.side=='LONG' else -1
    entry=float(h1.open.iloc[k]); stop=float(s.stop)
    dist=sign*(entry-stop)
    if dist<=0 or not cfg.min_structure_stop_atr*s.atr4<=dist<=cfg.max_structure_stop_atr*s.atr4:return None
    # Same-denominator basis as historical research: risk budget includes entry and stop fees/slip.
    denom=dist+cfg.fee_each_side*entry+stop*(cfg.fee_each_side+cfg.stop_slippage)
    if denom<=0:return None
    max_idx=min(len(h1)-1,k+cfg.max_hold_hours-1, end_idx if end_idx is not None else len(h1)-1)
    if max_idx<k:return None
    hh=h1.high.to_numpy(float);ll=h1.low.to_numpy(float);oo=h1.open.to_numpy(float);cc=h1.close.to_numpy(float)
    highmark=entry;lowmark=entry;armed=(s.kind=='BREAK');arm_idx=None
    trailing=cfg.breakout_trailing_atr if s.kind=='BREAK' else cfg.sweep_trailing_atr
    four_high=h4.high.to_numpy(float);four_low=h4.low.to_numpy(float);four_atr=_atr(h4)
    exit_idx=max_idx;why='TIME';exitprice=cc[max_idx]
    for j in range(k,max_idx+1):
        # i=4h boundary: previous 4h is now fully closed; only use closed 4H bars
        # after the signal candle. Trail changes *before* the next hourly bar begins.
        if j>k and j%4==0:
            closed4=j//4-1
            if closed4>=s.idx4+1 and np.isfinite(four_atr[closed4]):
                highmark=max(highmark,float(four_high[closed4]));lowmark=min(lowmark,float(four_low[closed4]))
                if armed:
                    proposed=highmark-trailing*four_atr[closed4] if sign==1 else lowmark+trailing*four_atr[closed4]
                    stop=max(stop,proposed) if sign==1 else min(stop,proposed)
        # No take-profit on entry hour. Initial stop is active immediately.
        if (ll[j]<=stop if sign==1 else hh[j]>=stop):
            raw=min(oo[j],stop) if sign==1 else max(oo[j],stop)
            exitprice=raw*(1-cfg.stop_slippage if sign==1 else 1+cfg.stop_slippage)
            exit_idx=j;why='STOP';break
        if s.kind=='SWEEP' and j>k and not armed:
            reach=(hh[j]>=entry+dist if sign==1 else ll[j]<=entry-dist)
            if reach:armed=True;arm_idx=j
    if why=='TIME' and end_idx is not None and exit_idx==end_idx and end_idx < k+cfg.max_hold_hours-1:
        why='BACKTEST_END'
    pnl_unit=sign*(exitprice-entry)-cfg.fee_each_side*(entry+exitprice)
    net_r=pnl_unit/denom
    return dict(id=s.ident,kind=s.kind,side=s.side,entry_idx=k,exit_idx=exit_idx,
        entry=float(entry),initial_stop=float(s.stop),final_stop=float(stop),exit=float(exitprice),
        net_r=float(net_r),reason=why,armed=armed,arm_idx=arm_idx,
        stop_to_atr=float(dist/s.atr4),range_atr=s.range_atr,bbw_change6=s.bbw_change6,
        max_leverage_at_3pct=float(cfg.trade_risk*entry/denom))


def simulate_signal(signal:Signal,fourh:pd.DataFrame,hourly:pd.DataFrame,cfg=Config()):
    return _simulate(signal,fourh,hourly,cfg)



class BTCPriceActionV23:
    """Registry-compatible active BTC Swing method. Offline computation only.

    Does not place exchange orders; candidate generation and portfolio risk are
    implemented here and shared by CLI integration and reference validation.
    """
    method = 'BTC_PRICE_ACTION_V23'

    def __init__(self, *, config: Config | None = None) -> None:
        self.config = config or Config()

    def run_frames(self, daily: pd.DataFrame, fourh: pd.DataFrame,
                   hourly: pd.DataFrame, *, start: str = '2020-08-01',
                   end: str | None = None):
        return run_backtest_v23(daily, fourh, hourly, cfg=self.config, start=start, end=end)


def run_backtest_v23(daily:pd.DataFrame, fourh:pd.DataFrame, hourly:pd.DataFrame,
                     *, cfg:Config=Config(), start='2020-08-01', end=None, signals=None):
    """Causal from-bar replay, single position, dynamically risk-budgeted equity.

    Capital=realized equity (no other open trades). An accepted position blocks
    further entries until after its 1H exit. End-of-test liquidates at final close;
    no trade is allowed to use an hour later than that endpoint. Fees in net_R.
    """
    if cfg.initial_equity<=0 or not 0<cfg.trade_risk<=.03 or cfg.leverage_cap<=0 or cfg.adverse_funding_per_8h<0:
        raise ValueError('invalid account/risk/leverage settings')
    if not 0 < cfg.dd_protect_risk <= cfg.trade_risk:
        raise ValueError('invalid drawdown protection risk')
    if not 0 < cfg.dd_protect_threshold < 1:
        raise ValueError('invalid drawdown protection threshold')
    if not len(daily) or not len(fourh) or not len(hourly):
        raise ValueError('missing 1d/4h/1h data')
    # Source and time-alignment assertions on every 4h/1d bar (not sampled).
    ht=hourly.open_time.values.astype('datetime64[ns]')
    h4t=fourh.open_time.values.astype('datetime64[ns]')
    dt=daily.open_time.values.astype('datetime64[ns]')
    if not (np.all(np.diff(ht)==np.timedelta64(1,'h')) and
            np.all(np.diff(h4t)==np.timedelta64(4,'h')) and
            np.all(np.diff(dt)==np.timedelta64(1,'D'))):
        raise ValueError('OHLCV timestamp gap/duplicate')
    if len(fourh)*4 != len(hourly) or len(daily)*24 != len(hourly):
        raise ValueError('1H,4H,1D source lengths incompatible')
    if not (np.array_equal(ht[::4],h4t) and np.array_equal(ht[::24],dt)):
        raise ValueError('OHLCV timeframe start mismatch')
    for parent,step in [(fourh,4),(daily,24)]:
        if not (np.allclose(parent.open.to_numpy(float),hourly.open.to_numpy(float)[::step],atol=1e-6) and
                np.allclose(parent.close.to_numpy(float),hourly.close.to_numpy(float)[step-1::step],atol=1e-6) and
                np.allclose(parent.high.to_numpy(float),hourly.high.to_numpy(float).reshape(-1,step).max(axis=1),atol=1e-6) and
                np.allclose(parent.low.to_numpy(float),hourly.low.to_numpy(float).reshape(-1,step).min(axis=1),atol=1e-6)):
            raise ValueError('Higher timeframe OHLC differs from hourly')
    startts=pd.Timestamp(start)
    endts=pd.Timestamp(end) if end is not None else pd.Timestamp(hourly.close_time.iloc[-1])
    if startts.tzinfo is None:startts=startts.tz_localize('UTC')
    else:startts=startts.tz_convert('UTC')
    if endts.tzinfo is None:endts=endts.tz_localize('UTC')
    else:endts=endts.tz_convert('UTC')
    if endts<=startts:raise ValueError('end must exceed start')
    begin=int(np.searchsorted(ht,np.datetime64(startts.tz_localize(None)),'left'))
    ce=hourly.close_time.values.astype('datetime64[ns]')
    last=int(np.searchsorted(ce,np.datetime64(endts.tz_localize(None)),'right')-1)
    if begin<0 or last>=len(hourly) or last<begin or begin >= len(hourly):
        raise ValueError('specified research interval outside local history')
    if pd.Timestamp(hourly.open_time.iloc[0])>pd.Timestamp('2020-01-01',tz='UTC'):
        raise ValueError('requires 2020-01-01 1D/4H prewarm for BTC')
    if signals is None:signals=generate_signals(daily,fourh,cfg=cfg)
    shadow=[]
    for sig in signals:
        if sig.entry_idx>last:continue
        r=_simulate(sig,fourh,hourly,cfg,end_idx=last)
        if r is not None:shadow.append(r)
    shadow.sort(key=lambda v:(v['entry_idx'],0 if v['kind']=='BREAK' else 1,v['id']))
    eq=float(cfg.initial_equity);peak=eq;closed_dd=0.;free=-1;actual=[]
    mtm_peak=eq;mtm_dd=0.
    hh=hourly.high.to_numpy(float); ll=hourly.low.to_numpy(float)
    for rec in shadow:
        if rec['entry_idx']<begin or rec['entry_idx']<=free:continue
        # Only closed equity, known at this entry, can reduce next trade risk.
        guarded=cfg.use_drawdown_guard and eq/peak-1<=-cfg.dd_protect_threshold
        risk=cfg.dd_protect_risk if guarded else cfg.trade_risk
        if rec['max_leverage_at_3pct']*(risk/.03)>cfg.leverage_cap+1e-12:continue
        eq_before=eq
        entry=rec['entry'];initial_sl=rec['initial_stop'];ex=rec['exit'];sign=1 if rec['side']=='LONG' else -1
        stopdist=sign*(entry-initial_sl)
        denom=stopdist+cfg.fee_each_side*entry+initial_sl*(cfg.fee_each_side+cfg.stop_slippage)
        units=eq_before*risk/denom
        # Deliberately adverse constant funding stress, NOT actual exchange rates.
        periods=(rec['exit_idx']-rec['entry_idx']+1+7)//8
        funding_usdt=units*entry*cfg.adverse_funding_per_8h*periods
        pnl=eq_before*risk*rec['net_r']-funding_usdt
        eq=eq_before+pnl
        # Worst-wick-in-hour equity bound. Each hourly high/low path is not
        # ordered intrahour, thus this is adverse-wick conservative estimate.
        for j in range(rec['entry_idx'],rec['exit_idx']+1):
            adverse=ll[j] if sign==1 else hh[j]
            mark=eq_before+units*(sign*(adverse-entry)-cfg.fee_each_side*(entry+adverse))
            mtm_peak=max(mtm_peak,mark)
            mtm_dd=min(mtm_dd,mark/mtm_peak-1)
        mtm_peak=max(mtm_peak,eq)
        free=rec['exit_idx'];peak=max(peak,eq);closed_dd=min(closed_dd,eq/peak-1)
        actual.append({**rec,'risk_fraction':risk,'pre_equity':eq_before,'pnl_usdt':pnl,
                       'equity':eq,'funding_stress_usdt':funding_usdt,'notional_usdt':units*entry,'entry_time':str(hourly.open_time.iloc[rec['entry_idx']]),
                       'exit_time':str(hourly.close_time.iloc[rec['exit_idx']])})
    years=(endts-startts).total_seconds()/(365.2425*86400)
    profit=eq-cfg.initial_equity
    gains=sorted([r['pnl_usdt'] for r in actual if r['pnl_usdt']>0],reverse=True)
    summary={'strategy_method':'BTC_PRICE_ACTION_V23','status':'OHLCV_RECOMPUTED_NOT_ORIGINAL_V20',
             'initial_equity_usd':cfg.initial_equity,'ending_equity_usd':eq,'net_profit_usd':profit,
             'historical_cagr':(eq/cfg.initial_equity)**(1/years)-1,
             'closed_equity_max_dd':closed_dd,'worst_1h_adverse_wick_dd_estimate':mtm_dd,
             'completed_trades':len(actual),'sweep_trades':sum(r['kind']=='SWEEP' for r in actual),
             'breakout_trades':sum(r['kind']=='BREAK' for r in actual),
             'winning_trades':sum(r['net_r']>0 for r in actual),
             'top3_winners_pct_of_net_profit':sum(gains[:3])/profit if profit else None,
             'top10_winners_pct_of_net_profit':sum(gains[:10])/profit if profit else None,
             'start':str(startts),'end':str(endts),'risk_at_peak':cfg.trade_risk,
             'risk_in_protection':cfg.dd_protect_risk,'risk_protection_dd_trigger':cfg.dd_protect_threshold,
             'leverage_cap':cfg.leverage_cap,'fee_per_side':cfg.fee_each_side,
             'assumed_stop_slippage':cfg.stop_slippage,
             'funding_mode':('ADVERSE_CONSTANT_PER_8H' if cfg.adverse_funding_per_8h else 'NOT_MODELED'),
             'adverse_funding_per_8h':cfg.adverse_funding_per_8h,'margin_liquidation_mode':'NOT_MODELED',
             'notes':'Backtest mark-to-end; no lookahead trade CSV; not a historical 81.8% replication.'}
    return summary,pd.DataFrame(actual),pd.DataFrame(shadow)
