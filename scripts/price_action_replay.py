"""BTC Swing v23 official local-cache adapter: 1D/4H signals, 1H execution.

No historical preselected fills, labels or downloaded market data are consumed.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from engine.strategies.swing.price_action import Config, BTCPriceActionV23


def _normalise(frame:pd.DataFrame, timeframe:str)->pd.DataFrame:
    if frame is None or frame.empty:raise ValueError(f'Missing {timeframe} cached OHLCV')
    out=frame.copy()
    if 'open_time' not in out.columns:
        if 'datetime' not in out.columns:raise ValueError('Cache frame lacks open_time/datetime')
        out['open_time']=out['datetime']
    if 'close_time' not in out.columns:raise ValueError('Cache frame lacks close_time')
    for col in ('open_time','close_time'):
        out[col]=pd.to_datetime(out[col],utc=True,errors='raise')
    for col in ('open','high','low','close','volume'):
        if col not in out.columns:raise ValueError(f'Cache frame lacks {col}')
        out[col]=pd.to_numeric(out[col],errors='raise').astype(float)
    out=out.sort_values('open_time').reset_index(drop=True)
    step={'1d':'1d','4h':'4h','1h':'1h'}[timeframe]
    duration=pd.Timedelta(step)
    if out.open_time.duplicated().any() or (out.open_time.diff().iloc[1:]!=duration).any():
        raise ValueError(f'{timeframe} cache has duplicate/missing bar')
    if ((out.close_time-out.open_time)!=duration-pd.Timedelta(milliseconds=1)).any():
        raise ValueError(f'{timeframe} cache has invalid close_time')
    return out


def align_complete_days(daily, fourh, hourly):
    """Avoid running on incomplete last 1d or unclosed 4h candles."""
    d=_normalise(daily,'1d'); h4=_normalise(fourh,'4h'); h1=_normalise(hourly,'1h')
    base=max(d.open_time.iloc[0],h4.open_time.iloc[0],h1.open_time.iloc[0])
    if base.hour or base.minute or base.second:
        raise ValueError('4H/1D/1H common start must be midnight UTC')
    until=min(d.close_time.iloc[-1],h4.close_time.iloc[-1],h1.close_time.iloc[-1])
    last_complete=(until+pd.Timedelta(milliseconds=1)).floor('D')-pd.Timedelta(milliseconds=1)
    if last_complete<base:raise ValueError('No complete aligned day')
    d=d.loc[(d.open_time>=base)&(d.close_time<=last_complete)].reset_index(drop=True)
    h4=h4.loc[(h4.open_time>=base)&(h4.close_time<=last_complete)].reset_index(drop=True)
    h1=h1.loc[(h1.open_time>=base)&(h1.close_time<=last_complete)].reset_index(drop=True)
    if len(d)*24!=len(h1) or len(h4)*4!=len(h1):
        raise ValueError('OHLCV history is not day-aligned')
    return d,h4,h1,last_complete


def run_frames(daily, fourh, hourly, *, start, end, equity=10000.0,
               out='cache/btc_price_action_v23_report.json',
               protect_drawdown=True):
    d,h4,h1,last_complete=align_complete_days(daily,fourh,hourly)
    end=pd.Timestamp(end)
    end=end.tz_localize('UTC') if end.tzinfo is None else end.tz_convert('UTC')
    # Users specify 23:59:59 without subsecond; include that final 1H bar.
    if end.microsecond==0:
        end+=pd.Timedelta(milliseconds=999)
    if end>last_complete:raise ValueError(f'Cache complete through {last_complete}; requested end={end}')
    cfg=Config(initial_equity=float(equity),use_drawdown_guard=bool(protect_drawdown), adverse_funding_per_8h=0.0)
    method=BTCPriceActionV23(config=cfg)
    summary,trades,shadow=method.run_frames(d,h4,h1,start=start,end=end)
    path=Path(out)
    if not path.is_absolute():path=Path(__file__).resolve().parents[1]/path
    path.parent.mkdir(parents=True,exist_ok=True)
    trades.to_csv(path.with_name('btc_price_action_v23_trades.csv'),index=False)
    path.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'BTC_PRICE_ACTION_V23 | Equity={summary["ending_equity_usd"]:.2f} | '
          f'CAGR={summary["historical_cagr"]*100:.2f}% | '
          f'ClosedDD={summary["closed_equity_max_dd"]*100:.2f}% | '
          f'Trades={summary["completed_trades"]} | {path}')
    return summary
