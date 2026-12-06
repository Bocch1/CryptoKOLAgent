"""Offline/paper-only BTC Swing v34 replay. No Binance access or order posting.

Examples (PowerShell, one line):
python scripts\backtest_core.py --daily BTC_USDT_PERPETUAL_1d.csv --hourly BTC_USDT_PERPETUAL_1h.csv --out cache\v34_fixed.json
python scripts\backtest_core.py --daily BTC_USDT_PERPETUAL_1d.csv --hourly BTC_USDT_PERPETUAL_1h.csv --tp-mode structure --out cache\v34_structure.json
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import pandas as pd
if __name__=='__main__' and __package__ is None:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.strategies.swing.structure_flip_core import Complementary1DFlipV34,V34Config,utc


def run(daily: pd.DataFrame, hourly: pd.DataFrame, config: V34Config | None=None,
        *, strategy_class=Complementary1DFlipV34) -> dict:
    s=strategy_class(config)
    if daily.empty or hourly.empty:raise ValueError('missing 1D/1H history')
    days=daily.sort_values('close_time').to_dict('records')
    hours=hourly.sort_values('close_time').to_dict('records')
    first=utc(days[0]['close_time']);last=utc(days[-1]['close_time'])
    if first.year>2020:
        raise ValueError('native 1D indicators require full 2020 history warmup')
    di=0
    for h in hours:
        ht=utc(h['close_time'])
        # For equal-close timestamps, hour executes first, then final daily close.
        while di<len(days) and utc(days[di]['close_time']) < ht:
            # Only possible when hourly data are gapped. Refuse fabricated execution.
            raise ValueError('missing hourly candle at daily close '+str(days[di]['close_time']))
        s.on_hourly_closed_bar(h)
        if di<len(days) and utc(days[di]['close_time']) == ht:
            s.on_daily_closed_bar(days[di]);di+=1
    if di!=len(days):raise ValueError('hourly history does not cover daily history')
    return s.report()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--daily',required=True)
    p.add_argument('--hourly',required=True)
    p.add_argument('--out',default='cache/v34_complementary_1d_flip_report.json')
    p.add_argument('--tp-mode',choices=('fixed','structure'),default='fixed')
    p.add_argument('--max-risk-pct',type=float,default=3.0)
    p.add_argument('--risk-per-order-pct',type=float,default=1.0)
    p.add_argument('--expiry-hours',type=int,default=48)
    args=p.parse_args()
    config=V34Config(tp_mode=args.tp_mode,max_aggregate_risk_fraction=args.max_risk_pct/100,
                     risk_fraction=args.risk_per_order_pct/100,expiry_hours=args.expiry_hours)
    report=run(pd.read_csv(args.daily),pd.read_csv(args.hourly),config)
    path=Path(args.out);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['version','completed_count','win_count','win_rate',
          'completed_total_net_r','completed_mean_net_r','completed_net_pnl_usd',
          'realized_cash_equity','marked_equity','open_positions','pending_orders']},indent=2))
    print('saved:',path.resolve())

if __name__=='__main__':main()
