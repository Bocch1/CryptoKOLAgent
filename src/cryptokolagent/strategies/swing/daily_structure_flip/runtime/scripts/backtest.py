r"""BTC v35 volume-participation 1D FLIP paper replay, no live orders.

PowerShell:
python scripts\backtest.py --daily research_data\BTC_USDT_PERPETUAL_1d.csv --hourly research_data\BTC_USDT_PERPETUAL_1h.csv --out cache\v35_paper.json
"""
import argparse,json,sys
from pathlib import Path
import pandas as pd
if __name__=='__main__' and __package__ is None:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.strategies.swing.structure_flip import Complementary1DFlipV35,V35Config
from scripts.backtest_core import run as run_stream

def run(daily,hourly,config:V35Config|None=None):
    return run_stream(daily,hourly,config or V35Config(),strategy_class=Complementary1DFlipV35)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--daily',required=True);p.add_argument('--hourly',required=True)
    p.add_argument('--out',default='cache/v35_volume_paper.json')
    p.add_argument('--participation-days',type=int,default=5)
    p.add_argument('--minimum-relative-volume',type=float,default=1.0)
    p.add_argument('--no-volume-filter',action='store_true')
    p.add_argument('--tp-mode',choices=['fixed','structure'],default='fixed')
    args=p.parse_args()
    config=V35Config(participation_days=args.participation_days,
         minimum_relative_volume=args.minimum_relative_volume,
         lookback_volume_confirmation=not args.no_volume_filter,tp_mode=args.tp_mode)
    report=run(pd.read_csv(args.daily),pd.read_csv(args.hourly),config)
    f=Path(args.out);f.parent.mkdir(parents=True,exist_ok=True)
    f.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf8')
    print(json.dumps({k:report[k] for k in ['version','completed_count','win_count','win_rate',
       'completed_total_net_r','completed_mean_net_r','realized_cash_equity',
       'max_hourly_mark_drawdown_pct','open_positions','pending_orders']},indent=2))
    print('saved:',f.resolve())
if __name__=='__main__':main()
