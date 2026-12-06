"""Unit and event-parity tests; no unuploaded BTC OHLC cache is assumed."""
from __future__ import annotations

import ast
import csv
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from cryptokolagent.analysis.market_structure.daily_candidate import NativeDailyZoneTape, active_from_events
from cryptokolagent.analysis.market_structure.price_action import generate_events
from cryptokolagent.analysis.market_structure.order_blocks import generate_lookback_events


def synthetic(n=250):
    rows=[]
    for i in range(n):
        t=pd.Timestamp('2020-01-01',tz='UTC')+pd.Timedelta(days=i)
        c=10000+600*np.sin(i*0.14)+250*np.sin(i*0.027)+i*5
        o=c-90*np.cos(i*0.3)
        h=max(o,c)+70+20*np.sin(i*.2)**2
        lo=min(o,c)-75-30*np.cos(i*.25)**2
        rows.append(dict(datetime=t,close_time=t+pd.Timedelta(days=1)-pd.Timedelta(milliseconds=1),
                         open=o,high=h,low=lo,close=c))
    return pd.DataFrame(rows)


def test_exact_native_event_parity_and_incremental_feed():
    df=synthetic()
    expected_p=generate_events(df,rank='LONG',use_body=True,source_tf='1D')
    expected_o=generate_lookback_events(df,length=10,use_body=False,source_tf='1D')
    tape=NativeDailyZoneTape()
    tape.append(df.iloc[:135],through=df.close_time.iloc[134])
    tape.append(df.iloc[100:],through=df.close_time.iloc[-1])
    assert tape.pure.events == expected_p
    assert tape.lookback.events == expected_o
    assert len(tape.active(df.close_time.iloc[-1])) >= 1
    assert tape.first_close == df.close_time.iloc[0]


def test_no_future_daily_bar_consumed():
    df=synthetic(100)
    tape=NativeDailyZoneTape()
    tape.append(df,through=df.close_time.iloc[35])
    assert len(tape.pure.close_times)==36
    tape.append(df,through=df.close_time.iloc[60])
    assert len(tape.pure.close_times)==61
    assert all(pd.Timestamp(e['timestamp']) <= df.close_time.iloc[60] for e in tape.pure.events)


def test_missing_or_corrected_history_fail_closed():
    df=synthetic(100)
    tape=NativeDailyZoneTape()
    tape.append(df.iloc[:60], through=df.close_time.iloc[59])
    modified=df.iloc[:60].copy()
    modified.loc[9,'high']+=10
    with pytest.raises(ValueError,match='HISTORICAL_CANDLE_CHANGED'):
        tape.append(modified, through=df.close_time.iloc[59])
    with pytest.raises(ValueError,match='HISTORY_GAP'):
        tape.append(df.iloc[61:], through=df.close_time.iloc[-1])


def z(algorithm,id,role,low,high,wick_low,wick_high,event='CREATE',time='2024-01-01'):
    return dict(algorithm=algorithm,zone_id=id,event=event,role=role,low=low,high=high,
                core_low=low,core_high=high,wick_low=wick_low,wick_high=wick_high,
                timestamp=time,confirmed_at=time,source_tf='1D')


def test_native_entry_and_stop_same_zone_without_mix():
    tape=NativeDailyZoneTape()
    tape.active=lambda at: [
        z('PURE','PPA:1D:LONG:BULLISH:7:17','SUPPORT',95,97,90,98),
        z('LOOKBACK','OBB:1D:LOOKBACK_10:BEARISH:12:18','RESISTANCE',112,119,109,120),
    ]
    tape.atr=lambda at: 10.0
    facts=tape.facts(as_of='2024-06-01',close_price=101,atr_for_distance=7)
    assert facts['entry_zone_id']=='PPA:1D:LONG:BULLISH:7:17'
    assert facts['zone_low']==95 and facts['zone_high']==97
    assert facts['structural_invalidation']==90
    assert facts['native_stop_buffer_price']==1.5
    assert facts['sr_target_zones'][0]['zone_id'].startswith('OBB:1D:')
    # A real support remains a valid entry-zone fact even if no native
    # resistance exists. It must not fabricate a take-profit area.
    tape.active=lambda at: [z('PURE','PPA:1D:LONG:BULLISH:7:17','SUPPORT',95,97,90,98)]
    no_opponent=tape.facts(as_of='2024-06-01',close_price=101,atr_for_distance=7)
    assert no_opponent['entry_zone_id']=='PPA:1D:LONG:BULLISH:7:17'
    assert no_opponent['sr_target_zones']==[]
    assert no_opponent['native_1d_opposing_target_available'] is False
    assert no_opponent['opposing_zone_center'] is None


def test_opposing_short_native_zone():
    tape=NativeDailyZoneTape()
    tape.active=lambda at: [
        z('PURE','PPA:1D:LONG:BEARISH:7:17','RESISTANCE',104,106,102,113),
        z('LOOKBACK','OBB:1D:LOOKBACK_10:BULLISH:12:18','SUPPORT',81,85,75,88),
    ]
    tape.atr=lambda at: 8.
    facts=tape.facts(as_of='2024-06-01',close_price=100,atr_for_distance=7)
    assert facts['trade_direction']=='SHORT'
    assert facts['structural_invalidation']==113
    assert facts['native_stop_buffer_price']==1.2


def test_lifecycle_flip_and_remove_caused_only_by_native_events():
    events=[z('PURE','PPA:1D:LONG:BULLISH:7:17','SUPPORT',90,91,87,94,'CREATE','2024-01-01'),
            z('PURE','PPA:1D:LONG:BULLISH:7:17','RESISTANCE',90,91,87,94,'FLIP','2024-01-05'),
            z('PURE','PPA:1D:LONG:BULLISH:7:17','RESISTANCE',90,91,87,94,'REMOVE','2024-01-09')]
    assert [e['role'] for e in active_from_events(events,'2024-01-03')]==['SUPPORT']
    assert [e['role'] for e in active_from_events(events,'2024-01-06')]==['RESISTANCE']
    assert active_from_events(events,'2024-01-10')==[]


def test_screener_code_has_native_bridge_and_legacy_switch():
    source=(ROOT / 'src' / 'cryptokolagent' / 'strategies' / 'swing' / 'candidate_screener.py').read_text(encoding='utf-8')
    tree=ast.parse(source)
    assert any(isinstance(n,ast.ClassDef) and n.name=='SwingScreener' for n in tree.body)
    assert 'NativeDailyZoneTape' in source
    assert 'native_1d_zone_mode: str = "NATIVE_1D"' in source
    assert 'self.native_1d_tape.facts(' in source
    assert '"native_1d_zone": dict(native)' in source
    assert 'NATIVE_1D_BTC_2020_PREWARM_REQUIRED' in source
    assert '"stop_buffer_price": float(structure_zone_facts["native_stop_buffer_price"])' in source


def test_uploaded_v2348_active_snapshot_event_parity_when_available():
    # The uploaded reports are not bundled in the patch; this checks the
    # as-of replay against actual research output where the files are mounted.
    events_path=Path('/mnt/data/native_daily_events_v23_48.csv')
    active_path=Path('/mnt/data/native_daily_asof_zones_v23_48.csv')
    if not events_path.exists() or not active_path.exists():
        pytest.skip('v23.48 research CSV not bundled')
    with events_path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        row['timestamp']=row['confirmed_at']
    with active_path.open(encoding='utf-8-sig',newline='') as f:
        expected=list(csv.DictReader(f))
    current=active_from_events(rows,'2025-03-01T23:59:59.999Z')
    assert len(current)==45
    actual={(x['algorithm'],x['zone_id']):(x['event'],x['role'],x['low'],x['high']) for x in current}
    known={(x['algorithm'],x['zone_id']):(x['event'],x['role'],x['low'],x['high']) for x in expected}
    assert actual==known


def test_real_screener_packet_passes_native_stop_contract():
    """Extract the actual patched Screener's setup packet without agent-schema deps."""
    import typing
    from cryptokolagent.analysis.market_structure.zone_stop import stop_outside_native_wick
    source=(ROOT / 'src' / 'cryptokolagent' / 'strategies' / 'swing' / 'candidate_screener.py').read_text(encoding='utf-8')
    module=ast.parse(source)
    screener=next(n for n in module.body if isinstance(n,ast.ClassDef) and n.name=='SwingScreener')
    method=next(n for n in screener.body if isinstance(n,ast.FunctionDef) and n.name=='_passive_confluence_facts')
    # Strip the method decorator; call with a simple self instance.
    fn=ast.FunctionDef(name=method.name,args=method.args,body=method.body,
                       decorator_list=[],returns=method.returns,type_comment=None)
    namespace={'Mapping':typing.Mapping,'Optional':typing.Optional,'Dict':dict,'Any':typing.Any}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'<screener_extract>','exec'),namespace)
    tape=NativeDailyZoneTape()
    tape.active=lambda _: [
        z('PURE','PPA:1D:LONG:BULLISH:7:17','SUPPORT',95,97,90,98),
        z('LOOKBACK','OBB:1D:LOOKBACK_10:BEARISH:12:18','RESISTANCE',112,119,109,120)]
    tape.atr=lambda _:10.0
    facts=tape.facts(as_of='2024-06-01',close_price=101,atr_for_distance=7)
    setup=namespace['_passive_confluence_facts'](SimpleNamespace(_finite=lambda v,d=0.:float(v or d)),structure_zone_facts=facts)
    assert setup['native_1d_zone']['zone_id']==setup['zone_id']
    assert setup['stop_buffer_price']==1.5
    stop=stop_outside_native_wick(side='LONG',entry=96,zone=setup['native_1d_zone'],
            expected_zone_id=setup['zone_id'],decision_time='2024-06-01',
            explicit_buffer_price=setup['stop_buffer_price'])
    assert stop.stop==88.5
    assert stop.structural_boundary==90
