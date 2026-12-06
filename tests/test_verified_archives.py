"""Offline contract tests for user-supplied, verified archive imports."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import zipfile
from pathlib import Path

import pandas as pd
import numpy as np
import pytest

FILE = Path(__file__).resolve().parents[1] / "scripts" / "import_verified_market_archives.py"
spec = importlib.util.spec_from_file_location("verified_import", FILE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def archives(root, market, timeframe, date, *, kind="daily", rows=None, checksum=True, micro=False, tamper=False):
    category = "futures/um" if market == "PERPETUAL" else "spot"
    folder = root / "data" / category / kind / "klines" / "BTCUSDT" / timeframe
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"BTCUSDT-{timeframe}-{date}.zip"
    step = module.PERIODS[timeframe]
    if rows is None:
        start = pd.Timestamp(date + ("-01" if kind == "monthly" else ""))
        rows = [start] if timeframe == "1d" and kind == "daily" else [start, start + step]
    out=[]
    for i, ts in enumerate(rows):
        end=ts+step-pd.Timedelta(milliseconds=1)
        val=41_000+i*40
        multiplier = 1_000_000 if micro else 1000
        out.append([int(ts.value//(1000 if micro else 1_000_000)), val, val+100, val-100, val+10, 3.0,
                    int(end.value//(1000 if micro else 1_000_000)), 0, 0, 0, 0, 0])
    contents="\n".join(",".join(str(x) for x in line) for line in out).encode()
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(path.stem+".csv",contents)
    blob=mem.getvalue()
    path.write_bytes(blob)
    if checksum:
        digest=hashlib.sha256(blob).hexdigest()
        (folder / (path.name+".CHECKSUM")).write_text(digest+"  "+path.name)
    if tamper:
        path.write_bytes(blob+b"tampered")
    return path


@pytest.mark.parametrize("tf",["1h","4h","1d"])
def test_verified_archive_round_trip(tmp_path,tf):
    archives(tmp_path,"PERPETUAL",tf,"2024-01-15")
    incoming, provenance=module.discover(tmp_path,"BTCUSDT","PERPETUAL",tf,pd.Timestamp("2025-01-01"))
    assert len(incoming)==(1 if tf=="1d" else 2)
    assert len(provenance)==1
    assert incoming.high.iloc[0]==41100


def test_bad_checksum_rejected(tmp_path):
    archives(tmp_path,"PERPETUAL","4h","2024-01-15",tamper=True)
    with pytest.raises(module.ImportRejected,match="SHA256"):
        module.discover(tmp_path,"BTCUSDT","PERPETUAL","4h",pd.Timestamp("2025-01-01"))


def test_market_namespace_isolated(tmp_path):
    archives(tmp_path,"PERPETUAL","4h","2024-01-15")
    with pytest.raises(module.ImportRejected,match="No verified SPOT"):
        module.discover(tmp_path,"BTCUSDT","SPOT","4h",pd.Timestamp("2025-01-01"))


def test_spot_microsecond_conversion(tmp_path):
    archives(tmp_path,"SPOT","1d","2025-05-01",micro=True)
    result,_=module.discover(tmp_path,"BTCUSDT","SPOT","1d",pd.Timestamp("2026-01-01"))
    assert result.iloc[0].open_time == pd.Timestamp("2025-05-01")


def test_unclosed_rejected(tmp_path):
    archives(tmp_path,"PERPETUAL","4h","2026-10-20")
    with pytest.raises(module.ImportRejected,match="Unclosed"):
        module.discover(tmp_path,"BTCUSDT","PERPETUAL","4h",pd.Timestamp("2026-10-20 01:00"))


def test_forged_timeframe_alignment_rejected(tmp_path):
    archives(tmp_path,"PERPETUAL","4h","2024-01-15",rows=[pd.Timestamp("2024-01-15 01:00")])
    with pytest.raises(module.ImportRejected,match="alignment"):
        module.discover(tmp_path,"BTCUSDT","PERPETUAL","4h",pd.Timestamp("2025-01-01"))


class FakeStore:
    def __init__(self, frame=None):
        self.frame = frame if frame is not None else pd.DataFrame()
    def load_cached(self,symbol,tf,market):
        return self.frame
    def _normalize_frame(self,frame,tf):
        frame=frame.copy()
        if "datetime" not in frame:
            frame["datetime"]=frame.open_time
        return frame
    def _merge_frames(self,frames,tf,cutoff):
        return pd.concat(frames,ignore_index=True).sort_values("datetime").reset_index(drop=True)


def test_safe_tail_append(tmp_path):
    archives(tmp_path,"PERPETUAL","4h","2024-01-15")
    new,_=module.discover(tmp_path,"BTCUSDT","PERPETUAL","4h",pd.Timestamp("2025-01-01"))
    old=new.iloc[:1].copy();old["datetime"]=old.open_time
    merged,before,count=module.build_import(FakeStore(old),new,"BTCUSDT","4h","PERPETUAL")
    assert (before,count,len(merged))==(1,1,2)


def test_cache_price_conflict_rejected(tmp_path):
    archives(tmp_path,"PERPETUAL","4h","2024-01-15")
    new,_=module.discover(tmp_path,"BTCUSDT","PERPETUAL","4h",pd.Timestamp("2025-01-01"))
    old=new.iloc[:1].copy(); old["datetime"]=old.open_time;old.loc[old.index[0],"high"]+=4
    with pytest.raises(module.ImportRejected,match="disagrees"):
        module.build_import(FakeStore(old),new,"BTCUSDT","4h","PERPETUAL")


def test_missing_tail_rejected(tmp_path):
    archives(tmp_path,"PERPETUAL","4h","2024-01-16")
    new,_=module.discover(tmp_path,"BTCUSDT","PERPETUAL","4h",pd.Timestamp("2025-01-01"))
    old=new.iloc[:1].copy();old["datetime"]=pd.Timestamp("2024-01-14 00:00")
    old["open_time"]=old["datetime"]
    with pytest.raises(module.ImportRejected,match="Gap after"):
        module.build_import(FakeStore(old),new,"BTCUSDT","4h","PERPETUAL")


def test_archive_internal_gap_rejected(tmp_path):
    archives(tmp_path,"PERPETUAL","4h","2024-01-15",rows=[pd.Timestamp("2024-01-15"),pd.Timestamp("2024-01-15 08:00")])
    with pytest.raises(module.ImportRejected,match="Gap inside"):
        module.discover(tmp_path,"BTCUSDT","PERPETUAL","4h",pd.Timestamp("2025-01-01"))


def test_invalid_checksum_missing(tmp_path):
    archives(tmp_path,"PERPETUAL","4h","2024-01-15",checksum=False)
    with pytest.raises(module.ImportRejected,match="Missing CHECKSUM"):
        module.discover(tmp_path,"BTCUSDT","PERPETUAL","4h",pd.Timestamp("2025-01-01"))

class FileStore(FakeStore):
    def __init__(self, path, *, fail_metadata_for=None):
        super().__init__(pd.DataFrame())
        self.path = path
        self.fail_metadata_for = fail_metadata_for
    def normalize_symbol(self,symbol):
        return symbol
    def cache_path(self,symbol,tf,market):
        return self.path / f"{symbol}_{market}_{tf}.csv"
    def metadata_path(self,symbol,tf,market):
        return self.path / f"{symbol}_{market}_{tf}.meta.json"
    def _write_cache(self,symbol,tf,frame,market):
        self.cache_path(symbol,tf,market).write_text(frame.to_csv(index=False))
    def _window(self,*args,**kwargs):
        return {"source": kwargs.get("source")}
    def _write_metadata(self,symbol,tf,frame,market):
        if tf==self.fail_metadata_for:
            raise OSError("Simulated write failure")
        self.metadata_path(symbol,tf,market).write_text("safe metadata")


def _use_store(monkeypatch,store):
    import types,sys
    for part in ["cryptokolagent", "cryptokolagent.market_data"]:
        m=types.ModuleType(part)
        m.__path__=[]
        monkeypatch.setitem(sys.modules,part,m)
    m=types.ModuleType("cryptokolagent.market_data.incremental_store")
    m.IncrementalMarketDataStore=lambda:store
    monkeypatch.setitem(sys.modules,"cryptokolagent.market_data.incremental_store",m)


def test_two_timeframe_commit(tmp_path,monkeypatch):
    root=tmp_path/"project"; path=root/"src/cryptokolagent/market_data/incremental_store.py"
    path.parent.mkdir(parents=True)
    path.write_text("store module")
    archive=tmp_path/"archives"
    archives(archive,"PERPETUAL","4h","2024-01-15")
    archives(archive,"PERPETUAL","1d","2024-01-15")
    store = FileStore(tmp_path)
    report=module.execute(root,archive,"BTCUSDT","PERPETUAL",["4h","1d"],commit=True,store=store)
    assert report["status"]=="VERIFIED_ARCHIVES_IMPORTED"
    assert (tmp_path/"BTCUSDT_PERPETUAL_4h.csv").is_file()
    assert (tmp_path/"BTCUSDT_PERPETUAL_1d.meta.json").is_file()


def test_two_timeframe_write_failure_rolls_back(tmp_path,monkeypatch):
    root=tmp_path/"project"; path=root/"src/cryptokolagent/market_data/incremental_store.py"
    path.parent.mkdir(parents=True)
    path.write_text("store module")
    archive=tmp_path/"archives"
    archives(archive,"PERPETUAL","4h","2024-01-15")
    archives(archive,"PERPETUAL","1d","2024-01-15")
    store=FileStore(tmp_path,fail_metadata_for="1d")
    store.cache_path("BTCUSDT","4h","PERPETUAL").write_bytes(b"original 4h cache")
    with pytest.raises(OSError,match="Simulated"):
        module.execute(root,archive,"BTCUSDT","PERPETUAL",["4h","1d"],commit=True,store=store)
    assert store.cache_path("BTCUSDT","4h","PERPETUAL").read_bytes()==b"original 4h cache"
    assert not store.cache_path("BTCUSDT","1d","PERPETUAL").exists()
    assert not store.metadata_path("BTCUSDT","4h","PERPETUAL").exists()


def test_dry_run_does_not_write(tmp_path,monkeypatch):
    root=tmp_path/"project";path=root/"src/cryptokolagent/market_data/incremental_store.py"
    path.parent.mkdir(parents=True)
    path.write_text("store module")
    archive=tmp_path/"archives"
    archives(archive,"PERPETUAL","4h","2024-01-15")
    store = FileStore(tmp_path)
    result=module.execute(root,archive,"BTCUSDT","PERPETUAL",["4h"],commit=False,store=store)
    assert result["status"]=="VERIFIED_ARCHIVES_DRY_RUN"
    assert not (tmp_path/"BTCUSDT_PERPETUAL_4h.csv").exists()
