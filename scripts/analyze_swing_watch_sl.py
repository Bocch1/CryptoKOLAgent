from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import pandas as pd

THIS_FILE = Path(__file__).resolve()
ROOT_DIR = THIS_FILE.parent.parent if THIS_FILE.parent.name == "scripts" else THIS_FILE.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cryptokolagent.market_data.local_loader import LocalDataLoader

DEFAULT_REPORT = ROOT_DIR / "cache" / "swing_backtest_report.json"
DEFAULT_OUT_DIR = ROOT_DIR / "cache" / "swing_watch_sl_analysis"


def finite(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def ts(value: Any) -> Optional[pd.Timestamp]:
    if value in (None, ""):
        return None
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed).tz_convert(None)


def load_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"报告根节点必须是 dict: {path}")
    return payload


def clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        raise ValueError("行情数据为空")
    df = frame.copy()
    required = {"datetime", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"行情缺少字段: {sorted(missing)}")

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True).dt.tz_convert(None)
    if "close_time" in df.columns:
        df["close_time"] = pd.to_datetime(df["close_time"], errors="coerce", utc=True).dt.tz_convert(None)
    else:
        df["close_time"] = df["datetime"]

    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return (
        df.dropna(subset=["datetime", "close_time", "open", "high", "low", "close"])
        .sort_values("close_time", kind="stable")
        .drop_duplicates(subset=["datetime"], keep="last")
        .reset_index(drop=True)
    )


def atr14(df_4h: pd.DataFrame) -> pd.Series:
    prev_close = df_4h["close"].shift(1)
    tr = pd.concat(
        [
            df_4h["high"] - df_4h["low"],
            (df_4h["high"] - prev_close).abs(),
            (df_4h["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14, min_periods=5).mean()


def price_window(df: pd.DataFrame, start: pd.Timestamp, hours: int) -> pd.DataFrame:
    end = start + pd.Timedelta(hours=hours)
    return df.loc[(df["close_time"] > start) & (df["close_time"] <= end)]


def favorable_r(df: pd.DataFrame, *, direction: str, reference: float, risk: float) -> Optional[float]:
    if df.empty or risk <= 0:
        return None
    if direction == "LONG":
        return max(0.0, (float(df["high"].max()) - reference) / risk)
    if direction == "SHORT":
        return max(0.0, (reference - float(df["low"].min())) / risk)
    return None


def adverse_r(df: pd.DataFrame, *, direction: str, reference: float, risk: float) -> Optional[float]:
    if df.empty or risk <= 0:
        return None
    if direction == "LONG":
        return max(0.0, (reference - float(df["low"].min())) / risk)
    if direction == "SHORT":
        return max(0.0, (float(df["high"].max()) - reference) / risk)
    return None


def stop_overshoot_r(df: pd.DataFrame, *, direction: str, stop: float, risk: float) -> Optional[float]:
    if df.empty or risk <= 0:
        return None
    if direction == "LONG":
        return max(0.0, (stop - float(df["low"].min())) / risk)
    if direction == "SHORT":
        return max(0.0, (float(df["high"].max()) - stop) / risk)
    return None


def target_hit(df: pd.DataFrame, *, direction: str, target: Optional[float]) -> Optional[bool]:
    if target is None or df.empty:
        return None
    if direction == "LONG":
        return bool((df["high"] >= target).any())
    if direction == "SHORT":
        return bool((df["low"] <= target).any())
    return None


def lookup_atr(df_4h: pd.DataFrame, atr: pd.Series, when: Optional[pd.Timestamp]) -> Optional[float]:
    if when is None or df_4h.empty:
        return None
    idx = df_4h.index[df_4h["close_time"] <= when]
    if len(idx) == 0:
        return None
    value = finite(atr.iloc[int(idx[-1])])
    return value if value and value > 0 else None


def classify_loss(record: Mapping[str, Any], post72_mfe: Optional[float], post72_tp1: Optional[bool], overshoot24: Optional[float]) -> str:
    mfe = finite(record.get("mfe_r"), 0.0) or 0.0
    status = str(record.get("status") or "").upper()

    if mfe >= 1.0 and (finite(record.get("r_multiple"), 0.0) or 0.0) < 0:
        return "PROFIT_GIVEBACK"

    if "STOP" in status:
        recovered = (post72_mfe is not None and post72_mfe >= 1.0) or post72_tp1 is True
        shallow = overshoot24 is not None and overshoot24 <= 0.25
        if recovered and shallow:
            return "SL_TOO_TIGHT_SUSPECT"
        if mfe < 0.25 and (post72_mfe is None or post72_mfe < 0.5):
            return "SETUP_FAILED_EARLY"
        if mfe < 0.75:
            return "WEAK_FOLLOW_THROUGH"
        return "STOP_AFTER_PARTIAL_PROGRESS"

    if mfe < 0.25:
        return "SETUP_FAILED_EARLY"
    if mfe < 0.75:
        return "WEAK_FOLLOW_THROUGH"
    return "OTHER_LOSS"


def aggregate_watch(report: Mapping[str, Any]) -> Dict[str, Any]:
    summary = report.get("summary") if isinstance(report.get("summary"), Mapping) else {}
    obs = report.get("observability") if isinstance(report.get("observability"), Mapping) else {}

    states = summary.get("recommendation_state_counts") if isinstance(summary.get("recommendation_state_counts"), Mapping) else {}
    reasons = summary.get("recommendation_reason_counts") if isinstance(summary.get("recommendation_reason_counts"), Mapping) else {}
    blockers = obs.get("primary_blocker_counts") if isinstance(obs.get("primary_blocker_counts"), Mapping) else {}
    playbook_blockers = obs.get("playbook_primary_blockers") if isinstance(obs.get("playbook_primary_blockers"), Mapping) else {}

    scanned = int(summary.get("scanned_decisions") or 0)
    watch = int(states.get("WATCH") or 0)

    return {
        "scanned_decisions": scanned,
        "watch_decisions": watch,
        "watch_rate_pct": round(watch / scanned * 100.0, 3) if scanned else None,
        "decision_reason_counts": dict(sorted(reasons.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))),
        "unique_candidate_primary_blockers": dict(sorted(blockers.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))),
        "playbook_primary_blockers": playbook_blockers,
    }


def watch_candidate_rows(report: Mapping[str, Any], df_exec: Optional[pd.DataFrame], horizons: Iterable[int]) -> list[Dict[str, Any]]:
    registry = report.get("candidate_registry") if isinstance(report.get("candidate_registry"), list) else []
    rows: list[Dict[str, Any]] = []

    for item in registry:
        if not isinstance(item, Mapping):
            continue
        counts = item.get("recommendation_state_counts") if isinstance(item.get("recommendation_state_counts"), Mapping) else {}
        if int(counts.get("WATCH") or 0) <= 0 or int(counts.get("ACTIONABLE") or 0) > 0:
            continue

        latest = item.get("latest") if isinstance(item.get("latest"), Mapping) else {}
        direction = str(latest.get("direction") or "").upper()
        anchor = finite(latest.get("anchor_level"))
        invalidation = finite(latest.get("invalidation_level"))
        risk = abs(anchor - invalidation) if anchor is not None and invalidation is not None else None
        first_seen = ts(item.get("first_seen"))
        last_seen = ts(item.get("last_seen"))

        row: Dict[str, Any] = {
            "candidate_id": item.get("candidate_id"),
            "playbook": latest.get("playbook"),
            "direction": direction,
            "stage": latest.get("stage"),
            "first_seen": item.get("first_seen"),
            "last_seen": item.get("last_seen"),
            "watch_snapshots": int(counts.get("WATCH") or 0),
            "no_trade_snapshots": int(counts.get("NO_TRADE") or 0),
            "reason_codes": "|".join(str(x) for x in (latest.get("reason_codes") or [])),
            "evidence_score": finite(latest.get("evidence_score")),
            "evidence_confidence": finite(latest.get("evidence_confidence")),
            "anchor_level": anchor,
            "invalidation_level": invalidation,
            "structural_risk": risk,
        }

        if df_exec is not None and risk is not None and risk > 0 and direction in {"LONG", "SHORT"}:
            for base_name, base_time in (("first", first_seen), ("last", last_seen)):
                if base_time is None:
                    continue
                for hours in horizons:
                    w = price_window(df_exec, base_time, hours)
                    row[f"{base_name}_{hours}h_mfe_struct_r"] = favorable_r(
                        w, direction=direction, reference=float(anchor), risk=float(risk)
                    )
                    row[f"{base_name}_{hours}h_mae_struct_r"] = adverse_r(
                        w, direction=direction, reference=float(anchor), risk=float(risk)
                    )

        rows.append(row)

    return rows


def execution_rows(report: Mapping[str, Any], df_exec: Optional[pd.DataFrame], df_4h: Optional[pd.DataFrame], horizons: Iterable[int]) -> tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    records = report.get("execution_records") if isinstance(report.get("execution_records"), list) else []
    atr = atr14(df_4h) if df_4h is not None and not df_4h.empty else None

    losses: list[Dict[str, Any]] = []
    stop_rows: list[Dict[str, Any]] = []

    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        r_mult = finite(rec.get("r_multiple"), 0.0) or 0.0
        if r_mult >= 0:
            continue

        direction = str(rec.get("recommendation_action") or rec.get("action") or "").upper()
        fill = finite(rec.get("fill_price")) or finite(rec.get("entry_target"))
        stop = finite(rec.get("stop_loss"))
        risk = abs(fill - stop) if fill is not None and stop is not None else None
        targets = rec.get("take_profit_targets") if isinstance(rec.get("take_profit_targets"), list) else []
        tp1 = finite(targets[0]) if targets else None
        tp2 = finite(targets[1]) if len(targets) > 1 else None
        exit_time = ts(rec.get("exit_time"))
        decision_time = ts(rec.get("decision_time"))
        status = str(rec.get("status") or "").upper()

        row: Dict[str, Any] = {
            "candidate_id": rec.get("candidate_id"),
            "decision_time": rec.get("decision_time"),
            "fill_time": rec.get("fill_time"),
            "exit_time": rec.get("exit_time"),
            "playbook": rec.get("playbook"),
            "entry_mode": rec.get("entry_mode"),
            "direction": direction,
            "status": status,
            "r_multiple": r_mult,
            "mfe_r": finite(rec.get("mfe_r")),
            "mae_r": finite(rec.get("mae_r")),
            "entry": fill,
            "stop": stop,
            "risk_points": risk,
            "stop_distance_pct": (risk / fill * 100.0) if risk and fill else None,
            "tp1": tp1,
            "tp2": tp2,
            "tp1_r_from_fill": (abs(tp1 - fill) / risk) if tp1 is not None and fill is not None and risk else None,
            "tp2_r_from_fill": (abs(tp2 - fill) / risk) if tp2 is not None and fill is not None and risk else None,
            "evidence_score": finite(rec.get("evidence_score")),
            "gross_rr": finite(rec.get("gross_rr")),
            "net_rr": finite(rec.get("net_rr")),
            "same_bar_ambiguous": bool(rec.get("same_bar_ambiguous")),
        }

        if df_4h is not None and atr is not None and risk and decision_time is not None:
            atr_value = lookup_atr(df_4h, atr, decision_time)
            row["atr14_4h_at_decision"] = atr_value
            row["stop_distance_atr"] = risk / atr_value if atr_value else None

        post72_mfe: Optional[float] = None
        post72_tp1: Optional[bool] = None
        overshoot24: Optional[float] = None

        if df_exec is not None and exit_time is not None and risk and fill is not None and stop is not None and direction in {"LONG", "SHORT"}:
            for hours in horizons:
                w = price_window(df_exec, exit_time, hours)
                row[f"post_exit_{hours}h_mfe_r"] = favorable_r(w, direction=direction, reference=fill, risk=risk)
                row[f"post_exit_{hours}h_mae_r"] = adverse_r(w, direction=direction, reference=fill, risk=risk)
                row[f"post_exit_{hours}h_tp1_hit"] = target_hit(w, direction=direction, target=tp1)
                if hours == 72:
                    post72_mfe = row[f"post_exit_{hours}h_mfe_r"]
                    post72_tp1 = row[f"post_exit_{hours}h_tp1_hit"]
                if hours == 24:
                    overshoot24 = stop_overshoot_r(w, direction=direction, stop=stop, risk=risk)
                    row["post_stop_24h_overshoot_r"] = overshoot24

        row["loss_diagnosis"] = classify_loss(rec, post72_mfe, post72_tp1, overshoot24)
        losses.append(row)

        if "STOP" in status:
            stop_rows.append(dict(row))

    return losses, stop_rows


def distribution(values: Iterable[Optional[float]]) -> Dict[str, Optional[float]]:
    xs = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not xs:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    s = pd.Series(xs)
    return {
        "count": len(xs),
        "min": round(float(s.min()), 6),
        "median": round(float(s.median()), 6),
        "mean": round(float(s.mean()), 6),
        "max": round(float(s.max()), 6),
    }


def summarize_watch_rows(rows: list[Dict[str, Any]]) -> Dict[str, Any]:
    playbooks = Counter(str(r.get("playbook") or "UNKNOWN") for r in rows)
    stages = Counter(str(r.get("stage") or "UNKNOWN") for r in rows)
    reasons: Counter[str] = Counter()
    for row in rows:
        for reason in str(row.get("reason_codes") or "").split("|"):
            if reason:
                reasons[reason] += 1

    out: Dict[str, Any] = {
        "never_actionable_watch_candidates": len(rows),
        "by_playbook": dict(playbooks),
        "by_latest_stage": dict(stages),
        "latest_reason_codes": dict(reasons.most_common()),
        "evidence_score": distribution([finite(r.get("evidence_score")) for r in rows]),
    }

    for hours in (24, 72, 168):
        key = f"first_{hours}h_mfe_struct_r"
        vals = [finite(r.get(key)) for r in rows]
        valid = [x for x in vals if x is not None]
        out[f"first_seen_{hours}h_structural_excursion"] = {
            "distribution": distribution(valid),
            "gte_1r": sum(x >= 1.0 for x in valid),
            "gte_2r": sum(x >= 2.0 for x in valid),
        }
    return out


def summarize_losses(losses: list[Dict[str, Any]], stops: list[Dict[str, Any]]) -> Dict[str, Any]:
    diag = Counter(str(x.get("loss_diagnosis") or "UNKNOWN") for x in losses)
    by_playbook = defaultdict(lambda: {"count": 0, "total_r": 0.0})
    for row in losses:
        key = str(row.get("playbook") or "UNKNOWN")
        by_playbook[key]["count"] += 1
        by_playbook[key]["total_r"] += float(row.get("r_multiple") or 0.0)

    return {
        "loss_count": len(losses),
        "stop_loss_count": len(stops),
        "loss_diagnosis_counts": dict(diag),
        "losses_by_playbook": {
            k: {"count": v["count"], "total_r": round(v["total_r"], 6)}
            for k, v in by_playbook.items()
        },
        "loss_mfe_r": distribution([finite(x.get("mfe_r")) for x in losses]),
        "loss_mae_r": distribution([finite(x.get("mae_r")) for x in losses]),
        "stop_distance_atr": distribution([finite(x.get("stop_distance_atr")) for x in stops]),
        "stops_with_mfe_ge_0_5r": sum((finite(x.get("mfe_r"), 0.0) or 0.0) >= 0.5 for x in stops),
        "stops_with_mfe_ge_1r": sum((finite(x.get("mfe_r"), 0.0) or 0.0) >= 1.0 for x in stops),
        "stops_reaching_1r_after_exit_72h": sum((finite(x.get("post_exit_72h_mfe_r"), 0.0) or 0.0) >= 1.0 for x in stops),
        "stops_reaching_original_tp1_after_exit_72h": sum(x.get("post_exit_72h_tp1_hit") is True for x in stops),
        "tight_stop_suspects": sum(x.get("loss_diagnosis") == "SL_TOO_TIGHT_SUSPECT" for x in stops),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze existing Swing backtest WATCH and SL behavior without rerunning recommendations.")
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--horizons", default="24,72,168", help="Hours after WATCH/exit to inspect, default 24,72,168")
    args = parser.parse_args()

    report_path = Path(args.report)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = load_json(report_path)
    params = report.get("parameters") if isinstance(report.get("parameters"), Mapping) else {}
    symbol = str(params.get("symbol") or "BTCUSDT")
    market_type = str(params.get("market_type") or "PERPETUAL")
    horizons = sorted({int(x.strip()) for x in str(args.horizons).split(",") if x.strip() and int(x.strip()) > 0})

    df_exec: Optional[pd.DataFrame] = None
    df_4h: Optional[pd.DataFrame] = None
    data_warning: Optional[str] = None

    try:
        loader = LocalDataLoader(symbol=symbol, market_type=market_type)
        try:
            df_exec = clean_frame(loader.load_timeframe("1h"))
        except FileNotFoundError:
            df_exec = clean_frame(loader.load_timeframe("4h"))
        df_4h = clean_frame(loader.load_timeframe("4h"))
    except Exception as exc:  # analysis still works without market data
        data_warning = f"无法加载本地行情，跳过 WATCH future excursion / post-SL recovery: {exc}"

    watch_agg = aggregate_watch(report)
    watch_rows = watch_candidate_rows(report, df_exec, horizons)
    loss_rows, stop_rows = execution_rows(report, df_exec, df_4h, horizons)

    summary = {
        "source_report": str(report_path),
        "symbol": symbol,
        "market_type": market_type,
        "data_warning": data_warning,
        "watch": {
            **watch_agg,
            "selected_never_actionable_watch": summarize_watch_rows(watch_rows),
            "coverage_note": (
                "Existing report does not persist every WATCH decision snapshot. "
                "Future-excursion audit uses candidate_registry candidates that had WATCH and never became ACTIONABLE. "
                "Aggregate decision reasons and observability blockers still cover the saved report statistics."
            ),
        },
        "loss_and_sl": summarize_losses(loss_rows, stop_rows),
    }

    (out_dir / "watch_sl_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    pd.DataFrame(watch_rows).to_csv(out_dir / "watch_candidates.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(loss_rows).to_csv(out_dir / "loss_trades.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(stop_rows).to_csv(out_dir / "stop_loss_audit.csv", index=False, encoding="utf-8-sig")

    print("\n=== WATCH / SL Diagnosis ===")
    print(f"Report: {report_path}")
    print(f"WATCH decisions: {watch_agg['watch_decisions']} / {watch_agg['scanned_decisions']} ({watch_agg['watch_rate_pct']}%)")
    print(f"Never-actionable WATCH candidates saved in registry: {len(watch_rows)}")
    print("Top unique-candidate blockers:")
    for k, v in list(watch_agg["unique_candidate_primary_blockers"].items())[:10]:
        print(f"  {k}: {v}")

    sl = summary["loss_and_sl"]
    print(f"\nLoss trades: {sl['loss_count']} | Stop-loss exits: {sl['stop_loss_count']}")
    print("Loss diagnosis:")
    for k, v in sl["loss_diagnosis_counts"].items():
        print(f"  {k}: {v}")
    print(f"Stops MFE >= 0.5R before exit: {sl['stops_with_mfe_ge_0_5r']}")
    print(f"Stops MFE >= 1.0R before exit: {sl['stops_with_mfe_ge_1r']}")
    print(f"Stops reaching >=1R again within 72h after exit: {sl['stops_reaching_1r_after_exit_72h']}")
    print(f"Stops reaching original TP1 within 72h after exit: {sl['stops_reaching_original_tp1_after_exit_72h']}")
    print(f"Tight-stop suspects: {sl['tight_stop_suspects']}")

    if data_warning:
        print(f"\nWARNING: {data_warning}")

    print(f"\nSaved to: {out_dir}")
    print("  watch_sl_summary.json")
    print("  watch_candidates.csv")
    print("  loss_trades.csv")
    print("  stop_loss_audit.csv")


if __name__ == "__main__":
    main()
