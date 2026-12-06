"""Counterfactual audit for rejected Swing opportunities.

Research-only.  The official v23 RecommendationEngine path is never modified.

The audit asks:
1. Which rejected candidates had a causal TradePlan already available?
2. Which candidates were blocked only by readiness/lifecycle and would otherwise
   build the same v23 plan if that one gate were removed?
3. Among those counterfactual trades, which rejected candidates later won/lost?
4. What features are common among missed winners versus rejected losers?
5. For each single blocker, what is the marginal winner/loser/R trade-off if
   only that blocker were changed?

No threshold, TP, target ranking, support/resistance selection, regime rule,
entry geometry, risk rule or evaluator behavior is changed by this script.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, Mapping, Optional

import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn, TimeElapsedColumn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.schemas import MarketSnapshot, RecommendationRequest, SwingCandidate, TradePlan
from cryptokolagent.market_data.local_loader import LocalDataLoader
from cryptokolagent.strategies.swing.execution_evaluator import SwingTradeEvaluator
from cryptokolagent.analysis.indicators.swing_features import build_swing_features
from cryptokolagent.strategies.swing.trade_planner import SwingTradePlanner
from engine.recommendation_engine import RecommendationEngine

console = Console()
REPORT_FILE = ROOT_DIR / "cache" / "swing_rejected_opportunity_audit.json"

READINESS_REASONS = {
    "SETUP_NOT_READY",
    "WAITING_RETEST",
    "WAITING_RECLAIM",
    "WAITING_RETEST_OR_HIGH_QUALITY_LOCATION",
    "MOMENTUM_ENTRY_NOT_READY",
}

INFO_REASONS = {
    "WATCH",
    "NO_TRADE",
    "ACTIONABLE",
    "SETUP_READY",
    "PRICE_ACTION_CONFIRMED",
    "PASSIVE_LIMIT_READY",
    "CONFIRMATION_ENTRY_READY",
    "LOCATION_CONFLUENCE_READY",
    "MOMENTUM_ENTRY_READY",
    "MOMENTUM_SETUP_DETECTED",
}


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _time(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in ("datetime", "open_time", "close_time"):
        if column in result.columns:
            result[column] = pd.to_datetime(result[column], errors="coerce")
            if getattr(result[column].dt, "tz", None) is not None:
                result[column] = result[column].dt.tz_convert("UTC").dt.tz_localize(None)
    return result


def _execution_future(
    df: pd.DataFrame,
    *,
    decision_time: pd.Timestamp,
    max_bars: int,
) -> pd.DataFrame:
    time_column = "close_time" if "close_time" in df.columns else "datetime"
    future = df.loc[df[time_column] > decision_time].head(max(int(max_bars), 1)).copy()
    if "datetime" not in future.columns:
        future["datetime"] = future[time_column]
    return future.reset_index(drop=True)


def _base_event(candidate: SwingCandidate) -> Optional[Any]:
    expected = {
        "TREND_CONTINUATION": "BOS",
        "BREAKOUT_ACCEPTANCE": "BREAKOUT",
        "MSS_REVERSAL": "MSS",
        "LIQUIDITY_RECLAIM": "LIQUIDITY_SWEEP",
    }
    event_type = expected.get(str(candidate.playbook).upper())
    if not event_type:
        return None
    for event in candidate.events:
        if str(event.event_type).upper() == event_type:
            return event
    return None


def _details(candidate: SwingCandidate) -> Dict[str, Any]:
    event = _base_event(candidate)
    details = getattr(event, "details", None) if event is not None else None
    return dict(details) if isinstance(details, Mapping) else {}


def _setup_facts(candidate: SwingCandidate) -> Dict[str, Any]:
    value = _details(candidate).get("setup_facts")
    return dict(value) if isinstance(value, Mapping) else {}


def _participation_facts(candidate: SwingCandidate) -> Dict[str, Any]:
    value = _details(candidate).get("participation_facts")
    return dict(value) if isinstance(value, Mapping) else {}


def _regime_facts(candidate: SwingCandidate) -> Dict[str, Any]:
    value = _details(candidate).get("regime_contract_facts")
    return dict(value) if isinstance(value, Mapping) else {}


def _entry_policy(candidate: SwingCandidate) -> str:
    setup = _setup_facts(candidate)
    momentum = _details(candidate).get("momentum_facts")
    momentum = dict(momentum) if isinstance(momentum, Mapping) else {}
    if str(setup.get("entry_policy") or "").upper() == "PASSIVE_LIMIT":
        return "PASSIVE_LIMIT"
    if str(momentum.get("entry_policy") or "").upper() == "MOMENTUM":
        return "MOMENTUM"
    return "CONFIRMATION"


def _reason_family(reason: Any) -> str:
    text = str(reason or "").upper().strip()
    if not text or text in INFO_REASONS:
        return ""
    if text in READINESS_REASONS or text.startswith("WAITING_"):
        return "READINESS"
    if "OBSTACLE" in text or "BARRIER" in text:
        return "NEAR_OBSTACLE"
    if "TP1" in text:
        return "TP1_SPACE"
    if "TP2" in text or "STRATEGIC_TARGET" in text:
        return "TP2_SPACE"
    if "TARGET" in text:
        return "TARGET_OTHER"
    if "MSS" in text:
        return "MSS_CONTEXT"
    if "REGIME" in text or "DAILY_TREND" in text or "H4_TREND" in text:
        return "REGIME"
    if "RISK" in text or "POSITION" in text or "LEVERAGE" in text or "LIQUIDATION" in text:
        return "RISK"
    if "EVIDENCE" in text:
        return "EVIDENCE"
    if "ENTRY" in text:
        return "ENTRY"
    return text


def _blocker_families(reasons: Iterable[Any]) -> list[str]:
    families: list[str] = []
    for reason in reasons:
        family = _reason_family(reason)
        if family and family not in families:
            families.append(family)
    return families


def _wilder_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0.0, float("nan"))
    return 100.0 - 100.0 / (1.0 + rs)


def _atr(frame: pd.DataFrame, length: int = 14) -> pd.Series:
    high = pd.to_numeric(frame["high"], errors="coerce")
    low = pd.to_numeric(frame["low"], errors="coerce")
    close = pd.to_numeric(frame["close"], errors="coerce")
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def _technical_snapshot(frame: pd.DataFrame, direction: str) -> Dict[str, Any]:
    if frame.empty or len(frame) < 30:
        return {}
    close = pd.to_numeric(frame["close"], errors="coerce")
    high = pd.to_numeric(frame["high"], errors="coerce")
    low = pd.to_numeric(frame["low"], errors="coerce")
    volume = pd.to_numeric(frame.get("volume", pd.Series(index=frame.index, dtype=float)), errors="coerce")

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal
    rsi = _wilder_rsi(close, 14)
    rolling_low = low.rolling(14).min()
    rolling_high = high.rolling(14).max()
    stoch_k = 100.0 * (close - rolling_low) / (rolling_high - rolling_low).replace(0.0, float("nan"))
    stoch_d = stoch_k.rolling(3).mean()
    roc12 = close.pct_change(12) * 100.0
    atr14 = _atr(frame, 14)
    atr_ratio = atr14 / atr14.rolling(20).mean()
    rel_volume = volume / volume.rolling(20).mean() if not volume.empty else pd.Series(dtype=float)

    long_side = str(direction).upper() == "LONG"
    trend_aligned = bool(ema20.iloc[-1] > ema50.iloc[-1]) if long_side else bool(ema20.iloc[-1] < ema50.iloc[-1])
    slope_aligned = bool(ema20.iloc[-1] > ema20.iloc[-4]) if long_side else bool(ema20.iloc[-1] < ema20.iloc[-4])
    cross_now = (ema20 > ema50) if long_side else (ema20 < ema50)
    recent_cross = bool(cross_now.iloc[-1] and not bool(cross_now.iloc[-4])) if len(cross_now) >= 4 else False
    rsi_value = _finite(rsi.iloc[-1], float("nan"))
    rsi_aligned = bool(50.0 <= rsi_value <= 75.0) if long_side else bool(25.0 <= rsi_value <= 50.0)
    macd_aligned = bool(macd_hist.iloc[-1] > 0) if long_side else bool(macd_hist.iloc[-1] < 0)
    stoch_aligned = bool(stoch_k.iloc[-1] > stoch_d.iloc[-1]) if long_side else bool(stoch_k.iloc[-1] < stoch_d.iloc[-1])
    roc_aligned = bool(roc12.iloc[-1] > 0) if long_side else bool(roc12.iloc[-1] < 0)
    rv = _finite(rel_volume.iloc[-1], float("nan")) if len(rel_volume) else float("nan")
    ar = _finite(atr_ratio.iloc[-1], float("nan"))

    domains = {
        "TREND": trend_aligned and slope_aligned,
        "MOMENTUM": sum([rsi_aligned, macd_aligned, stoch_aligned, roc_aligned]) >= 3,
        "PARTICIPATION": bool(math.isfinite(rv) and rv >= 1.10),
        "VOLATILITY": bool(math.isfinite(ar) and 0.90 <= ar <= 1.80),
    }

    return {
        "ema20": _finite(ema20.iloc[-1], float("nan")),
        "ema50": _finite(ema50.iloc[-1], float("nan")),
        "ema20_slope_3": _finite(ema20.iloc[-1] - ema20.iloc[-4], float("nan")),
        "trend_aligned": trend_aligned,
        "recent_cross_aligned": recent_cross,
        "rsi14": rsi_value,
        "rsi_aligned": rsi_aligned,
        "macd_hist": _finite(macd_hist.iloc[-1], float("nan")),
        "macd_aligned": macd_aligned,
        "stoch_k": _finite(stoch_k.iloc[-1], float("nan")),
        "stoch_d": _finite(stoch_d.iloc[-1], float("nan")),
        "stoch_aligned": stoch_aligned,
        "roc12": _finite(roc12.iloc[-1], float("nan")),
        "roc_aligned": roc_aligned,
        "relative_volume_20": rv,
        "atr14_expansion_ratio": ar,
        "technical_domains": domains,
        "technical_domain_count": sum(bool(v) for v in domains.values()),
    }


def _feature_snapshot(candidate: SwingCandidate, h4: pd.DataFrame) -> Dict[str, Any]:
    setup = _setup_facts(candidate)
    participation = _participation_facts(candidate)
    regime = _regime_facts(candidate)
    technical = _technical_snapshot(h4, candidate.direction)
    categories = list(setup.get("confluence_categories") or [])
    sources = list(setup.get("confluence_sources") or [])
    return {
        "playbook": candidate.playbook,
        "direction": candidate.direction,
        "entry_policy": _entry_policy(candidate),
        "stage": candidate.stage,
        "confluence_score": _finite(setup.get("confluence_score"), float("nan")),
        "confluence_category_count": int(_finite(setup.get("category_count"), 0)),
        "confluence_level_count": int(_finite(setup.get("level_count"), 0)),
        "confluence_categories": categories,
        "confluence_sources": sources,
        "participation_facts": participation,
        "regime_facts": regime,
        **technical,
    }


def _force_readiness_only(candidate: SwingCandidate) -> SwingCandidate:
    reasons = [str(x) for x in (candidate.reason_codes or [])]
    if "SETUP_READY" not in {x.upper() for x in reasons}:
        reasons.append("SETUP_READY")
    return candidate.model_copy(
        update={"stage": "CONFIRMED", "reason_codes": reasons},
        deep=True,
    )


def _complete(result: Mapping[str, Any]) -> bool:
    status = str(result.get("status") or "").upper()
    return status not in {
        "",
        "ORDER_NOT_FILLED",
        "NO_FUTURE_DATA",
        "INVALID_PLAN",
        "INVALID_DATA",
        "DATA_TRUNCATED",
    }


def _evaluate(
    evaluator: SwingTradeEvaluator,
    plan: TradePlan,
    future: pd.DataFrame,
) -> Dict[str, Any]:
    result = evaluator.evaluate(plan, future)
    r = _finite(result.get("r_multiple"), 0.0)
    return {
        **dict(result),
        "completed": _complete(result),
        "profitable": _complete(result) and r > 1e-9,
        "losing": _complete(result) and r < -1e-9,
        "flat": _complete(result) and abs(r) <= 1e-9,
    }


def _pf(records: list[Mapping[str, Any]]) -> float:
    wins = sum(max(_finite(r.get("r_multiple")), 0.0) for r in records)
    losses = -sum(min(_finite(r.get("r_multiple")), 0.0) for r in records)
    if losses <= 1e-12:
        return float("inf") if wins > 0 else 0.0
    return wins / losses


def _summary(records: list[Dict[str, Any]]) -> Dict[str, Any]:
    completed = [r for r in records if bool(r.get("completed"))]
    winners = [r for r in completed if bool(r.get("profitable"))]
    losers = [r for r in completed if bool(r.get("losing"))]
    total_r = sum(_finite(r.get("r_multiple")) for r in completed)
    return {
        "records": len(records),
        "completed": len(completed),
        "winners": len(winners),
        "losers": len(losers),
        "flats": len(completed) - len(winners) - len(losers),
        "win_rate": (len(winners) / len(completed)) if completed else 0.0,
        "profit_factor_r": _pf(completed),
        "total_r": total_r,
        "avg_r": (total_r / len(completed)) if completed else 0.0,
        "median_mfe_r": median([_finite(r.get("mfe_r")) for r in completed]) if completed else None,
        "median_mae_r": median([_finite(r.get("mae_r")) for r in completed]) if completed else None,
    }


def _flag_stats(records: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    flag_funcs = {
        "SR_CATEGORY_GE_3": lambda f: int(f.get("confluence_category_count") or 0) >= 3,
        "SR_LEVEL_GE_3": lambda f: int(f.get("confluence_level_count") or 0) >= 3,
        "TREND_ALIGNED": lambda f: bool(f.get("trend_aligned")),
        "RECENT_CROSS_ALIGNED": lambda f: bool(f.get("recent_cross_aligned")),
        "RSI_ALIGNED": lambda f: bool(f.get("rsi_aligned")),
        "MACD_ALIGNED": lambda f: bool(f.get("macd_aligned")),
        "STOCH_ALIGNED": lambda f: bool(f.get("stoch_aligned")),
        "ROC_ALIGNED": lambda f: bool(f.get("roc_aligned")),
        "REL_VOLUME_GE_1_10": lambda f: _finite(f.get("relative_volume_20"), float("nan")) >= 1.10,
        "TECH_DOMAIN_GE_2": lambda f: int(f.get("technical_domain_count") or 0) >= 2,
        "TECH_DOMAIN_GE_3": lambda f: int(f.get("technical_domain_count") or 0) >= 3,
    }
    completed = [r for r in records if bool(r.get("completed"))]
    baseline_win = (
        sum(bool(r.get("profitable")) for r in completed) / len(completed)
        if completed else 0.0
    )
    rows: list[Dict[str, Any]] = []
    for name, func in flag_funcs.items():
        subset = [r for r in completed if func(dict(r.get("features") or {}))]
        if not subset:
            continue
        summary = _summary(subset)
        rows.append({
            "flag": name,
            **summary,
            "win_rate_lift": summary["win_rate"] - baseline_win,
        })
    rows.sort(key=lambda x: (x["win_rate_lift"], x["total_r"], x["completed"]), reverse=True)
    return rows


def _commonality(records: list[Dict[str, Any]], profitable: bool) -> Dict[str, Any]:
    group = [r for r in records if bool(r.get("completed")) and bool(r.get("profitable")) is profitable]
    if not group:
        return {"count": 0}
    features = [dict(r.get("features") or {}) for r in group]
    def med(key: str) -> Optional[float]:
        values = [_finite(f.get(key), float("nan")) for f in features]
        values = [v for v in values if math.isfinite(v)]
        return median(values) if values else None
    def rate(key: str) -> float:
        return sum(bool(f.get(key)) for f in features) / len(features)
    return {
        "count": len(group),
        "playbook": dict(Counter(str(f.get("playbook")) for f in features)),
        "entry_policy": dict(Counter(str(f.get("entry_policy")) for f in features)),
        "confluence_score_median": med("confluence_score"),
        "confluence_category_count_median": med("confluence_category_count"),
        "confluence_level_count_median": med("confluence_level_count"),
        "technical_domain_count_median": med("technical_domain_count"),
        "trend_aligned_rate": rate("trend_aligned"),
        "recent_cross_aligned_rate": rate("recent_cross_aligned"),
        "rsi_aligned_rate": rate("rsi_aligned"),
        "macd_aligned_rate": rate("macd_aligned"),
        "stoch_aligned_rate": rate("stoch_aligned"),
        "roc_aligned_rate": rate("roc_aligned"),
        "relative_volume_median": med("relative_volume_20"),
        "atr_expansion_ratio_median": med("atr14_expansion_ratio"),
    }


def _print_summary(title: str, rows: list[Dict[str, Any]]) -> None:
    table = Table(title=title)
    table.add_column("Group")
    table.add_column("N", justify="right")
    table.add_column("W/L", justify="right")
    table.add_column("Win%", justify="right")
    table.add_column("PF", justify="right")
    table.add_column("Total R", justify="right")
    table.add_column("Avg R", justify="right")
    for row in rows:
        pf = row["profit_factor_r"]
        table.add_row(
            str(row["group"]),
            str(row["completed"]),
            f"{row['winners']}/{row['losers']}",
            f"{100.0 * row['win_rate']:.1f}",
            "INF" if math.isinf(pf) else f"{pf:.3f}",
            f"{row['total_r']:+.3f}",
            f"{row['avg_r']:+.3f}",
        )
    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit rejected Swing candidates without changing v23 strategy")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--market_type", default="PERPETUAL")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--equity", type=float, default=10000.0)
    parser.add_argument("--snapshot_bars", type=int, default=600)
    parser.add_argument("--step_hours", type=int, default=4)
    parser.add_argument("--max_wait_bars", type=int, default=6)
    parser.add_argument("--max_hold_bars", type=int, default=36)
    parser.add_argument("--tp1_ratio", type=float, default=0.0)
    parser.add_argument("--tp2_ratio", type=float, default=0.35)
    parser.add_argument("--entry_protection_buffer_r", type=float, default=0.10)
    parser.add_argument("--target_trail_buffer_r", type=float, default=0.10)
    args = parser.parse_args()

    start = _time(args.start)
    end = _time(args.end)
    if end <= start:
        parser.error("--end 必须晚于 --start")
    if args.step_hours <= 0 or args.step_hours % 4 != 0:
        parser.error("--step_hours 必须为正数且为4的整数倍")

    market_type = str(args.market_type).upper()
    loader = LocalDataLoader(symbol=args.symbol, market_type=market_type)
    df_4h = _frame(loader.load_timeframe("4h"))
    try:
        df_execution = _frame(loader.load_timeframe("1h"))
        execution_timeframe = "1h"
        bars_per_signal = 4
    except FileNotFoundError:
        df_execution = df_4h.copy()
        execution_timeframe = "4h_fallback"
        bars_per_signal = 1

    decision_series = df_4h.loc[
        (df_4h["close_time"] >= start) & (df_4h["close_time"] <= end),
        "close_time",
    ].reset_index(drop=True)
    decision_times = list(decision_series.iloc[:: max(args.step_hours // 4, 1)])

    engine = RecommendationEngine()

    research_planner = SwingTradePlanner()
    evaluator = SwingTradeEvaluator(
        max_wait_bars=args.max_wait_bars,
        max_hold_bars=args.max_hold_bars,
        tp1_ratio=args.tp1_ratio,
        tp2_ratio=args.tp2_ratio,
        entry_protection_buffer_r=args.entry_protection_buffer_r,
        target_trail_buffer_r=args.target_trail_buffer_r,
    )

    audited_direct: set[str] = set()
    audited_readiness: set[str] = set()
    records: list[Dict[str, Any]] = []
    rejection_counts: Counter[str] = Counter()

    max_execution_bars = (
        (args.max_wait_bars + args.max_hold_bars) * bars_per_signal
        + SwingTradeEvaluator.EXECUTION_BUFFER_BARS
    )

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )

    with progress:
        task = progress.add_task("Rejected-opportunity scan", total=len(decision_times))

        for decision_time_raw in decision_times:
            decision_time = _time(decision_time_raw)
            try:
                snapshots = loader.get_snapshot(
                    decision_time,
                    window_bars=args.snapshot_bars,
                    timeframes=("4h", "1d"),
                )
            except (FileNotFoundError, ValueError):
                progress.advance(task)
                continue

            request = RecommendationRequest(
                symbol=args.symbol,
                strategy_style="SWING",
                market_type=market_type,
                as_of=decision_time.isoformat(),
                account_equity=args.equity,
                refresh_data=False,
            )
            market_snapshot = MarketSnapshot(
                symbol=args.symbol,
                as_of=decision_time.isoformat(),
                data_status="READY",
            )

            # Keep the official v23 strategy path intact, but do not attach the
            # heavy backtest observability wrappers: this research script only
            # needs the RecommendationResult itself.
            recommendation = engine.recommend_from_frames(
                request, snapshots, snapshot=market_snapshot
            )
            candidate = recommendation.candidate
            if not isinstance(candidate, SwingCandidate) or recommendation.state == "ACTIONABLE":
                progress.advance(task)
                continue

            original_reasons = [str(x) for x in (recommendation.reason_codes or [])]
            families = _blocker_families(original_reasons)
            for family in families:
                rejection_counts[family] += 1

            cid = candidate.candidate_id
            direct_plan = recommendation.plan
            need_direct = isinstance(direct_plan, TradePlan) and cid not in audited_direct
            readiness_family = "READINESS" in families or any(
                str(x).upper() in READINESS_REASONS for x in original_reasons
            )
            need_readiness = readiness_family and cid not in audited_readiness

            # Critical optimization: persistent candidates can appear in many
            # consecutive 4H snapshots.  Do not recompute technical indicators,
            # future execution windows or feature bundles once both research lanes
            # for that candidate have already been audited.
            if not need_direct and not need_readiness:
                progress.advance(task)
                continue

            future = _execution_future(
                df_execution,
                decision_time=decision_time,
                max_bars=max_execution_bars,
            )
            if future.empty:
                progress.advance(task)
                continue
            future.attrs["bars_per_signal_bar"] = bars_per_signal
            future.attrs["execution_timeframe"] = execution_timeframe

            h4_snapshot = snapshots.get("4h") if isinstance(snapshots, Mapping) else None
            if not isinstance(h4_snapshot, pd.DataFrame):
                h4_snapshot = pd.DataFrame()
            features = _feature_snapshot(candidate, h4_snapshot)

            # Lane A: evaluate the exact rejected v23 TradePlan once per candidate.
            if need_direct:
                audited_direct.add(cid)
                outcome = _evaluate(evaluator, direct_plan, future)
                plan_families = _blocker_families(original_reasons)
                records.append({
                    "lane": "EXISTING_REJECTED_PLAN",
                    "candidate_id": cid,
                    "decision_time": decision_time.isoformat(),
                    "original_reason_codes": original_reasons,
                    "blocker_families": plan_families,
                    "single_blocker_family": plan_families[0] if len(plan_families) == 1 else None,
                    "counterfactual_remaining_reasons": [],
                    "downstream_clean": len(plan_families) == 1,
                    "features": features,
                    "plan": {
                        "entry_target": direct_plan.plan.entry_target,
                        "entry_zone": list(direct_plan.plan.entry_zone),
                        "stop_loss": direct_plan.plan.stop_loss,
                        "targets": list(direct_plan.plan.take_profit_targets),
                        "net_rr": direct_plan.metrics.net_rr,
                    },
                    **outcome,
                })

            # Lane B: remove ONLY lifecycle readiness, once per candidate.
            if need_readiness:
                audited_readiness.add(cid)
                forced = _force_readiness_only(candidate)
                h4 = snapshots.get("4h")
                daily = snapshots.get("1d")
                if isinstance(h4, pd.DataFrame) and isinstance(daily, pd.DataFrame):
                    feature_bundle = build_swing_features(
                        daily_df=daily,
                        h4_df=h4,
                        config=getattr(engine.swing_screener, "feature_config", None),
                    )
                    build = research_planner.build(
                        forced,
                        feature_bundle=feature_bundle,
                        timestamp_str=decision_time.isoformat(),
                        account_equity=args.equity,
                    )
                    remaining_reasons = [str(x) for x in (build.reason_codes or [])]
                    remaining_families = _blocker_families(remaining_reasons)
                    if isinstance(build.plan, TradePlan):
                        outcome = _evaluate(evaluator, build.plan, future)
                        records.append({
                            "lane": "READINESS_ONLY_OVERRIDE",
                            "candidate_id": cid,
                            "decision_time": decision_time.isoformat(),
                            "original_reason_codes": original_reasons,
                            "blocker_families": ["READINESS"],
                            "single_blocker_family": "READINESS",
                            "counterfactual_remaining_reasons": remaining_reasons,
                            "counterfactual_remaining_families": remaining_families,
                            "downstream_clean": not remaining_families,
                            "features": features,
                            "plan": {
                                "entry_target": build.plan.plan.entry_target,
                                "entry_zone": list(build.plan.plan.entry_zone),
                                "stop_loss": build.plan.plan.stop_loss,
                                "targets": list(build.plan.plan.take_profit_targets),
                                "net_rr": build.plan.metrics.net_rr,
                            },
                            **outcome,
                        })

            progress.update(
                task,
                description=(
                    f"Rejected-opportunity scan | direct={len(audited_direct)} "
                    f"readiness={len(audited_readiness)} records={len(records)}"
                ),
            )
            progress.advance(task)

    # Analysis: all auditable rejected trades, plus clean one-gate subsets.
    by_lane_rows = []
    for lane in sorted({str(r.get("lane")) for r in records}):
        summary = _summary([r for r in records if r.get("lane") == lane])
        by_lane_rows.append({"group": lane, **summary})
    _print_summary("Rejected Opportunity Counterfactual Audit", by_lane_rows)

    single_gate_rows = []
    clean_records = [r for r in records if bool(r.get("downstream_clean"))]
    for family in sorted({str(r.get("single_blocker_family")) for r in clean_records if r.get("single_blocker_family")}):
        summary = _summary([r for r in clean_records if r.get("single_blocker_family") == family])
        single_gate_rows.append({"group": family, **summary})
    if single_gate_rows:
        _print_summary("Single-Blocker Marginal Trade-off", single_gate_rows)

    flag_rows = _flag_stats(clean_records)
    if flag_rows:
        table = Table(title="Missed Winner Feature Lift (clean single-blocker subset)")
        table.add_column("Feature")
        table.add_column("N", justify="right")
        table.add_column("Win%", justify="right")
        table.add_column("Lift", justify="right")
        table.add_column("PF", justify="right")
        table.add_column("Total R", justify="right")
        for row in flag_rows[:15]:
            pf = row["profit_factor_r"]
            table.add_row(
                row["flag"], str(row["completed"]), f"{100*row['win_rate']:.1f}",
                f"{100*row['win_rate_lift']:+.1f}pp",
                "INF" if math.isinf(pf) else f"{pf:.3f}", f"{row['total_r']:+.3f}",
            )
        console.print(table)

    report = {
        "version": "swing-rejected-opportunity-audit-v23.3-blocker-fix",
        "strategy_baseline": "v23-first-touch-entry-zone",
        "strategy_modified": False,
        "symbol": args.symbol,
        "market_type": market_type,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "execution_timeframe": execution_timeframe,
        "rejection_family_snapshot_counts": dict(rejection_counts),
        "summary_by_lane": {row["group"]: {k: v for k, v in row.items() if k != "group"} for row in by_lane_rows},
        "single_blocker_tradeoff": {row["group"]: {k: v for k, v in row.items() if k != "group"} for row in single_gate_rows},
        "missed_winner_commonality": _commonality(clean_records, True),
        "rejected_loser_commonality": _commonality(clean_records, False),
        "feature_lift": flag_rows,
        "records": records,
        "methodology": {
            "existing_rejected_plan": "Evaluate the exact non-actionable TradePlan returned by the official v23 path.",
            "readiness_only_override": "Clone candidate and remove only lifecycle readiness; all entry-policy confirmation, regime, MSS, target, RR and risk checks remain active.",
            "single_blocker_analysis": "Only candidates with one blocker family and no downstream blocker after the one-gate readiness override are used for marginal rule trade-off claims.",
            "no_future_features": True,
            "portfolio_lock_ignored": True,
            "note": "This is opportunity-quality research, not an official portfolio backtest. Counterfactual trades are evaluated independently. v23.2.1 deduplicates persistent candidates before expensive research-only feature/evaluation work and adds scan progress; official v23 strategy semantics are unchanged.",
        },
    }
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    console.print(f"[green]Audit report written:[/green] {REPORT_FILE}")


if __name__ == "__main__":
    main()
