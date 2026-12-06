import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent.schemas import TradePlan
from cryptokolagent.market_data.local_loader import LocalDataLoader
from engine.evaluators.intraday import TradeEvaluator


console = Console()
CACHE_FILE = ROOT_DIR / "cache" / "llm_backtest_plans.json"
REPORT_FILE = ROOT_DIR / "cache" / "trade_diagnosis_report.json"

MAX_WAIT_BARS = 12
MAX_HOLD_BARS = 36
TP1_RATIO = 0.35
TP2_RATIO = 0.35
BAR_MINUTES = 15
STOP_COOLDOWN_HOURS = 4
FUTURE_WINDOW_BARS = 120


def load_plan_cache() -> Dict[str, Any]:
    if not CACHE_FILE.exists():
        return {}
    try:
        payload = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _normalize_timestamp(value: Any) -> Optional[pd.Timestamp]:
    """将所有时间统一为 UTC-naive，避免时区混用破坏时序锁比较。"""
    try:
        timestamp = pd.to_datetime(value, errors="coerce", utc=True)
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(timestamp):
        return None
    return pd.Timestamp(timestamp).tz_convert(None)


def _normalize_market_data(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    required = {"datetime", "high", "low", "close"}
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None
    if required.difference(df.columns):
        return None

    normalized = df.copy()
    normalized["datetime"] = pd.to_datetime(
        normalized["datetime"], errors="coerce", utc=True
    ).dt.tz_convert(None)
    for column in ("high", "low", "close"):
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")

    normalized = normalized.dropna(
        subset=["datetime", "high", "low", "close"]
    )
    if normalized.empty:
        return None
    normalized = normalized.sort_values("datetime").reset_index(drop=True)
    return normalized


def _sorted_plan_items(
    plans_cache: Dict[str, Any],
    style: str,
) -> List[Tuple[pd.Timestamp, str, Dict[str, Any]]]:
    suffix = f"_{style.upper()}"
    items: List[Tuple[pd.Timestamp, str, Dict[str, Any]]] = []
    for key, plan_data in plans_cache.items():
        if not isinstance(key, str) or not key.endswith(suffix):
            continue
        if not isinstance(plan_data, dict):
            continue
        timestamp = _normalize_timestamp(plan_data.get("timestamp"))
        if timestamp is None:
            continue
        items.append((timestamp, key, plan_data))
    items.sort(key=lambda item: item[0])
    return items


def _directional_excursions(
    active_bars: pd.DataFrame,
    action: str,
    entry_price: float,
    initial_risk_distance: float,
) -> Tuple[float, float]:
    """计算真实持仓存活区间内的 MFE/MAE，返回未取整的 R。"""
    if active_bars.empty or initial_risk_distance <= 0:
        return 0.0, 0.0

    if action == "LONG":
        favorable_points = float(active_bars["high"].max()) - entry_price
        adverse_points = entry_price - float(active_bars["low"].min())
    else:
        favorable_points = entry_price - float(active_bars["low"].min())
        adverse_points = float(active_bars["high"].max()) - entry_price

    mfe_r = max(0.0, favorable_points / initial_risk_distance)
    mae_r = max(0.0, adverse_points / initial_risk_distance)
    return mfe_r, mae_r


def diagnose_all_trades() -> None:
    parser = argparse.ArgumentParser(
        description="KOL Agent 物理因果严谨对齐诊断引擎"
    )
    parser.add_argument(
        "--style",
        type=str,
        choices=["intraday", "swing", "spot"],
        default="intraday",
    )
    args = parser.parse_args()

    plans_cache = load_plan_cache()
    if not plans_cache:
        console.print(
            "[bold red]❌ 未在 cache/llm_backtest_plans.json 找到缓存计划。[/bold red]"
        )
        return

    loader = LocalDataLoader()
    df_15m = _normalize_market_data(loader.load_timeframe("15m"))
    if df_15m is None:
        console.print("[bold red]❌ 15m 历史数据为空或字段无效。[/bold red]")
        return

    # 与 backtest_scanner.py 完全一致，禁止诊断器私自使用另一套撮合参数。
    evaluator = TradeEvaluator(
        max_wait_bars=MAX_WAIT_BARS,
        max_hold_bars=MAX_HOLD_BARS,
        tp1_ratio=TP1_RATIO,
        tp2_ratio=TP2_RATIO,
    )

    sorted_items = _sorted_plan_items(plans_cache, args.style)
    console.print(
        f"[bold cyan]🔍 载入 {len(sorted_items)} 条 {args.style} 历史决策，"
        "启动严密数学因果诊断...[/bold cyan]\n"
    )

    stop_out_records: List[Dict[str, Any]] = []
    unfilled_records: List[Dict[str, Any]] = []
    win_records: List[Dict[str, Any]] = []

    trade_lock_until = pd.Timestamp("1900-01-01")
    locked_skips = 0
    invalid_records = 0

    for ts_dt, _, plan_data in sorted_items:
        # 与回测器一致的独占锁：挂单存续、持仓期间和止损冷却期均不并发开仓。
        if ts_dt < trade_lock_until:
            locked_skips += 1
            continue

        plan_section = plan_data.get("plan")
        if not isinstance(plan_section, dict):
            invalid_records += 1
            continue

        action = str(plan_section.get("action", "WAIT")).upper()
        if action == "WAIT":
            continue
        if action not in {"LONG", "SHORT"}:
            invalid_records += 1
            continue

        future_bars = (
            # 与 backtest_scanner.py 完全一致：datetime == ts_dt 是信号后
            # 第一根可交易 Bar，必须纳入 12 Bar 挂单窗口。
            df_15m.loc[df_15m["datetime"] >= ts_dt]
            .head(FUTURE_WINDOW_BARS)
            .copy()
            .reset_index(drop=True)
        )
        if future_bars.empty:
            continue

        try:
            plan_obj = TradePlan(**plan_data)
            eval_result = evaluator.evaluate(plan_obj, future_bars)
        except Exception as exc:
            invalid_records += 1
            console.print(
                f"[dim red]跳过无法验真的计划 {ts_dt}: {type(exc).__name__}[/dim red]"
            )
            continue

        if not isinstance(eval_result, dict):
            invalid_records += 1
            continue
        status = str(eval_result.get("status", ""))

        entry_zone = plan_section.get("entry_zone")
        try:
            if not isinstance(entry_zone, (list, tuple)) or len(entry_zone) < 2:
                raise ValueError("missing entry zone")
            entry_price = float(entry_zone[1] if action == "LONG" else entry_zone[0])
            stop_price = float(plan_section.get("stop_loss"))
        except (TypeError, ValueError, IndexError):
            invalid_records += 1
            continue

        initial_risk_distance = abs(entry_price - stop_price)
        if not all(
            math.isfinite(value)
            for value in (entry_price, stop_price, initial_risk_distance)
        ) or initial_risk_distance <= 0:
            invalid_records += 1
            continue

        if status == "EXPIRED_UNFILLED":
            # 12 根 15m Bar 的挂单时效内，账户同样被该订单独占。
            trade_lock_until = ts_dt + pd.Timedelta(
                minutes=MAX_WAIT_BARS * BAR_MINUTES
            )
            wait_bars = future_bars.head(MAX_WAIT_BARS)
            if wait_bars.empty:
                continue

            if action == "LONG":
                missed_points = float(wait_bars["low"].min()) - entry_price
                rallied = (
                    float(future_bars.head(24)["high"].max()) - entry_price
                    > initial_risk_distance * 1.5
                )
            else:
                missed_points = entry_price - float(wait_bars["high"].max())
                rallied = (
                    entry_price - float(future_bars.head(24)["low"].min())
                    > initial_risk_distance * 1.5
                )

            unfilled_records.append(
                {
                    "time": str(plan_data.get("timestamp", ts_dt)),
                    "action": action,
                    "entry_price": entry_price,
                    "missed_by_points": round(max(0.0, missed_points), 2),
                    "rallied_to_tp_anyway": bool(rallied),
                }
            )
            continue

        fill_dt = _normalize_timestamp(eval_result.get("fill_time"))
        exit_dt = _normalize_timestamp(eval_result.get("exit_time"))
        if fill_dt is None or exit_dt is None or exit_dt < fill_dt:
            # 未成交或无完整生命周期的结果不能参与持仓期诊断。
            if status not in {"SKIPPED_WAIT", "INVALID_PLAN", "NO_DATA"}:
                invalid_records += 1
            continue

        # 成交后独占至离场；纯止损从真实 exit_time 起额外冷却 4 小时。
        if status == "STOPPED_OUT":
            trade_lock_until = exit_dt + pd.Timedelta(hours=STOP_COOLDOWN_HOURS)
        else:
            trade_lock_until = exit_dt

        # 核心口径：绝不读取 exit_time 之后的任何 K 线。
        active_bars = future_bars.loc[
            (future_bars["datetime"] >= fill_dt)
            & (future_bars["datetime"] <= exit_dt)
        ]
        raw_mfe_r, raw_mae_r = _directional_excursions(
            active_bars,
            action,
            entry_price,
            initial_risk_distance,
        )

        realized_value = eval_result.get("r_multiple", 0.0)
        try:
            realized_r = float(realized_value)
        except (TypeError, ValueError, OverflowError):
            invalid_records += 1
            continue
        if not math.isfinite(realized_r):
            invalid_records += 1
            continue

        realized_r = round(realized_r, 2)
        mfe_r = round(raw_mfe_r, 2)
        mae_r = round(raw_mae_r, 2)

        # 报表层的不变量保护：分批止盈的 realized R 不得高于报告 MFE。
        mfe_r = max(mfe_r, realized_r)
        assert mfe_r + 1e-12 >= realized_r, (
            "诊断口径错误：realized_r 不得高于 mfe_r"
        )

        record_time = str(plan_data.get("timestamp", ts_dt))
        if status == "STOPPED_OUT":
            if mfe_r >= 1.0:
                death_cause = "PROFIT_MELTDOWN (浮盈超1R回吐打损)"
            elif mae_r >= 1.0 and mfe_r < 0.25:
                death_cause = "INSTANT_CLIFF (入场毫无反弹直接崩盘)"
            else:
                death_cause = "CHOPPY_SHAKE (多空磨损扫损)"

            stop_out_records.append(
                {
                    "time": record_time,
                    "action": action,
                    "entry": entry_price,
                    "sl": stop_price,
                    "sl_distance": round(initial_risk_distance, 1),
                    "fill_time": str(fill_dt),
                    "exit_time": str(exit_dt),
                    "mfe_r": mfe_r,
                    "mae_r": mae_r,
                    "realized_r": realized_r,
                    "death_cause": death_cause,
                }
            )
        else:
            win_records.append(
                {
                    "time": record_time,
                    "action": action,
                    "status": status,
                    "fill_time": str(fill_dt),
                    "exit_time": str(exit_dt),
                    "r_multiple": realized_r,
                    "mfe_r": mfe_r,
                    "mae_r": mae_r,
                }
            )

    console.print(
        Panel(
            "[bold green]🩺 严密数学对齐·KOL Agent 样本深度诊断报告[/bold green]",
            border_style="green",
        )
    )

    cause_table = Table(
        title="💀 止损单真实死因分类 (已消除时序与口径污染)",
        show_header=True,
    )
    cause_table.add_column("死因分类", style="bold red")
    cause_table.add_column("笔数", style="white")
    cause_table.add_column("占比", style="bold yellow")

    total_stops = len(stop_out_records)
    cause_counts: Dict[str, int] = {}
    for record in stop_out_records:
        cause = record["death_cause"]
        cause_counts[cause] = cause_counts.get(cause, 0) + 1

    for cause, count in sorted(cause_counts.items()):
        cause_table.add_row(
            cause,
            str(count),
            f"{count / max(1, total_stops) * 100:.1f}%",
        )
    console.print(cause_table)
    console.print()

    detail_table = Table(title="📋 真实止损单持仓期明细", show_header=True)
    detail_table.add_column("开单时刻", style="cyan")
    detail_table.add_column("指令", style="white")
    detail_table.add_column("入场 / 止损 (距离)", style="white")
    detail_table.add_column("持仓期最高浮盈 (MFE)", style="green")
    detail_table.add_column("死因归类", style="bold red")

    for record in stop_out_records:
        detail_table.add_row(
            record["time"],
            record["action"],
            f"{record['entry']} / {record['sl']} (${record['sl_distance']})",
            f"+{record['mfe_r']:.2f}R",
            record["death_cause"],
        )
    console.print(detail_table)
    console.print()

    unfilled_table = Table(title="⏳ 真实撤单失效与踏空分析", show_header=True)
    unfilled_table.add_column("撤单总数", style="white")
    unfilled_table.add_column("差额 < $150 的单子", style="bold yellow")
    unfilled_table.add_column("行情直奔目标位踏空单", style="bold red")

    missed_wins = [
        record for record in unfilled_records if record["rallied_to_tp_anyway"]
    ]
    close_misses = [
        record
        for record in unfilled_records
        if record["missed_by_points"] <= 150.0
    ]
    unfilled_count = len(unfilled_records)
    unfilled_table.add_row(
        str(unfilled_count),
        f"{len(close_misses)} 笔 ({len(close_misses) / max(1, unfilled_count) * 100:.1f}%)",
        f"{len(missed_wins)} 笔 ({len(missed_wins) / max(1, unfilled_count) * 100:.1f}%)",
    )
    console.print(unfilled_table)

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    diagnostic_data = {
        "configuration": {
            "max_wait_bars": MAX_WAIT_BARS,
            "max_hold_bars": MAX_HOLD_BARS,
            "tp1_ratio": TP1_RATIO,
            "tp2_ratio": TP2_RATIO,
            "stop_cooldown_hours_after_exit": STOP_COOLDOWN_HOURS,
        },
        "measurement": {
            "locked_records_skipped": locked_skips,
            "invalid_records_skipped": invalid_records,
            "mfe_window": "fill_time_to_exit_time_inclusive",
        },
        "stop_out_records": stop_out_records,
        "unfilled_records": unfilled_records,
        "win_records": win_records,
    }
    REPORT_FILE.write_text(
        json.dumps(diagnostic_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    console.print(
        f"\n[bold green]💾 严格因果对齐诊断报告已落盘: {REPORT_FILE}[/bold green]"
    )
    console.print(
        f"[dim]独占锁跳过 {locked_skips} 条；无效记录跳过 {invalid_records} 条。[/dim]"
    )


if __name__ == "__main__":
    diagnose_all_trades()
