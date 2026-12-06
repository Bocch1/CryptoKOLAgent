import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import json
from typing import Any, Dict, List

import pandas as pd
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from agent.brain import KOLBrain
from agent.schemas import TradePlan
from cryptokolagent.market_data.local_loader import LocalDataLoader
from engine.evaluators.intraday import TradeEvaluator
from engine.screener import SetupScreener


console = Console()
CACHE_FILE = ROOT_DIR / "cache" / "llm_intraday_backtest_plans.json"
REPORT_FILE = ROOT_DIR / "cache" / "intraday_backtest_report.json"
CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)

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


def save_plan_cache(cache: Dict[str, Any]) -> None:
    CACHE_FILE.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_backtest() -> None:
    parser = argparse.ArgumentParser(
        description="KOL Agent 高性能逐 Bar 锁回测系统"
    )
    parser.add_argument(
        "--style",
        type=str,
        choices=["intraday", "swing", "spot"],
        default="intraday",
    )
    parser.add_argument("--start", type=str, default="2024-01-01 00:00:00")
    parser.add_argument("--end", type=str, default="2024-05-15 00:00:00")
    parser.add_argument("--step_mins", type=int, default=15)
    parser.add_argument("--equity", type=float, default=10000.0)
    args = parser.parse_args()

    console.print(
        f"[bold magenta]🚀 启动全闭环回测引擎 | 步进: {args.step_mins}m | "
        f"范围: {args.start} -> {args.end}[/bold magenta]"
    )

    loader = LocalDataLoader()
    df_15m = loader.load_timeframe("15m").copy()
    if df_15m.empty or "datetime" not in df_15m.columns:
        console.print("[bold red]15m 历史数据为空或缺少 datetime 字段。[/bold red]")
        return
    df_15m["datetime"] = pd.to_datetime(df_15m["datetime"], errors="coerce")
    df_15m = (
        df_15m.dropna(subset=["datetime"])
        .sort_values("datetime")
        .reset_index(drop=True)
    )

    start_dt = pd.to_datetime(args.start)
    end_dt = pd.to_datetime(args.end)
    if pd.isna(start_dt) or pd.isna(end_dt) or start_dt > end_dt:
        console.print("[bold red]回测起止时间无效。[/bold red]")
        return

    time_mask = (df_15m["datetime"] >= start_dt) & (
        df_15m["datetime"] <= end_dt
    )
    target_series = df_15m.loc[time_mask, "datetime"].reset_index(drop=True)

    step_bars = max(1, args.step_mins // BAR_MINUTES)
    timestamps = target_series.iloc[::step_bars].tolist()

    screener = SetupScreener()
    # 与 diagnose_trades.py 使用完全相同的撮合器参数。
    evaluator = TradeEvaluator(
        max_wait_bars=MAX_WAIT_BARS,
        max_hold_bars=MAX_HOLD_BARS,
        tp1_ratio=TP1_RATIO,
        tp2_ratio=TP2_RATIO,
    )
    brain = KOLBrain(account_equity=args.equity)
    plan_cache = load_plan_cache()

    trade_records: List[Dict[str, Any]] = []
    total_scanned = 0
    total_triggered = 0
    locked_skips = 0
    cache_dirty_count = 0

    trade_lock_until = pd.Timestamp("1900-01-01")

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                "[cyan]全时序推进与逐 Bar 验真...", total=len(timestamps)
            )

            for ts in timestamps:
                total_scanned += 1
                ts_dt = pd.to_datetime(ts)
                ts_str = str(ts)
                cache_key = f"{ts_str}_{args.style.upper()}"

                # 挂单、持仓及止损后冷却期间，账户均为独占状态。
                if ts_dt < trade_lock_until:
                    locked_skips += 1
                    progress.advance(task)
                    continue

                try:
                    snapshots = loader.get_snapshot(ts_dt)
                except Exception:
                    progress.advance(task)
                    continue

                context = screener.screen(snapshots, style=args.style)
                if not context:
                    progress.advance(task)
                    continue

                total_triggered += 1

                if cache_key in plan_cache:
                    try:
                        plan = TradePlan(**plan_cache[cache_key])
                    except Exception:
                        progress.advance(task)
                        continue
                else:
                    try:
                        plan = brain.formulate_plan(
                            symbol="BTC/USDT",
                            timestamp_str=ts_str,
                            market_context=context,
                        )
                        plan_cache[cache_key] = plan.model_dump()
                        cache_dirty_count += 1
                        if cache_dirty_count >= 20:
                            save_plan_cache(plan_cache)
                            cache_dirty_count = 0
                    except Exception as exc:
                        console.print(
                            f"[red]⚠️时刻 {ts_str} 推演异常: {exc}[/red]"
                        )
                        progress.advance(task)
                        continue

                if str(plan.plan.action).upper() == "WAIT":
                    progress.advance(task)
                    continue

                future_df = (
                    # ts_dt 是新一根 15m K 线的开盘时刻；snapshot 只包含
                    # close_time <= ts_dt 的已收盘 K 线，因此 datetime == ts_dt
                    # 正是第一根可交易 Bar，不能用 > 人为跳过 15 分钟。
                    df_15m.loc[df_15m["datetime"] >= ts_dt]
                    .head(FUTURE_WINDOW_BARS)
                    .copy()
                    .reset_index(drop=True)
                )
                if future_df.empty:
                    progress.advance(task)
                    continue

                result = evaluator.evaluate(plan, future_df)
                status = str(result.get("status", ""))

                if status not in {"SKIPPED_WAIT", "INVALID_PLAN"}:
                    trade_records.append(
                        {
                            "time": ts_str,
                            "action": str(plan.plan.action),
                            "triggers": ",".join(
                                context.get("triggers_detected", [])[:2]
                            ),
                            "status": status,
                            "r_multiple": result.get("r_multiple", 0.0),
                            "pnl_usd": result.get("pnl_usd", 0.0),
                            "fill_price": result.get("fill_price", 0.0),
                            "exit_price": result.get("exit_price", 0.0),
                            "fill_time": result.get("fill_time"),
                            "exit_time": result.get("exit_time"),
                        }
                    )

                    if status == "EXPIRED_UNFILLED":
                        # 与 max_wait_bars=12 严格一致：挂单占用 3 小时。
                        trade_lock_until = ts_dt + pd.Timedelta(
                            minutes=MAX_WAIT_BARS * BAR_MINUTES
                        )
                    elif result.get("exit_time"):
                        exit_dt = pd.to_datetime(
                            result["exit_time"], errors="coerce"
                        )
                        if not pd.isna(exit_dt):
                            if status == "STOPPED_OUT":
                                # 冷却从真实止损离场时刻开始，而不是从信号时刻开始。
                                trade_lock_until = exit_dt + pd.Timedelta(
                                    hours=STOP_COOLDOWN_HOURS
                                )
                                screener.mark_failed_trade(
                                    entry_price=result.get("fill_price", 0.0),
                                    sl_price=result.get("exit_price", 0.0),
                                    current_time=exit_dt,
                                )
                            else:
                                trade_lock_until = exit_dt

                progress.advance(task)

    finally:
        if cache_dirty_count > 0:
            save_plan_cache(plan_cache)

    # 汇总统计仅包含实际成交并结束的交易。
    filled_trades = [
        trade
        for trade in trade_records
        if trade["status"]
        not in {"EXPIRED_UNFILLED", "SKIPPED_WAIT", "NO_DATA"}
    ]
    wins = [trade for trade in filled_trades if trade["r_multiple"] > 0]
    losses = [trade for trade in filled_trades if trade["r_multiple"] < 0]
    breakevens = [
        trade for trade in filled_trades if trade["r_multiple"] == 0
    ]

    win_rate = (
        len(wins) / len(filled_trades) * 100 if filled_trades else 0.0
    )
    total_r = sum(trade["r_multiple"] for trade in filled_trades)
    total_pnl = sum(trade["pnl_usd"] for trade in filled_trades)

    gross_profit = sum(trade["pnl_usd"] for trade in wins)
    gross_loss = abs(sum(trade["pnl_usd"] for trade in losses))
    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else (99.9 if gross_profit > 0 else 0.0)
    )

    log_table = Table(
        title="📋 独占持仓锁执行跟踪 (最近 12 笔明细)", show_header=True
    )
    log_table.add_column("时刻", style="cyan")
    log_table.add_column("指令", style="white")
    log_table.add_column("触发特征", style="dim")
    log_table.add_column("最终状态", style="yellow")
    log_table.add_column("入场 / 离场", style="white")
    log_table.add_column("R 乘数", style="bold")
    log_table.add_column("盈亏 (USD)", style="bold")

    for trade in filled_trades[-12:]:
        r_color = (
            "green"
            if trade["r_multiple"] > 0
            else ("red" if trade["r_multiple"] < 0 else "yellow")
        )
        log_table.add_row(
            trade["time"],
            trade["action"],
            trade["triggers"],
            trade["status"],
            f"{trade['fill_price']} -> {trade['exit_price']}",
            f"[{r_color}]{trade['r_multiple']:+.2f}R[/]",
            f"[{r_color}]${trade['pnl_usd']:+,.2f}[/]",
        )

    console.print()
    console.print(log_table)

    summary_table = Table(
        title="🏆 KOL Agent 策略回测绩效看板 (无死锁闭环版)",
        show_header=True,
        header_style="bold green",
    )
    summary_table.add_column("核心指标", style="bold cyan")
    summary_table.add_column("统计数值", style="bold white")

    summary_table.add_row("扫描历史切片数 (15m Bars)", str(total_scanned))
    summary_table.add_row("持仓与止损冷却期跳过数", f"{locked_skips} Bars")
    summary_table.add_row(
        "SMC 初筛放行次数",
        f"{total_triggered} ({total_triggered / max(1, total_scanned) * 100:.2f}%)",
    )
    summary_table.add_row(
        "实际成交笔数",
        f"{len(filled_trades)} (撤单失效: {len(trade_records) - len(filled_trades)})",
    )
    summary_table.add_row(
        "盈利 / 亏损 / 保本笔数",
        f"[green]{len(wins)} 胜[/] / [red]{len(losses)} 负[/] / "
        f"[yellow]{len(breakevens)} 平[/]",
    )
    rate_color = "green" if win_rate >= 45 else "yellow"
    summary_table.add_row(
        "真实胜率 (Win Rate)",
        f"[bold {rate_color}]{win_rate:.1f}%[/]",
    )
    summary_table.add_row("盈亏比因子 (Profit Factor)", f"{profit_factor:.2f}")
    total_r_color = "green" if total_r > 0 else "red"
    total_pnl_color = "green" if total_pnl > 0 else "red"
    summary_table.add_row(
        "累计 R 乘数收益", f"[{total_r_color}]{total_r:+.2f} R[/]"
    )
    summary_table.add_row(
        "净收益金额 (USD)",
        f"[{total_pnl_color}]${total_pnl:+,.2f}[/]",
    )
    summary_table.add_row(
        "期末估算本金",
        f"${args.equity + total_pnl:,.2f} "
        f"({total_pnl / args.equity * 100:+.2f}%)",
    )
    console.print(summary_table)

    # 与 Swing 回测统一：同时落盘完整参数、汇总指标和逐笔记录。
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(
        json.dumps(
            {
                "parameters": {
                    "style": args.style,
                    "start": str(start_dt),
                    "end": str(end_dt),
                    "step_mins": args.step_mins,
                    "max_wait_bars": MAX_WAIT_BARS,
                    "max_hold_bars": MAX_HOLD_BARS,
                    "tp1_ratio": TP1_RATIO,
                    "tp2_ratio": TP2_RATIO,
                    "stop_cooldown_hours": STOP_COOLDOWN_HOURS,
                },
                "summary": {
                    "total_scanned": total_scanned,
                    "total_triggered": total_triggered,
                    "locked_skips": locked_skips,
                    "records": len(trade_records),
                    "filled_trades": len(filled_trades),
                    "wins": len(wins),
                    "losses": len(losses),
                    "breakevens": len(breakevens),
                    "win_rate": round(win_rate, 4),
                    "profit_factor": round(profit_factor, 4),
                    "total_r": round(total_r, 6),
                    "total_pnl": round(total_pnl, 2),
                },
                "records": trade_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    console.print(
        f"\n[bold green]💾 Intraday 回测报告已保存: {REPORT_FILE}[/bold green]"
    )


if __name__ == "__main__":
    run_backtest()
