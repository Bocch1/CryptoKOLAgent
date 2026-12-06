"""Bounded, read-only replay facts for a tool-using analysis agent."""
from __future__ import annotations

import json
from hashlib import sha256
from typing import Any


def build_replay_evidence(job_id: str, report: dict) -> dict:
    # Bind facts to the complete stored result, including the execution ledger.
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if report["schema"] == "cka.research.replay.v1":
        facts: dict[str, Any] = {
            "market-data": report["data"],
            "full-window": report["metrics"],
        }
        if report.get("account_model") == "SPOT_ACCUMULATION":
            facts["valuation-window"] = {"from": report["trade_from"], "through": report["through"]}
            facts["account-model"] = report["account_model"]
        else:
            facts["cost-scenario"] = report["costs"]
            facts["later-entry-cohort"] = {
                "from": report["split_at"],
                **report["holdout_entry_cohort"],
            }
        if "dataset" in report:
            facts["dataset-kind"] = report["dataset"]
        if "diagnostics" in report:
            facts["execution-diagnostics"] = report["diagnostics"]
        if "sentiment_data" in report:
            facts["sentiment-source"] = report["sentiment_data"]
        if "setup_attribution" in report:
            facts["setup-outcomes"] = report["setup_attribution"]
    else:
        frozen = report["report"]
        keys = (
            "version", "data_end", "completed_count", "win_count", "win_rate",
            "completed_total_net_r", "max_hourly_mark_drawdown_pct", "open_positions",
        )
        facts = {"frozen-summary": {key: frozen[key] for key in keys}, "frozen-configuration": frozen["config"]}
    if "market_type" in report:
        facts["execution-market"] = {
            "instrument": report["instrument"], "market_type": report["market_type"],
            "execution_timeframe": report["execution_timeframe"],
        }
    return {
        "schema": "cka.research.evidence.v1",
        "job_id": job_id,
        "report_sha256": sha256(payload).hexdigest(),
        "strategy_id": report["strategy_id"],
        "strategy_version": report["strategy_version"],
        "modeling_status": report["status"],
        "facts": [{"id": fact_id, "value": value} for fact_id, value in facts.items()],
    }
