"""Verify a running research API, replay worker and stored evidence over loopback."""
from __future__ import annotations

import argparse
import json
import re
import time
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from uuid import uuid4


REPLAYS = "/api/v1/research/replays"


def request(port: int, path: str, *, body: dict | None = None, key: str | None = None) -> tuple[int, dict]:
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            headers = {"Content-Type": "application/json"}
            if key is not None:
                headers["Idempotency-Key"] = key
            conn.request("POST", path, json.dumps(body), headers)
        response = conn.getresponse()
        payload = json.loads(response.read())
        if not isinstance(payload, dict):
            raise ValueError(f"Unexpected JSON response from {path}")
        return response.status, payload
    finally:
        conn.close()


def wait_for(port: int, path: str, deadline: float, *, replay: bool = False) -> dict:
    last = "no response"
    while time.monotonic() < deadline:
        try:
            status, payload = request(port, path)
        except (OSError, HTTPException) as exc:
            last = type(exc).__name__
        else:
            last = f"HTTP {status}"
            if status == 200:
                if not replay or payload.get("status") == "succeeded":
                    return payload
                if payload.get("status") not in {"queued", "running"}:
                    raise ValueError(f"Replay stopped with {payload.get('error') or payload.get('status')}")
                last = str(payload["status"])
            elif status != 503:
                raise ValueError(f"{path} returned {last}")
        time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting for {path} ({last})")


def verify(port: int, timeout: float, strategy: str, job_id: str | None, expected_hash: str | None,
           *, scenario: str = "base") -> dict:
    deadline = time.monotonic() + timeout
    wait_for(port, "/health", deadline)
    submit = job_id is None
    if submit:
        ready = wait_for(port, "/api/v1/research/ready", deadline)
        if ready.get("worker_online") is not True:
            raise ValueError("API did not report a ready worker")
        key = uuid4().hex
        body = {"strategy": strategy, "scenario": scenario}
        status, submitted = request(port, REPLAYS, body=body, key=key)
        job_id = submitted.get("id")
        if status != 202 or not isinstance(job_id, str) or not re.fullmatch(r"[a-f0-9]{32}", job_id):
            raise ValueError(f"Replay submission failed with HTTP {status}")
        status, repeated = request(port, REPLAYS, body=body, key=key)
        if status != 202 or repeated.get("id") != job_id:
            raise ValueError("An idempotent replay submission returned a different job")

    path = f"{REPLAYS}/{job_id}"
    finished = wait_for(port, path, deadline, replay=True)
    if submit and (finished.get("strategy"), finished.get("scenario")) != (strategy, scenario):
        raise ValueError("Completed replay does not match the requested strategy and scenario")
    report = finished.get("result")
    if not isinstance(report, dict):
        raise ValueError("Completed replay has no report")
    encoded = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    digest = sha256(encoded).hexdigest()
    status, evidence = request(port, f"{path}/evidence")
    if (status != 200 or evidence.get("job_id") != job_id or evidence.get("report_sha256") != digest
            or evidence.get("strategy_id") != finished.get("strategy") or not evidence.get("facts")):
        raise ValueError("Replay evidence does not match the stored report")
    if expected_hash is not None and digest != expected_hash:
        raise ValueError("The report digest changed after restart")
    return {"status": "PASS", "job_id": job_id, "strategy": finished["strategy"],
            "attempts": finished["attempts"], "report_sha256": digest}


def verify_catalog(port: int, timeout: float) -> dict:
    catalog = wait_for(port, "/api/v1/research/strategies", time.monotonic() + timeout)
    strategies = catalog.get("strategies")
    if not isinstance(strategies, list) or len(strategies) != 4:
        raise ValueError("Expected four released strategies")
    if any(entry["status"] != "FROZEN_PAPER" for entry in strategies):
        raise ValueError("The running API does not expose the frozen lineup")

    results = []
    for entry in strategies:
        strategy = entry["id"]
        scenarios = entry["scenarios"]
        if not scenarios:
            raise ValueError(f"{strategy} has no replay scenarios")
        for scenario in scenarios:
            try:
                result = verify(port, timeout, strategy, None, None, scenario=scenario)
            except (OSError, HTTPException, ValueError) as exc:
                raise ValueError(f"{strategy}/{scenario}: {exc}") from exc
            results.append({**result, "scenario": scenario})

    if not results:
        raise ValueError("The strategy catalog has no runnable scenarios")
    return {"status": "PASS", "passed": len(results), "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--timeout", type=int, default=60)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--strategy", default="quant_event_aligned")
    mode.add_argument("--job-id", help="Read an existing replay after a service restart")
    mode.add_argument("--all-strategies", action="store_true", help="Run every published replay scenario in the catalog")
    parser.add_argument("--report-sha256", help="Expected digest of the existing replay")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.timeout <= 0:
        parser.error("Use a valid port and a positive timeout")
    if args.job_id is not None and not re.fullmatch(r"[a-f0-9]{32}", args.job_id):
        parser.error("--job-id must be a replay identifier")
    if args.report_sha256 is not None and (args.job_id is None
            or not re.fullmatch(r"[a-f0-9]{64}", args.report_sha256)):
        parser.error("--report-sha256 requires an existing job and its SHA-256 digest")
    try:
        if args.all_strategies:
            result = verify_catalog(args.port, args.timeout)
        else:
            result = verify(args.port, args.timeout, args.strategy, args.job_id, args.report_sha256)
    except (OSError, HTTPException, ValueError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
