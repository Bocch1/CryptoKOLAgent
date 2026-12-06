"""SQLite-backed replay job queue with atomic claims and bounded lease retries."""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

LEASE_SECONDS = 300
MAX_ATTEMPTS = 3
MAX_PENDING = 64
DB_BUSY_TIMEOUT_SECONDS = 6.0
logger = logging.getLogger(__name__)


class QueueFull(Exception):
    pass


class IdempotencyConflict(Exception):
    pass


@dataclass(frozen=True)
class Claim:
    job_id: str
    strategy: str
    scenario: str
    token: str
    runtime_key: str | None = None
    input_snapshot: str | None = None


class ResearchJobs:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.path, timeout=DB_BUSY_TIMEOUT_SECONDS)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            # Concurrent first starts can return SQLITE_BUSY during the WAL transition
            # without waiting for SQLite's normal busy timeout.
            deadline = time.monotonic() + DB_BUSY_TIMEOUT_SECONDS
            while True:
                try:
                    mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                    if mode != "wal":
                        raise RuntimeError("Research database requires SQLite WAL mode")
                    break
                except sqlite3.OperationalError as exc:
                    if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.025)
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS replay_job (
                    id TEXT PRIMARY KEY,
                    strategy TEXT NOT NULL,
                    scenario TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('queued','running','succeeded','failed')),
                    created_at REAL NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    completed_at REAL,
                    lease_until REAL,
                    lease_token TEXT,
                    idempotency_key TEXT UNIQUE,
                    runtime_key TEXT,
                    input_snapshot TEXT,
                    result_json TEXT,
                    error TEXT
                );
                CREATE INDEX IF NOT EXISTS replay_job_status ON replay_job(status, created_at);
                CREATE INDEX IF NOT EXISTS replay_job_recent ON replay_job(created_at, id);
                CREATE TABLE IF NOT EXISTS replay_worker (
                    id INTEGER PRIMARY KEY CHECK(id = 1),
                    seen_at REAL NOT NULL
                );
            """)
            conn.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(replay_job)")}
            if "input_snapshot" not in columns:
                conn.execute("ALTER TABLE replay_job ADD COLUMN input_snapshot TEXT")
            if "runtime_key" not in columns:
                conn.execute("ALTER TABLE replay_job ADD COLUMN runtime_key TEXT")
                conn.execute("""
                    UPDATE replay_job SET runtime_key = CASE strategy
                        WHEN 'structural_reversal' THEN 'v35@frozen'
                        WHEN 'smart_money' THEN 'local-v1@btc-4h-shadow-v1'
                        WHEN 'adaptive_grid' THEN 'local-v1@btc-4h-shadow-v1'
                    END
                """)

    def enqueue(
        self, strategy: str, scenario: str, request_key: str | None, *,
        runtime_key: str | None = None, capture_inputs: Callable[[], str] | None = None,
    ) -> str:
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if request_key:
                row = conn.execute(
                    "SELECT id, strategy, scenario FROM replay_job WHERE idempotency_key = ?", (request_key,),
                ).fetchone()
                if row:
                    if (row["strategy"], row["scenario"]) != (strategy, scenario):
                        raise IdempotencyConflict
                    return row["id"]
            count = conn.execute(
                "SELECT COUNT(*) FROM replay_job WHERE status IN ('queued', 'running')",
            ).fetchone()[0]
            if count >= MAX_PENDING:
                raise QueueFull
            job_id = uuid4().hex
            snapshot = capture_inputs() if capture_inputs is not None else None
            conn.execute(
                """INSERT INTO replay_job(id, strategy, scenario, status, created_at, idempotency_key,
                                          runtime_key, input_snapshot)
                   VALUES (?, ?, ?, 'queued', ?, ?, ?, ?)""",
                (job_id, strategy, scenario, time.time(), request_key, runtime_key, snapshot),
            )
        return job_id

    def claim(self) -> Claim | None:
        token = uuid4().hex
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = time.time()
            conn.execute("""
                INSERT INTO replay_worker VALUES (1, ?)
                ON CONFLICT(id) DO UPDATE SET seen_at = excluded.seen_at
            """, (now,))
            conn.execute("""
                UPDATE replay_job SET status='failed', completed_at=?, error='WORKER_LEASE_EXHAUSTED',
                                      lease_until=NULL, lease_token=NULL
                WHERE status='running' AND lease_until<=? AND attempts>=?
            """, (now, now, MAX_ATTEMPTS))
            row = conn.execute("""
                UPDATE replay_job SET status='running', lease_token=?, lease_until=?, attempts=attempts+1
                WHERE id=(
                    SELECT id FROM replay_job
                    WHERE status='queued' OR (status='running' AND lease_until<=? AND attempts<?)
                    ORDER BY created_at, id LIMIT 1
                )
                RETURNING id, strategy, scenario, runtime_key, input_snapshot
            """, (token, now + LEASE_SECONDS, now, MAX_ATTEMPTS)).fetchone()
        return Claim(token=token, job_id=row["id"], strategy=row["strategy"], scenario=row["scenario"],
                     runtime_key=row["runtime_key"], input_snapshot=row["input_snapshot"]) if row else None

    def pin_snapshot(self, claim: Claim, snapshot: str) -> bool:
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            change = conn.execute("""
                UPDATE replay_job SET input_snapshot=?
                WHERE id=? AND status='running' AND lease_token=? AND lease_until>?
                  AND input_snapshot IS NULL
            """, (snapshot, claim.job_id, claim.token, time.time()))
            return change.rowcount == 1

    def renew(self, claim: Claim) -> bool:
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = time.time()
            change = conn.execute("""
                UPDATE replay_job SET lease_until=?
                WHERE id=? AND status='running' AND lease_token=? AND lease_until>?
            """, (now + LEASE_SECONDS, claim.job_id, claim.token, now))
            if change.rowcount != 1:
                return False
            conn.execute("UPDATE replay_worker SET seen_at=? WHERE id=1", (now,))
            return True

    @contextmanager
    def keep_lease(self, claim: Claim):
        stop = Event()

        def maintain():
            while not stop.wait(LEASE_SECONDS / 3):
                try:
                    if not self.renew(claim):
                        return
                except sqlite3.OperationalError:
                    logger.warning("Could not renew replay lease %s", claim.job_id, exc_info=True)

        worker = Thread(target=maintain, name="replay-lease", daemon=True)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            worker.join()

    def finish(self, claim: Claim, result: dict | None = None, error: str | None = None) -> bool:
        if (result is None) == (error is None):
            raise ValueError("Specify one result or one error")
        payload = json.dumps(result, allow_nan=False) if result is not None else None
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = time.time()
            changed = conn.execute("""
                UPDATE replay_job SET status=?, result_json=?, error=?, completed_at=?,
                                      lease_until=NULL, lease_token=NULL
                WHERE id=? AND status='running' AND lease_token=? AND lease_until>?
            """, ("failed" if error is not None else "succeeded", payload, error, now, claim.job_id, claim.token, now))
            return changed.rowcount == 1

    def get(self, job_id: str) -> dict | None:
        with self.connection() as conn:
            row = conn.execute("""
                SELECT id, strategy, scenario, status, created_at, completed_at, attempts, error, runtime_key, result_json
                FROM replay_job WHERE id=?
            """, (job_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        payload = result.pop("result_json")
        result["result"] = json.loads(payload) if payload else None
        return result

    def recent(self, limit: int, *, strategy_ids: tuple[str, ...] = ()) -> list[dict]:
        if not 1 <= limit <= 50:
            raise ValueError("Replay history limit must be between 1 and 50")
        placeholders = ", ".join("?" for _ in strategy_ids)
        selection = f"WHERE strategy IN ({placeholders})" if strategy_ids else ""
        with self.connection() as conn:
            rows = conn.execute(f"""
                SELECT id, strategy, scenario, status, created_at, completed_at, attempts, error, runtime_key
                FROM replay_job {selection} ORDER BY created_at DESC, id DESC LIMIT ?
            """, (*strategy_ids, limit)).fetchall()
        return [dict(row) for row in rows]

    def worker_seen_recently(self) -> bool:
        with self.connection() as conn:
            result = conn.execute("SELECT seen_at FROM replay_worker WHERE id=1").fetchone()
        return result is not None and time.time() - result["seen_at"] < LEASE_SECONDS
