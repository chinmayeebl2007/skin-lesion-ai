import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from app.config import ARTIFACTS_DIR


@contextmanager
def database():
    path = Path(os.getenv("SKIN_BENCH_DB", str(ARTIFACTS_DIR / "runtime" / "benchmarks.sqlite3")))
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5)) as connection, connection:
        connection.row_factory = sqlite3.Row
        connection.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, state TEXT NOT NULL, payload TEXT NOT NULL)")
        connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS single_job ON jobs((1)) WHERE state IN ('running', 'cancelling')")
        connection.execute("CREATE TABLE IF NOT EXISTS prediction_activity (stamp REAL NOT NULL)")
        yield connection


def prediction_activity():
    import time

    now = time.time()
    with database() as connection:
        connection.execute("DELETE FROM prediction_activity WHERE stamp < ?", (now - 86400,))
        connection.execute("INSERT INTO prediction_activity VALUES (?)", (now,))


def prediction_overlap(start, end):
    with database() as connection:
        return bool(connection.execute(
            "SELECT 1 FROM prediction_activity WHERE stamp BETWEEN ? AND ? LIMIT 1",
            (start, end),
        ).fetchone())


def insert(job):
    with database() as connection:
        connection.execute("INSERT INTO jobs VALUES (?, ?, ?)", (job["id"], job["state"], json.dumps(job)))


def update(job):
    with database() as connection:
        connection.execute("UPDATE jobs SET state=?, payload=? WHERE id=?", (job["state"], json.dumps(job), job["id"]))


def get(job_id):
    with database() as connection:
        row = connection.execute("SELECT payload FROM jobs WHERE id=?", (job_id,)).fetchone()
        return json.loads(row["payload"]) if row else None


def active_jobs():
    with database() as connection:
        return [json.loads(row["payload"]) for row in connection.execute(
            "SELECT payload FROM jobs WHERE state IN ('running','cancelling')"
        )]


def compatible(current, reference):
    a, b = current["request"], reference["request"]
    if a["device"] == b["device"] or any(a[key] != b[key] for key in (
        "model", "sample_count", "batch_size", "cpu_threads", "warmups", "repeats"
    )):
        return False
    left, right = current["result"], reference["result"]
    keys = ("checkpoint_sha256", "sample_ids", "preprocessing", "precision", "scope",
            "tf32_matmul", "tf32_cudnn", "cudnn_benchmark")
    return (
        all(left.get(key) is not None and left.get(key) == right.get(key) for key in keys)
        and _environment(left["hardware"]) == _environment(right["hardware"])
        and not any(row.get("prediction_overlap") or row.get("background_load_flag") for row in (left, right))
    )


def _environment(hardware):
    gpu = hardware.get("gpu") or {}
    cpu = hardware["cpu"]
    return (
        *(hardware[key] for key in ("os", "python", "torch", "cuda_version", "cudnn")),
        *(cpu[key] for key in ("model", "architecture", "physical_cores", "logical_cores")),
        hardware["ram"]["total_bytes"],
        *(gpu.get(key) for key in ("name", "compute_capability", "total_memory_bytes", "driver")),
    )


def reference_for(job):
    with database() as connection:
        rows = connection.execute("SELECT payload FROM jobs WHERE state='succeeded' ORDER BY rowid DESC")
        for row in rows:
            candidate = json.loads(row["payload"])
            if compatible(job, candidate):
                return candidate
    return None

