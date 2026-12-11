import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import psutil

from app.config import PROJECT_ROOT
from app.services import benchmark_store as store

LOCK = threading.RLock()
WORKERS = {}


class BusyError(Exception):
    pass


def _process_token(pid):
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return None


def recover_jobs():
    with LOCK:
        for job in store.active_jobs():
            token = job.get("server_token")
            if token is None or _process_token(job["server_pid"]) == token:
                continue
            worker_token = job.get("worker_token")
            if worker_token is not None and _process_token(job["worker_pid"]) == worker_token:
                continue
            job.update(state="interrupted", error="The benchmark server stopped.")
            store.update(job)


def start(request):
    with LOCK:
        recover_jobs()
        job = {
            "id": uuid4().hex, "state": "running", "request": request,
            "source": "live_model_inference", "server_pid": os.getpid(),
            "server_token": _process_token(os.getpid()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            store.insert(job)
        except sqlite3.IntegrityError as exc:
            raise BusyError("Another benchmark is already running.") from exc
        threading.Thread(target=_run, args=(job,), daemon=True).start()
        return job.copy()


def _run(job):
    started = time.time()
    try:
        with tempfile.TemporaryDirectory(prefix="skin-benchmark-") as temporary:
            directory = Path(temporary)
            request, result, cancel = (directory / name for name in ("request.json", "result.json", "cancel"))
            request.write_text(json.dumps(job["request"]), encoding="utf-8")
            with LOCK:
                process = subprocess.Popen(
                    [sys.executable, "-B", "-m", "ml.benchmarking.worker", str(request), str(result), str(cancel)],
                    cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                WORKERS[job["id"]] = process
                job["worker_pid"] = process.pid
                job["worker_token"] = _process_token(process.pid)
                state = store.get(job["id"])["state"]
                job["state"] = state
                store.update(job)
            cancellation_deadline = None
            try:
                while process.poll() is None:
                    if store.get(job["id"])["state"] == "cancelling":
                        if cancellation_deadline is None:
                            cancel.touch()
                            cancellation_deadline = time.monotonic() + 5
                        elif time.monotonic() >= cancellation_deadline:
                            process.terminate()
                    time.sleep(0.1)
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=5)
            payload = json.loads(result.read_text(encoding="utf-8")) if result.exists() else {}
        with LOCK:
            if store.get(job["id"])["state"] == "cancelling" or payload.get("cancelled"):
                job["state"] = "cancelled"
            elif "result" in payload:
                job.update(state="succeeded", result=payload["result"])
                job["result"]["prediction_overlap"] = store.prediction_overlap(started, time.time())
                reference = store.reference_for(job)
                if reference:
                    job["reference_id"] = reference["id"]
                    job["reference"] = reference["result"]
                    cpu, gpu = (job["result"], job["reference"]) if job["request"]["device"] == "cpu" else (job["reference"], job["result"])
                    job["gpu_speedup"] = cpu["total_time_seconds"] / gpu["total_time_seconds"]
            else:
                job.update(state="failed", error=payload.get("error", "Benchmark worker exited without a result."))
            store.update(job)
    except Exception as exc:
        with LOCK:
            job.update(state="failed", error=f"Benchmark worker failed: {type(exc).__name__}")
            store.update(job)
    finally:
        with LOCK:
            WORKERS.pop(job["id"], None)


def cancel(job_id):
    with LOCK, store.database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT payload FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            return None
        job = json.loads(row["payload"])
        if job["state"] == "running":
            job["state"] = "cancelling"
            connection.execute("UPDATE jobs SET state=?, payload=? WHERE id=?",
                               (job["state"], json.dumps(job), job_id))
        return job


def shutdown():
    with LOCK:
        ids = list(WORKERS)
    for job_id in ids:
        cancel(job_id)

