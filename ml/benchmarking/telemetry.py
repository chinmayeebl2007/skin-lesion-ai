"""System telemetry from psutil and a uniquely matched NVIDIA device."""
import csv
from datetime import datetime, timezone
from functools import lru_cache
import shutil
import subprocess
from threading import Event, Lock, Thread
import time

import psutil
import torch


@lru_cache(maxsize=1)
def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def gpu_sample(name=None):
    name = name or gpu_name()
    executable = shutil.which("nvidia-smi")
    if not name or not executable:
        return None
    keys = ("name", "utilization.gpu", "memory.used", "memory.free", "memory.total", "temperature.gpu", "power.draw")
    try:
        result = subprocess.run(
            [executable, "--query-gpu=" + ",".join(keys), "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=2,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        matches = [row for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True)
                   if len(row) == len(keys) and row[0] == name]
        if len(matches) != 1:
            return None
        values = {}
        for key, value in zip(("utilization_percent", "used_mib", "free_mib", "total_mib", "temperature_c", "power_w"), matches[0][1:]):
            try:
                number = float(value)
                values[key] = number if 0 <= number < float("inf") else None
            except ValueError:
                values[key] = None
        return {"name": name, **values}
    except (OSError, subprocess.SubprocessError):
        return None


class SystemMonitor:
    def __init__(self):
        self.previous = None
        self.lock = Lock()

    def read(self):
        with self.lock:
            current = [(sum(times) - getattr(times, "guest", 0) - getattr(times, "guest_nice", 0),
                        times.idle + getattr(times, "iowait", 0))
                       for times in psutil.cpu_times(percpu=True)]
            previous, self.previous = self.previous, current
        core = []
        totals = busy = 0
        if previous and len(previous) == len(current):
            for (total, idle), (old_total, old_idle) in zip(current, previous):
                duration = total - old_total
                active = max(0, min(duration, duration - (idle - old_idle)))
                core.append(100 * active / duration if duration > 0 else None)
                if duration > 0:
                    totals += duration
                    busy += active
        ram = psutil.virtual_memory()
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "scope": "system-wide",
            "cpu_percent": 100 * busy / totals if totals else None,
            "logical_processor_percent": core,
            "ram_percent": ram.percent,
            "ram_used_bytes": ram.total - ram.available,
            "ram_total_bytes": ram.total,
            "gpu": gpu_sample(),
            "cpu_power_w": None,
        }


def integrate_power(samples, windows):
    """Interpolate only across bracketed windows with at least two interior samples."""
    energy = duration = 0
    for start, end in windows:
        interior = [(stamp, watts) for stamp, watts in samples if start < stamp < end]
        before = next(((stamp, watts) for stamp, watts in reversed(samples) if stamp <= start), None)
        after = next(((stamp, watts) for stamp, watts in samples if stamp >= end), None)
        if len(interior) < 2 or before is None or after is None:
            return None
        points = [before, *interior, after]
        if any(right[0] - left[0] > 2 for left, right in zip(points, points[1:])):
            return None
        def interpolate(left, right, stamp):
            return left[1] + (right[1] - left[1]) * (stamp - left[0]) / (right[0] - left[0])
        points[0] = (start, interpolate(before, interior[0], start))
        points[-1] = (end, interpolate(interior[-1], after, end))
        energy += sum((left[1] + right[1]) * (right[0] - left[0]) / 2
                      for left, right in zip(points, points[1:]))
        duration += end - start
    return {"joules": energy, "mean_watts": energy / duration} if duration else None


class PowerSampler:
    def __init__(self, name):
        self.name = name
        self.samples = []
        self.first = Event()
        self.stopped = Event()
        self.thread = Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stopped.is_set():
            start = time.perf_counter()
            data = gpu_sample(self.name)
            end = time.perf_counter()
            if data and data["power_w"] is not None:
                self.samples.append(((start + end) / 2, data["power_w"]))
            self.first.set()
            self.stopped.wait(0.25)

    def __enter__(self):
        self.thread.start()
        self.first.wait(2.5)
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join(timeout=2.5)

    def summarize(self, windows, images):
        if windows:
            deadline = time.perf_counter() + 2.5
            while time.perf_counter() < deadline:
                if self.samples and self.samples[-1][0] >= windows[-1][1]:
                    break
                time.sleep(0.05)
        snapshot = self.samples.copy()
        result = integrate_power(snapshot, windows)
        if result and result["joules"] > 0:
            result.update(joules_per_image=result["joules"] / images, images_per_joule=images / result["joules"])
        return {
            **(result or {}), "samples": len(snapshot), "scope": "NVIDIA board power over timed repeat windows",
            "reason": None if result else "No usable NVIDIA board-power samples or timed repeats too short for integration.",
        }

