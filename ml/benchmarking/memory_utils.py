
import threading
import time

import psutil


class ProcessMemoryMonitor:
    """Sample the current Python process's RAM usage during a workload."""

    def __init__(self, interval_seconds=0.01):
        self.process = psutil.Process()
        self.interval_seconds = interval_seconds
        self.baseline_mb = 0.0
        self.peak_mb = 0.0
        self._running = False
        self._thread = None

    @staticmethod
    def _to_mb(memory_bytes):
        return memory_bytes / (1024 * 1024)

    def _sample_memory(self):
        while self._running:
            try:
                current_mb = self._to_mb(
                    self.process.memory_info().rss
                )
                self.peak_mb = max(self.peak_mb, current_mb)
            except psutil.Error:
                pass

            time.sleep(self.interval_seconds)

    def start(self):
        self.baseline_mb = self._to_mb(
            self.process.memory_info().rss
        )
        self.peak_mb = self.baseline_mb
        self._running = True

        self._thread = threading.Thread(
            target=self._sample_memory,
            daemon=True,
        )
        self._thread.start()

        return self

    def stop(self):
        self._running = False

        if self._thread is not None:
            self._thread.join()

        try:
            current_mb = self._to_mb(
                self.process.memory_info().rss
            )
            self.peak_mb = max(self.peak_mb, current_mb)
        except psutil.Error:
            pass

        return {
            "baseline_cpu_ram_mb": round(self.baseline_mb, 2),
            "peak_cpu_ram_mb": round(self.peak_mb, 2),
            "additional_peak_cpu_ram_mb": round(
                max(0.0, self.peak_mb - self.baseline_mb),
                2,
            ),
        }
