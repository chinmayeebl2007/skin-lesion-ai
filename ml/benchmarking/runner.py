import os
import time

import psutil
import torch

from ml.benchmarking.memory_utils import ProcessMemoryMonitor


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(model, images, device, batch_size, repeats, warmups, cancelled=lambda: False, power=None):
    def check_cancelled():
        if cancelled():
            raise InterruptedError("Benchmark cancelled")

    count = len(images)
    warm_batch = images[:batch_size].to(device)
    with torch.inference_mode():
        for _ in range(warmups):
            check_cancelled()
            model(warm_batch)
    synchronize(device)
    del warm_batch
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        gpu_baseline = torch.cuda.memory_allocated(device)
    else:
        gpu_baseline = None

    psutil.cpu_percent()
    samples = []
    windows = []
    monitor = ProcessMemoryMonitor().start()
    try:
        with torch.inference_mode():
            for _ in range(repeats):
                check_cancelled()
                synchronize(device)
                start = time.perf_counter()
                for index in range(0, count, batch_size):
                    check_cancelled()
                    model(images[index:index + batch_size].to(device))
                synchronize(device)
                end = time.perf_counter()
                samples.append(end - start)
                windows.append((start, end))
    finally:
        memory = monitor.stop()
    system_cpu = psutil.cpu_percent()
    elapsed = sum(samples)
    processed = count * repeats
    batches = ((count + batch_size - 1) // batch_size) * repeats
    return {
        "device": device.type,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "batch_size": batch_size, "images_per_repeat": count, "repeats": repeats,
        "total_images_processed": processed, "total_time_seconds": elapsed,
        "avg_latency_ms_per_image": 1000 * elapsed / processed,
        "avg_batch_latency_ms": 1000 * elapsed / batches,
        "throughput_images_per_second": processed / elapsed,
        "repetition_seconds": samples, "system_cpu_percent": system_cpu,
        "background_load_flag": (system_cpu >= 80 or bool(os.getenv("SKIN_BENCH_BACKGROUND_FLAG"))),
        **memory,
        "baseline_gpu_memory_mb": gpu_baseline / 2**20 if gpu_baseline is not None else None,
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated(device) / 2**20 if gpu_baseline is not None else None,
        "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20 if gpu_baseline is not None else None,
        "_energy_windows": windows if power is not None else [],
    }

