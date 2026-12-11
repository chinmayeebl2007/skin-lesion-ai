"""Comparable measurements and explicitly separate profiling passes."""
import math
import statistics
import time

import torch


def variability(samples):
    if not samples:
        return None
    mean = statistics.mean(samples)
    variance = statistics.variance(samples) if len(samples) > 1 else None
    deviation = math.sqrt(variance) if variance is not None else None
    return {
        "count": len(samples), "min_seconds": min(samples), "max_seconds": max(samples),
        "mean_seconds": mean, "median_seconds": statistics.median(samples),
        "variance_seconds_squared": variance, "sample_standard_deviation_seconds": deviation,
        "coefficient_of_variation_percent": 100 * deviation / mean if deviation is not None and mean else None,
    }


def profile_batch(model, images, device):
    """One synchronized diagnostic batch, separate from the normal timed repeats."""
    cuda = device.type == "cuda"

    def timed(action):
        if cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        output = action()
        if cuda:
            torch.cuda.synchronize(device)
        return output, 1000 * (time.perf_counter() - start)

    with torch.inference_mode():
        total_start = time.perf_counter()
        if cuda:
            batch, transfer_in = timed(lambda: images.to(device))
        else:
            batch, transfer_in = images, None
        logits, forward = timed(lambda: model(batch))
        if cuda:
            logits, transfer_out = timed(lambda: logits.cpu())
        else:
            transfer_out = None
        _, postprocessing = timed(lambda: logits.softmax(dim=1).argmax(dim=1))
    return {
        "images": len(images), "cpu_to_gpu_ms": transfer_in, "forward_ms": forward,
        "gpu_to_cpu_ms": transfer_out, "postprocessing_ms": postprocessing,
        "profile_batch_wall_ms": 1000 * (time.perf_counter() - total_start),
    }

