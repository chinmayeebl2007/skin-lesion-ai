import hashlib
import json
import sys
import time
from pathlib import Path

import torch

from ml.benchmarking.hardware import hardware_info
from ml.benchmarking.analysis import profile_batch, variability
from ml.benchmarking.telemetry import PowerSampler
from ml.benchmarking.runner import measure
from ml.datasets.ham10000_dataset import HAM10000Dataset, load_split_dataframe
from ml.models.checkpoints import MODEL_DIR, MODEL_FILES, load_model
from ml.preprocessing.transforms import get_test_transforms


def run(request, cancel_path):
    device = torch.device(request["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    torch.set_num_threads(request["cpu_threads"] if device.type == "cpu" else 1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    frame = load_split_dataframe("test").head(request["sample_count"]).reset_index(drop=True)
    if len(frame) != request["sample_count"]:
        raise ValueError("Test split is smaller than the requested workload")
    transform = get_test_transforms()
    dataset = HAM10000Dataset(dataframe=frame, transform=None)
    checkpoint = MODEL_DIR / MODEL_FILES[request["model"]]
    fingerprint = hashlib.sha256()
    with checkpoint.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            fingerprint.update(block)
    model = load_model(request["model"], device)
    samples = []
    load_time = preprocess_time = 0.0
    for index in range(len(dataset)):
        if cancel_path.exists():
            raise InterruptedError("Benchmark cancelled")
        start = time.perf_counter()
        image = dataset[index][0]
        decoded = time.perf_counter()
        samples.append(transform(image))
        load_time += decoded - start
        preprocess_time += time.perf_counter() - decoded
    images = torch.stack(samples)
    del samples
    hardware = hardware_info()
    workload = (
        model, images, device, request["batch_size"], request["repeats"],
        request["warmups"], cancel_path.exists,
    )
    if request.get("sample_energy") and device.type == "cuda":
        with PowerSampler(hardware["gpu"]["name"]) as sampler:
            metrics = measure(*workload, power=sampler)
            metrics["energy"] = sampler.summarize(metrics.pop("_energy_windows"), metrics["total_images_processed"])
    else:
        metrics = measure(*workload)
        metrics.pop("_energy_windows", None)
        if request.get("sample_energy"):
            metrics["energy"] = {"reason": "CPU package power is unavailable on this application interface."}
    metrics["variability"] = variability(metrics["repetition_seconds"])
    if request.get("profile") and not cancel_path.exists():
        metrics["profile"] = {
            "decode_and_dataset_ms": load_time * 1000,
            "transform_ms": preprocess_time * 1000,
            "preparation_images": len(images),
            **profile_batch(model, images[:request["batch_size"]], device),
        }
    return {
        **metrics, "cpu_threads": torch.get_num_threads(), "hardware": hardware,
        "checkpoint_sha256": fingerprint.hexdigest(), "sample_ids": frame.image_id.tolist(),
        "preprocessing": "ham10000-rgb-224-imagenet-v1", "precision": "fp32",
        "tf32_matmul": False, "tf32_cudnn": False, "cudnn_benchmark": False,
        "scope": "preprocessed-batch-transfer-and-forward-v1",
    }


def main():
    request_file, result_file, cancel_file = map(Path, sys.argv[1:])
    try:
        output = {"result": run(json.loads(request_file.read_text(encoding="utf-8")), cancel_file)}
    except InterruptedError:
        output = {"cancelled": True}
    except torch.cuda.OutOfMemoryError:
        output = {"error": "CUDA ran out of memory. Retry with a smaller batch size."}
    except Exception as exc:
        output = {"error": f"Benchmark failed ({type(exc).__name__}): {exc}"}
    result_file.write_text(json.dumps(output), encoding="utf-8")


if __name__ == "__main__":
    main()

