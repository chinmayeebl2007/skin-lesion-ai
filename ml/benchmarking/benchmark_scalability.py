
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from ml.benchmarking.memory_utils import ProcessMemoryMonitor
from ml.datasets.ham10000_dataset import (
    HAM10000Dataset,
    load_split_dataframe,
)
from ml.models.resnet18_transfer import ResNet18Transfer
from ml.preprocessing.transforms import get_test_transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "resnet18_transfer_best.pth"
REPORT_DIR = PROJECT_ROOT / "artifacts" / "reports"
PLOT_DIR = PROJECT_ROOT / "artifacts" / "plots"

NUM_CLASSES = 7
BATCH_SIZES = [1, 8, 16, 32, 64]
SAMPLE_COUNTS = [64, 128, 256]


def load_model(device):
    """Load the existing trained model without retraining."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {MODEL_PATH}")

    model = ResNet18Transfer(num_classes=NUM_CLASSES)
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def load_images(max_samples):
    """Load and preprocess a fixed number of held-out test images."""
    dataframe = load_split_dataframe("test")

    if max_samples > len(dataframe):
        raise ValueError(
            f"Requested {max_samples} images, but the test split "
            f"contains only {len(dataframe)}."
        )

    dataframe = dataframe.head(max_samples).reset_index(drop=True)

    dataset = HAM10000Dataset(
        dataframe=dataframe,
        transform=get_test_transforms(),
    )

    images = []
    for index in range(len(dataset)):
        image_tensor, _ = dataset[index]
        images.append(image_tensor)

    return torch.stack(images)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_benchmark(model, images, device, sample_count, batch_size, repeats, warmup):
    """Measure inference time, process RAM and peak GPU memory."""
    selected_images = images[:sample_count]
    effective_batch_size = min(batch_size, sample_count)

    # Warmup reduces the impact of initial runtime setup.
    warmup_batch = selected_images[:effective_batch_size].to(device)

    with torch.inference_mode():
        for _ in range(warmup):
            model(warmup_batch)

    synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        baseline_memory = torch.cuda.memory_allocated(device)
    else:
        baseline_memory = 0

    memory_monitor = ProcessMemoryMonitor().start()

    try:
        total_elapsed = 0.0
        total_batches = 0

        with torch.inference_mode():
            for _ in range(repeats):
                start = time.perf_counter()

                for start_index in range(0, sample_count, effective_batch_size):
                    end_index = min(
                        start_index + effective_batch_size,
                        sample_count,
                    )

                    # Transfer to device is included in the timed measurement.
                    batch = selected_images[start_index:end_index].to(device)
                    model(batch)
                    total_batches += 1

                synchronize(device)
                total_elapsed += time.perf_counter() - start

    finally:
        memory_metrics = memory_monitor.stop()

    total_processed = sample_count * repeats
    latency_ms = total_elapsed * 1000 / total_processed
    throughput = total_processed / total_elapsed

    if device.type == "cuda":
        peak_allocated_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        )
        additional_peak_mb = max(
            0.0,
            torch.cuda.max_memory_allocated(device) - baseline_memory,
        ) / (1024 ** 2)
        peak_reserved_mb = (
            torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        )
    else:
        peak_allocated_mb = None
        additional_peak_mb = None
        peak_reserved_mb = None

    return {
        "device": device.type,
        "device_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else "CPU"
        ),
        "sample_count": sample_count,
        "batch_size": effective_batch_size,
        "repeats": repeats,
        "total_time_seconds": round(total_elapsed, 4),
        "avg_latency_ms_per_image": round(latency_ms, 4),
        "throughput_images_per_second": round(throughput, 4),
        **memory_metrics,
        "peak_gpu_allocated_mb": (
            round(peak_allocated_mb, 2)
            if peak_allocated_mb is not None else None
        ),
        "additional_peak_gpu_memory_mb": (
            round(additional_peak_mb, 2)
            if additional_peak_mb is not None else None
        ),
        "peak_gpu_reserved_mb": (
            round(peak_reserved_mb, 2)
            if peak_reserved_mb is not None else None
        ),
        "total_batches_per_run": (
            sample_count + effective_batch_size - 1
        ) // effective_batch_size,
    }


def save_results(results):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    cpu_lookup = {
        (row["sample_count"], row["batch_size"]): row
        for row in results
        if row["device"] == "cpu"
    }

    for row in results:
        cpu_row = cpu_lookup.get(
            (row["sample_count"], row["batch_size"])
        )

        if row["device"] == "cuda" and cpu_row:
            row["gpu_speedup_vs_cpu"] = round(
                cpu_row["total_time_seconds"]
                / row["total_time_seconds"],
                3,
            )
        else:
            row["gpu_speedup_vs_cpu"] = None

    csv_path = REPORT_DIR / "parallel_scalability_benchmark.csv"
    json_path = REPORT_DIR / "parallel_scalability_benchmark.json"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "experiment": "ResNet-18 inference scalability and GPU memory",
        "checkpoint": str(MODEL_PATH),
        "sample_counts": SAMPLE_COUNTS,
        "batch_sizes": BATCH_SIZES,
        "measurement_scope": (
            "Inference time includes tensor transfer to the selected device. "
            "Image decoding and preprocessing occur before timing. "
            "CPU RAM fields measure sampled Python process RSS during inference. "
            "GPU memory fields measure PyTorch allocated/reserved memory, "
            "not total system or physical GPU memory usage."
        ),
        "results": results,
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    # Plot 1: throughput versus batch size, one curve per sample count.
    for device_type in sorted({row["device"] for row in results}):
        plt.figure(figsize=(9, 5))

        for sample_count in SAMPLE_COUNTS:
            rows = sorted(
                [
                    row for row in results
                    if row["device"] == device_type
                    and row["sample_count"] == sample_count
                ],
                key=lambda row: row["batch_size"],
            )

            if rows:
                plt.plot(
                    [row["batch_size"] for row in rows],
                    [row["throughput_images_per_second"] for row in rows],
                    marker="o",
                    label=f"{sample_count} images",
                )

        plt.xlabel("Batch size")
        plt.ylabel("Throughput (images/second)")
        plt.title(f"{device_type.upper()} Throughput Scalability")
        plt.xticks(BATCH_SIZES)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            PLOT_DIR / f"scalability_throughput_{device_type}.png",
            dpi=160,
        )
        plt.close()

    # Plot 2: incremental peak GPU memory by batch size.
    gpu_rows = [row for row in results if row["device"] == "cuda"]

    if gpu_rows:
        plt.figure(figsize=(9, 5))

        for sample_count in SAMPLE_COUNTS:
            rows = sorted(
                [
                    row for row in gpu_rows
                    if row["sample_count"] == sample_count
                ],
                key=lambda row: row["batch_size"],
            )

            if rows:
                plt.plot(
                    [row["batch_size"] for row in rows],
                    [row["additional_peak_gpu_memory_mb"] for row in rows],
                    marker="o",
                    label=f"{sample_count} images",
                )

        plt.xlabel("Batch size")
        plt.ylabel("Additional peak allocated GPU memory (MB)")
        plt.title("GPU Memory Growth with Batch Size")
        plt.xticks(BATCH_SIZES)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            PLOT_DIR / "scalability_gpu_memory.png",
            dpi=160,
        )
        plt.close()

    print("\nSaved benchmark outputs:")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    print(f"Plots: {PLOT_DIR}")


def main():
    parser = argparse.ArgumentParser(
        description="Measure inference scalability and GPU memory."
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timed passes per configuration (default: 3).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup passes per configuration (default: 1).",
    )
    args = parser.parse_args()

    if args.repeats < 1 or args.warmup < 0:
        parser.error("Repeats must be positive; warmup cannot be negative.")

    print("=" * 70)
    print("INFERENCE SCALABILITY AND GPU MEMORY EXPERIMENT")
    print("=" * 70)
    print(f"Checkpoint: {MODEL_PATH}")
    print(f"Sample counts: {SAMPLE_COUNTS}")
    print(f"Batch sizes: {BATCH_SIZES}")
    print(f"Timed repeats: {args.repeats}")

    max_samples = max(SAMPLE_COUNTS)

    print("\nLoading and preprocessing test images...")
    images = load_images(max_samples)
    print(f"Prepared tensor shape: {tuple(images.shape)}")

    devices = [torch.device("cpu")]

    if torch.cuda.is_available():
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        devices.append(torch.device("cuda"))
    else:
        print("CUDA is unavailable; running CPU measurements only.")

    results = []

    for device in devices:
        print(f"\nLoading model on {device.type.upper()}...")
        model = load_model(device)

        for sample_count in SAMPLE_COUNTS:
            for batch_size in BATCH_SIZES:
                print(
                    f"{device.type.upper()} | samples={sample_count} | "
                    f"batch={batch_size}"
                )

                result = run_benchmark(
                    model=model,
                    images=images,
                    device=device,
                    sample_count=sample_count,
                    batch_size=batch_size,
                    repeats=args.repeats,
                    warmup=args.warmup,
                )
                results.append(result)

                print(
                    f"  {result['throughput_images_per_second']:.2f} images/sec, "
                    f"{result['avg_latency_ms_per_image']:.2f} ms/image, "
                    f"peak process RAM: {result['peak_cpu_ram_mb']:.2f} MB"
                )

                if result["additional_peak_gpu_memory_mb"] is not None:
                    print(
                        "  Additional peak GPU memory: "
                        f"{result['additional_peak_gpu_memory_mb']:.2f} MB"
                    )

        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    save_results(results)

    print("\nFINAL SUMMARY")
    print("-" * 105)
    print(
        f"{'Device':<8} {'Samples':>8} {'Batch':>7} "
        f"{'Images/sec':>12} {'Latency ms':>12} "
        f"{'CPU RAM MB':>12} {'GPU mem MB':>12} {'Speedup':>10}"
    )

    for row in results:
        memory = row["additional_peak_gpu_memory_mb"]
        memory_text = f"{memory:.1f}" if memory is not None else "-"
        speedup = row["gpu_speedup_vs_cpu"]
        speedup_text = f"{speedup:.2f}x" if speedup is not None else "-"

        print(
            f"{row['device']:<8} "
            f"{row['sample_count']:>8} "
            f"{row['batch_size']:>7} "
            f"{row['throughput_images_per_second']:>12.2f} "
            f"{row['avg_latency_ms_per_image']:>12.2f} "
            f"{row['peak_cpu_ram_mb']:>12.2f} "
            f"{memory_text:>12} "
            f"{speedup_text:>10}"
        )

    print("\nScalability experiment complete.")


if __name__ == "__main__":
    main()
