
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from ml.benchmarking.runner import measure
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
BATCH_SIZES = [1, 8, 16, 32]


def load_trained_model(device):
    """Load the existing trained ResNet-18 checkpoint."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = ResNet18Transfer(weights=None,num_classes=NUM_CLASSES)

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


def load_benchmark_images(number_of_images):
    """
    Load and preprocess a fixed set of test images.

    Image loading and preprocessing happen before timing, so the benchmark
    measures model inference rather than disk or image-decoding speed.
    """
    dataframe = load_split_dataframe("test")
    dataframe = dataframe.head(number_of_images).reset_index(drop=True)

    dataset = HAM10000Dataset(
        dataframe=dataframe,
        transform=get_test_transforms(),
    )

    images = []

    for index in range(len(dataset)):
        image_tensor, _ = dataset[index]
        images.append(image_tensor)

    return torch.stack(images)


def benchmark_model(model, images, device, batch_size, repeats, warmup):
    measured = measure(model, images, device, batch_size, repeats, warmup)
    fields = (
        "device", "device_name", "batch_size", "images_per_repeat", "repeats",
        "total_time_seconds", "avg_latency_ms_per_image", "avg_batch_latency_ms",
        "throughput_images_per_second", "baseline_cpu_ram_mb", "peak_cpu_ram_mb",
        "additional_peak_cpu_ram_mb",
    )
    return {key: round(measured[key], 4) if isinstance(measured[key], float)
            else measured[key] for key in fields}


def save_results(results):
    """Save raw measurements, a JSON summary, and comparison plots."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = REPORT_DIR / "parallel_inference_benchmark.csv"
    json_path = REPORT_DIR / "parallel_inference_benchmark.json"

    cpu_results = {
        row["batch_size"]: row
        for row in results
        if row["device"] == "cpu"
    }

    for row in results:
        cpu_row = cpu_results.get(row["batch_size"])

        if row["device"] == "cuda" and cpu_row:
            row["gpu_speedup_vs_cpu"] = round(
                cpu_row["total_time_seconds"]
                / row["total_time_seconds"],
                3,
            )
        else:
            row["gpu_speedup_vs_cpu"] = None

    fieldnames = list(results[0].keys())

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "experiment": "ResNet-18 CPU vs GPU inference benchmark",
        "checkpoint": str(MODEL_PATH),
        "measurement_scope": (
            "Preprocessed tensor transfer and model forward. Image loading and preprocessing are "
            "performed before timing. CPU RAM is sampled process RSS "
            "during inference; it includes the Python process and model."
        ),
        "results": results,
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    plt.figure(figsize=(9, 5))

    for device_type in sorted({row["device"] for row in results}):
        device_rows = sorted(
            [row for row in results if row["device"] == device_type],
            key=lambda row: row["batch_size"],
        )
        plt.plot(
            [row["batch_size"] for row in device_rows],
            [row["throughput_images_per_second"] for row in device_rows],
            marker="o",
            label=device_type.upper(),
        )

    plt.xlabel("Batch size")
    plt.ylabel("Throughput (images/second)")
    plt.title("ResNet-18 Inference Throughput: CPU vs GPU")
    plt.xticks(BATCH_SIZES)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "parallel_inference_throughput.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 5))

    for device_type in sorted({row["device"] for row in results}):
        device_rows = sorted(
            [row for row in results if row["device"] == device_type],
            key=lambda row: row["batch_size"],
        )
        plt.plot(
            [row["batch_size"] for row in device_rows],
            [row["avg_latency_ms_per_image"] for row in device_rows],
            marker="o",
            label=device_type.upper(),
        )

    plt.xlabel("Batch size")
    plt.ylabel("Average latency per image (ms)")
    plt.title("ResNet-18 Per-Image Latency: CPU vs GPU")
    plt.xticks(BATCH_SIZES)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "parallel_inference_latency.png", dpi=160)
    plt.close()

    print("\nBenchmark results saved:")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    print(f"Plots: {PLOT_DIR / 'parallel_inference_throughput.png'}")
    print(f"       {PLOT_DIR / 'parallel_inference_latency.png'}")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark ResNet-18 inference on CPU and GPU."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=64,
        help="Number of test images to benchmark (default: 64).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of timed passes per batch size (default: 3).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup passes before timing (default: 1).",
    )
    args = parser.parse_args()

    if args.samples < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("Samples and repeats must be positive; warmup cannot be negative.")

    print("=" * 65)
    print("PARALLEL COMPUTING PERFORMANCE EXPERIMENT")
    print("=" * 65)
    print(f"Checkpoint: {MODEL_PATH}")
    print(f"Test images: {args.samples}")
    print(f"Repeats: {args.repeats}")
    print(f"Batch sizes: {BATCH_SIZES}")

    if torch.cuda.is_available():
        print(f"CUDA GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA GPU not detected. Only CPU measurements will run.")

    print("\nLoading and preprocessing test images...")
    images = load_benchmark_images(args.samples)
    print(f"Prepared tensor shape: {tuple(images.shape)}")

    devices = [torch.device("cpu")]

    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    all_results = []

    for device in devices:
        print(f"\nLoading model on {device.type.upper()}...")
        model = load_trained_model(device)

        for batch_size in BATCH_SIZES:
            print(
                f"Benchmarking {device.type.upper()} | "
                f"batch size {batch_size} ..."
            )

            result = benchmark_model(
                model=model,
                images=images,
                device=device,
                batch_size=batch_size,
                repeats=args.repeats,
                warmup=args.warmup,
            )

            all_results.append(result)

            print(
                f"  Throughput: "
                f"{result['throughput_images_per_second']:.2f} images/sec | "
                f"Latency: {result['avg_latency_ms_per_image']:.2f} ms/image | "
                f"Peak process RAM: {result['peak_cpu_ram_mb']:.2f} MB"
            )

        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    save_results(all_results)

    print("\nFINAL RESULTS")
    print("-" * 65)
    print(
        f"{'Device':<8} {'Batch':>7} {'Latency ms/img':>17} "
        f"{'Images/sec':>13} {'Peak RAM MB':>13} {'GPU speedup':>13}"
    )

    for row in all_results:
        speedup = row["gpu_speedup_vs_cpu"]
        speedup_text = f"{speedup:.2f}x" if speedup is not None else "-"

        print(
            f"{row['device']:<8} "
            f"{row['batch_size']:>7} "
            f"{row['avg_latency_ms_per_image']:>17.2f} "
            f"{row['throughput_images_per_second']:>13.2f} "
            f"{row['peak_cpu_ram_mb']:>13.2f} "
            f"{speedup_text:>13}"
        )

    print("\nExperiment complete.")


if __name__ == "__main__":
    main()
