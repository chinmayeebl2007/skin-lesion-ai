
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
MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "resnet18_transfer_best.pth"
)
REPORT_DIR = PROJECT_ROOT / "artifacts" / "reports"
PLOT_DIR = PROJECT_ROOT / "artifacts" / "plots"

NUM_CLASSES = 7
SAMPLE_COUNT = 256
BATCH_SIZES = [1, 8, 16, 32]
REPEATS = 3
WARMUP = 1


def load_model(device):
    """Load the existing trained ResNet-18 checkpoint."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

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


def load_test_images():
    """Load and preprocess the same fixed test-image sample."""
    dataframe = load_split_dataframe("test")

    if SAMPLE_COUNT > len(dataframe):
        raise ValueError(
            f"Requested {SAMPLE_COUNT} images, but only "
            f"{len(dataframe)} test images are available."
        )

    dataframe = dataframe.head(SAMPLE_COUNT).reset_index(drop=True)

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
    """Wait for GPU operations to finish before timing."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_configuration(
    model,
    images,
    device,
    batch_size,
    repeats=REPEATS,
    warmup=WARMUP,
):
    """Measure throughput, latency and process RAM."""
    number_of_images = len(images)
    effective_batch_size = min(batch_size, number_of_images)

    warmup_batch = images[:effective_batch_size].to(device)

    with torch.inference_mode():
        for _ in range(warmup):
            model(warmup_batch)

    synchronize(device)

    elapsed_total = 0.0

    memory_monitor = ProcessMemoryMonitor().start()

    try:
        with torch.inference_mode():
            for _ in range(repeats):
                start_time = time.perf_counter()

                for start_index in range(
                    0, number_of_images, effective_batch_size
                ):
                    end_index = min(
                        start_index + effective_batch_size,
                        number_of_images,
                    )

                    batch = images[start_index:end_index].to(device)
                    model(batch)

                synchronize(device)
                elapsed_total += time.perf_counter() - start_time

    finally:
        memory_metrics = memory_monitor.stop()

    total_processed = number_of_images * repeats

    return {
        "total_time_seconds": round(elapsed_total, 4),
        "avg_latency_ms_per_image": round(
            elapsed_total * 1000 / total_processed, 4
        ),
        "throughput_images_per_second": round(
            total_processed / elapsed_total, 4
        ),
        **memory_metrics,
    }


def save_results(results, thread_counts, original_threads):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # Compare CPU thread counts with the one-thread CPU baseline.
    single_thread_results = {
        row["batch_size"]: row
        for row in results
        if row["device"] == "cpu" and row["cpu_threads"] == 1
    }

    for row in results:
        if row["device"] == "cpu":
            baseline = single_thread_results.get(row["batch_size"])

            row["cpu_speedup_vs_1_thread"] = (
                round(
                    row["throughput_images_per_second"]
                    / baseline["throughput_images_per_second"],
                    3,
                )
                if baseline
                else None
            )
        else:
            row["cpu_speedup_vs_1_thread"] = None

    # Compare GPU with CPU at the same batch size and original thread count.
    cpu_reference = {
        row["batch_size"]: row
        for row in results
        if row["device"] == "cpu"
        and row["cpu_threads"] == original_threads
    }

    for row in results:
        if row["device"] == "cuda":
            cpu_row = cpu_reference.get(row["batch_size"])
            row["gpu_speedup_vs_default_cpu"] = (
                round(
                    row["throughput_images_per_second"]
                    / cpu_row["throughput_images_per_second"],
                    3,
                )
                if cpu_row
                else None
            )
        else:
            row["gpu_speedup_vs_default_cpu"] = None

    csv_path = REPORT_DIR / "cpu_thread_scaling_benchmark.csv"
    json_path = REPORT_DIR / "cpu_thread_scaling_benchmark.json"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "experiment": "CPU thread-count scaling vs GPU inference",
        "checkpoint": str(MODEL_PATH),
        "sample_count": SAMPLE_COUNT,
        "batch_sizes": BATCH_SIZES,
        "cpu_thread_counts": thread_counts,
        "original_torch_cpu_thread_count": original_threads,
        "repeats": REPEATS,
        "warmup": WARMUP,
        "measurement_scope": (
            "Inference timing includes device transfer where applicable. "
            "Image loading and preprocessing are performed before timing. "
            "CPU thread count is varied using torch.set_num_threads(). "
            "GPU results are reference measurements, not multi-GPU scaling. "
            "CPU process RAM is measured using sampled process RSS during "
            "inference. It includes the Python process and is not total "
            "system RAM. GPU VRAM is not measured by this RAM metric."
        ),
        "results": results,
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    # Plot 1: CPU throughput as the number of CPU threads changes.
    plt.figure(figsize=(10, 6))

    for batch_size in BATCH_SIZES:
        rows = sorted(
            [
                row for row in results
                if row["device"] == "cpu"
                and row["batch_size"] == batch_size
            ],
            key=lambda row: row["cpu_threads"],
        )

        plt.plot(
            [row["cpu_threads"] for row in rows],
            [row["throughput_images_per_second"] for row in rows],
            marker="o",
            label=f"Batch {batch_size}",
        )

    plt.xlabel("PyTorch CPU thread count")
    plt.ylabel("Throughput (images/second)")
    plt.title("CPU Thread-Count Scaling for ResNet-18")
    plt.xticks(thread_counts)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        PLOT_DIR / "cpu_thread_scaling_throughput.png",
        dpi=160,
    )
    plt.close()

    # Plot 2: CPU thread scaling compared with GPU reference throughput.
    for batch_size in BATCH_SIZES:
        cpu_rows = sorted(
            [
                row for row in results
                if row["device"] == "cpu"
                and row["batch_size"] == batch_size
            ],
            key=lambda row: row["cpu_threads"],
        )

        gpu_rows = [
            row for row in results
            if row["device"] == "cuda"
            and row["batch_size"] == batch_size
        ]

        plt.figure(figsize=(9, 5))

        plt.plot(
            [row["cpu_threads"] for row in cpu_rows],
            [row["throughput_images_per_second"] for row in cpu_rows],
            marker="o",
            label="CPU",
        )

        if gpu_rows:
            gpu_throughput = gpu_rows[0]["throughput_images_per_second"]
            plt.axhline(
                y=gpu_throughput,
                linestyle="--",
                label=f"GPU reference ({gpu_throughput:.1f} images/sec)",
            )

        plt.xlabel("PyTorch CPU thread count")
        plt.ylabel("Throughput (images/second)")
        plt.title(
            f"CPU Thread Scaling vs GPU Reference — Batch {batch_size}"
        )
        plt.xticks(thread_counts)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            PLOT_DIR / f"cpu_threads_vs_gpu_batch_{batch_size}.png",
            dpi=160,
        )
        plt.close()

    print("\nSaved results:")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    print(
        "CPU scaling plot: "
        f"{PLOT_DIR / 'cpu_thread_scaling_throughput.png'}"
    )
    print("CPU-vs-GPU plots saved in:", PLOT_DIR)


def main():
    print("=" * 72)
    print("CPU THREAD-COUNT SCALING VS GPU")
    print("=" * 72)
    print(f"Checkpoint: {MODEL_PATH}")
    print(f"Images: {SAMPLE_COUNT}")
    print(f"Batch sizes: {BATCH_SIZES}")
    print(f"Timed repetitions: {REPEATS}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    # Capture the current default before changing the CPU thread count.
    original_threads = torch.get_num_threads()
    maximum_threads = max(1, original_threads)

    thread_counts = sorted(
        {
            count
            for count in [1, 2, 4, 8, maximum_threads]
            if count <= maximum_threads
        }
    )

    print(f"Original PyTorch CPU thread count: {original_threads}")
    print(f"Thread counts to test: {thread_counts}")

    print("\nLoading and preprocessing test images...")
    images = load_test_images()
    print(f"Prepared image tensor: {tuple(images.shape)}")

    results = []

    # CPU experiments: same model, images and batch sizes;
    # only PyTorch's CPU intra-op thread count changes.
    cpu_model = load_model(torch.device("cpu"))

    for thread_count in thread_counts:
        torch.set_num_threads(thread_count)
        print(f"\nCPU thread count: {thread_count}")

        for batch_size in BATCH_SIZES:
            print(f"  Batch size {batch_size}...")

            measurement = benchmark_configuration(
                model=cpu_model,
                images=images,
                device=torch.device("cpu"),
                batch_size=batch_size,
            )

            row = {
                "device": "cpu",
                "device_name": "CPU",
                "cpu_threads": thread_count,
                "batch_size": batch_size,
                "sample_count": SAMPLE_COUNT,
                "repeats": REPEATS,
                **measurement,
            }
            results.append(row)

            print(
                f"    {measurement['throughput_images_per_second']:.2f} "
                f"images/sec | "
                f"{measurement['avg_latency_ms_per_image']:.2f} ms/image "
                f"| Peak CPU process RAM: "
                f"{measurement['peak_cpu_ram_mb']:.2f} MB"
            )

    del cpu_model

    # GPU reference: thread count does not define GPU parallelism.
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"\nGPU reference: {torch.cuda.get_device_name(0)}")

        gpu_model = load_model(device)

        for batch_size in BATCH_SIZES:
            print(f"  GPU batch size {batch_size}...")

            measurement = benchmark_configuration(
                model=gpu_model,
                images=images,
                device=device,
                batch_size=batch_size,
            )

            row = {
                "device": "cuda",
                "device_name": torch.cuda.get_device_name(device),
                "cpu_threads": None,
                "batch_size": batch_size,
                "sample_count": SAMPLE_COUNT,
                "repeats": REPEATS,
                **measurement,
            }
            results.append(row)

            print(
                f"    {measurement['throughput_images_per_second']:.2f} "
                f"images/sec | "
                f"{measurement['avg_latency_ms_per_image']:.2f} ms/image "
                f"| Peak CPU process RAM: "
                f"{measurement['peak_cpu_ram_mb']:.2f} MB"
            )

        del gpu_model
        torch.cuda.empty_cache()
    else:
        print("\nCUDA is not available. GPU reference will be skipped.")

    # Restore the original CPU thread setting.
    torch.set_num_threads(original_threads)

    save_results(results, thread_counts, original_threads)

    print("\nFINAL SUMMARY")
    print("-" * 112)
    print(
        f"{'Device':<8} {'Threads':>8} {'Batch':>7} "
        f"{'Images/sec':>13} {'Latency ms':>12} "
        f"{'Peak RAM MB':>12} {'CPU speedup':>12} {'GPU speedup':>12}"
    )

    for row in results:
        cpu_speedup = row["cpu_speedup_vs_1_thread"]
        gpu_speedup = row["gpu_speedup_vs_default_cpu"]

        cpu_text = (
            f"{cpu_speedup:.2f}x"
            if cpu_speedup is not None else "-"
        )
        gpu_text = (
            f"{gpu_speedup:.2f}x"
            if gpu_speedup is not None else "-"
        )
        threads_text = (
            str(row["cpu_threads"])
            if row["cpu_threads"] is not None else "-"
        )

        print(
            f"{row['device']:<8} "
            f"{threads_text:>8} "
            f"{row['batch_size']:>7} "
            f"{row['throughput_images_per_second']:>13.2f} "
            f"{row['avg_latency_ms_per_image']:>12.2f} "
            f"{row['peak_cpu_ram_mb']:>12.2f} "
            f"{cpu_text:>12} "
            f"{gpu_text:>12}"
        )

    print("\nCPU thread-scaling experiment complete.")


if __name__ == "__main__":
    main()
