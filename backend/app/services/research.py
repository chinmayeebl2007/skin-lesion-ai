import csv
import io
import json

import cv2
import numpy as np
from PIL import Image

from app.config import ARTIFACTS_DIR
from app.routes.performance import _read_csv


def inspect_quality(image, confidence):
    sample = image.copy()
    sample.thumbnail((512, 512), Image.Resampling.BILINEAR)
    gray = cv2.cvtColor(np.asarray(sample), cv2.COLOR_RGB2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    overexposure = float(np.mean(gray >= 250) * 100)
    flags = {
        "resolution": min(image.size) < 224,
        "blur": blur_score < 65,
        "brightness": not 40 <= brightness <= 215,
        "contrast": contrast < 20,
        "overexposure": overexposure > 15,
        "confidence": confidence < 0.60,
    }
    return {"width": image.width, "height": image.height, "brightness": brightness,
            "contrast": contrast, "laplacian_variance": blur_score,
            "overexposed_percent": overexposure, "flags": flags}


def evaluation_reports():
    report_dir = ARTIFACTS_DIR / "reports"
    def read_json(name):
        path = report_dir / name
        return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}

    def read_csv(name):
        try:
            return _read_csv(name)
        except FileNotFoundError:
            return []

    reports = []
    for model, report, history, split in (
        ("Baseline CNN", "baseline_validation", "baseline_training_history.json", "validation"),
        ("Class-weighted CNN", "class_weighted_validation", "class_weighted_training_history.json", "validation"),
        ("ResNet-18", "resnet18_validation", "resnet18_transfer_training_history.json", "validation"),
        ("ResNet-18", "resnet18_test", None, "test"),
    ):
        summary = read_json(f"{report}_evaluation.json")
        reports.append({
            "model": model, "split": split,
            "metrics": {key: value for key, value in summary.items() if key in (
                "accuracy", "macro_precision", "macro_recall_sensitivity", "macro_f1", "weighted_f1",
                "weighted_precision", "weighted_recall", "num_test_images", "num_validation_images",
            )},
            "per_class": read_csv(f"{report}_per_class_metrics.csv"),
            "confusion_matrix": read_csv(f"{report}_confusion_matrix.csv"),
            "history": {key: series for key, series in read_json(history).items()
                        if key in ("train_loss", "validation_loss", "train_accuracy", "validation_accuracy",
                                   "train_macro_f1", "validation_macro_f1")} if history else {},
        })
    return {
        "evaluations": reports, "validation_comparison": read_csv("model_comparison_overall.csv"),
        "distribution": read_csv("class_distribution.csv"), "splits": read_csv("split_summary.csv"),
    }


def csv_cell(value):
    if isinstance(value, str) and (value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@"))):
        return "'" + value
    return value


def export_records(records):
    columns = (
        "id", "timestamp_utc", "state", "source", "model", "device", "cpu_threads", "batch_size",
        "images_per_repeat", "warmups", "repeats", "total_seconds", "latency_ms_per_image",
        "throughput_images_per_second", "peak_process_ram_mib", "peak_gpu_allocated_mib",
        "peak_gpu_reserved_mib", "gpu_speedup", "reference_id", "energy_joules", "mean_board_watts",
        "cpu_model", "gpu_name", "os", "torch", "cuda_version", "checkpoint_sha256",
        "preprocessing", "precision", "scope", "profile_json", "repetition_seconds_json",
    )
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(columns)
    for job in records:
        request, result = job["request"], job.get("result") or {}
        hw = result.get("hardware") or {}
        energy = result.get("energy") or {}
        values = (
            job["id"], job["timestamp"], job["state"], job["source"], request["model"], request["device"],
            request["cpu_threads"], request["batch_size"], request["sample_count"], request["warmups"],
            request["repeats"], result.get("total_time_seconds"), result.get("avg_latency_ms_per_image"),
            result.get("throughput_images_per_second"), result.get("peak_cpu_ram_mb"),
            result.get("peak_gpu_memory_mb"), result.get("peak_gpu_reserved_mib"),
            job.get("gpu_speedup"), job.get("reference_id"), energy.get("joules"), energy.get("mean_watts"),
            (hw.get("cpu") or {}).get("model"), (hw.get("gpu") or {}).get("name"), hw.get("os"),
            hw.get("torch"), hw.get("cuda_version"), result.get("checkpoint_sha256"),
            result.get("preprocessing"), result.get("precision"), result.get("scope"),
            json.dumps(result["profile"]) if "profile" in result else None,
            json.dumps(result["repetition_seconds"]) if "repetition_seconds" in result else None,
        )
        writer.writerow(map(csv_cell, values))
    return output.getvalue()

