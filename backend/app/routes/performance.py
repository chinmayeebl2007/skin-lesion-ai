import csv
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from app.config import MODEL_PATH, PROJECT_ROOT
from ml.preprocessing.transforms import IMAGE_SIZE

router = APIRouter(prefix="/api", tags=["Performance"])


REPORT_DIR = PROJECT_ROOT / "artifacts" / "reports"


def _read_csv(filename: str) -> list[dict[str, Any]]:
    path = REPORT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Benchmark report not found: {filename}")

    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        for raw_row in csv.DictReader(file):
            row: dict[str, Any] = {}
            for key, value in raw_row.items():
                if value is None or value.strip() == "":
                    row[key] = None
                    continue
                try:
                    number = float(value)
                    row[key] = int(number) if number.is_integer() else number
                except ValueError:
                    row[key] = value
            rows.append(row)
    return rows


def _read_json(filename: str) -> dict[str, Any]:
    path = REPORT_DIR / filename
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


@router.get("/performance")
async def get_performance_data():
    """
    Return the saved CPU/GPU benchmark measurements.

    This endpoint reads the existing CSV/JSON reports on every request.
    Derived comparison values are calculated by the frontend from these
    measured values. No benchmark numbers are embedded in the UI.
    """
    try:
        inference_rows = _read_csv("parallel_inference_benchmark.csv")
        scalability_rows = _read_csv("parallel_scalability_benchmark.csv")
        thread_rows = _read_csv("cpu_thread_scaling_benchmark.csv")

        inference_meta = _read_json("parallel_inference_benchmark.json")
        scalability_meta = _read_json("parallel_scalability_benchmark.json")
        thread_meta = _read_json("cpu_thread_scaling_benchmark.json")

        checkpoint_size_mb = None
        if MODEL_PATH.exists():
            checkpoint_size_mb = round(MODEL_PATH.stat().st_size / (1024 * 1024), 2)

        return {
            "status": "ok",
            "source": "saved_benchmark_reports",
            "model": {
                "name": "ResNet-18",
                "checkpoint_size_mb": checkpoint_size_mb,
                "image_width": IMAGE_SIZE,
                "image_height": IMAGE_SIZE,
                "input_channels": 3,
            },
            "experiments": {
                "inference": {
                    "title": inference_meta.get("experiment", "CPU vs GPU inference"),
                    "measurement_scope": "Preprocessed tensor transfer where applicable and model forward. Image loading and preprocessing are outside timing.",
                    "rows": inference_rows,
                },
                "scalability": {
                    "title": scalability_meta.get("experiment", "Inference scalability and GPU memory"),
                    "measurement_scope": scalability_meta.get("measurement_scope", ""),
                    "sample_counts": scalability_meta.get("sample_counts", []),
                    "rows": scalability_rows,
                },
                "threads": {
                    "title": thread_meta.get("experiment", "CPU thread scaling vs GPU"),
                    "measurement_scope": thread_meta.get("measurement_scope", ""),
                    "cpu_thread_counts": thread_meta.get("cpu_thread_counts", []),
                    "original_cpu_threads": thread_meta.get("original_torch_cpu_thread_count"),
                    "sample_count": thread_meta.get("sample_count"),
                    "rows": thread_rows,
                },
            },
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (OSError, csv.Error, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to read benchmark reports: {exc}",
        ) from exc
