import csv
import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.routes.research import compare_scores
from app.services.research import export_records, inspect_quality
from ml.benchmarking.analysis import variability
from ml.benchmarking.telemetry import integrate_power


def test_variability_and_energy_boundaries():
    assert variability([1])["variance_seconds_squared"] is None
    assert variability([1, 2, 3])["variance_seconds_squared"] == pytest.approx(1)
    assert integrate_power([(i, 10) for i in range(5)], [(0.5, 3.5)])["joules"] == pytest.approx(30)
    assert integrate_power([(0, 10), (1, 10)], [(0.2, 0.8)]) is None


def test_quality_and_probability_comparison():
    quality = inspect_quality(Image.new("RGB", (120, 120), "white"), 0.4)
    assert all(quality["flags"][key] for key in ("resolution", "blur", "overexposure", "confidence"))
    scores = torch.tensor([0.50, 0.2, 0.1, 0.06, 0.06, 0.06, 0.02])
    match = compare_scores(scores, scores)
    assert match["top1_agrees"] and match["top3_set_agrees"] and match["within_tolerance"]
    assert match["max_absolute_difference"] == 0


def test_research_reports_history_and_csv():
    client = TestClient(app)
    data = client.get("/api/research/evaluation")
    assert data.status_code == 200
    assert [item["split"] for item in data.json()["evaluations"]] == ["validation"] * 3 + ["test"]
    assert len(data.json()["evaluations"][-1]["confusion_matrix"]) == 7
    assert client.get("/api/research/history").json() == []
    export = client.get("/api/research/history.csv")
    assert export.is_success and "attachment" in export.headers["content-disposition"]
    record = {"id": "123", "timestamp": "2026-12-11", "state": "succeeded", "source": "live",
              "request": {"model": "resnet18", "device": "cpu", "cpu_threads": 1, "batch_size": 1,
                          "sample_count": 1, "warmups": 1, "repeats": 1},
              "result": {"hardware": {"cpu": {"model": " =1+1"}}}}
    assert list(csv.DictReader(io.StringIO(export_records([record]))))[0]["cpu_model"] == "' =1+1"

