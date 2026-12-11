import os
import time

import pytest
import torch
from fastapi.testclient import TestClient

from app.main import app
from app.routes import live_benchmark
from app.services.benchmark_store import compatible

client = TestClient(app)
REQUEST = {"model": "resnet18", "sample_count": 1, "batch_size": 1, "warmups": 1, "repeats": 1, "cpu_threads": 1}


def wait_for_job(identifier):
    for _ in range(240):
        response = client.get(f"/api/performance/jobs/{identifier}")
        assert response.is_success
        job = response.json()
        if job["state"] not in ("running", "cancelling"):
            return job
        time.sleep(0.25)
    pytest.fail("Benchmark worker did not finish within 60 seconds")


def submit(device, **overrides):
    response = client.post("/api/performance/live-benchmark", json={**REQUEST, "device": device, **overrides})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def test_validation_and_cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(live_benchmark, "hardware_info", lambda: {
        "cuda_available": False, "cpu": {"thread_options": [1]},
    })
    assert client.post("/api/performance/live-benchmark", json={**REQUEST, "device": "cuda"}).status_code == 503
    assert client.post("/api/performance/live-benchmark", json={**REQUEST, "device": "cpu", "batch_size": 3}).status_code == 422
    job = wait_for_job(submit("cpu"))
    assert job["state"] == "succeeded", job
    assert job["reference"] is None
    assert job["result"]["cpu_threads"] == 1
    assert job["result"]["hardware"]["cuda_available"] is False
    assert job["result"]["total_images_processed"] == 1
    print("CPU-only:", job["result"]["total_time_seconds"], job["result"]["throughput_images_per_second"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No usable physical CUDA GPU")
def test_physical_cuda():
    job = wait_for_job(submit("cuda"))
    assert job["state"] == "succeeded", job
    assert job["result"]["device"] == "cuda"
    assert job["result"]["peak_gpu_memory_mb"] > 0
    assert job["result"]["tf32_matmul"] is False
    print("CUDA:", job["result"]["total_time_seconds"], job["result"]["throughput_images_per_second"])


def test_cancel():
    identifier = submit("cpu", repeats=4)
    response = client.post(f"/api/performance/jobs/{identifier}/cancel")
    assert response.is_success
    assert wait_for_job(identifier)["state"] == "cancelled"


def test_reference_provenance():
    hardware = {
        **dict.fromkeys(("os", "python", "torch", "cuda_version", "cudnn"), "host"),
        "cpu": dict.fromkeys(("model", "architecture", "physical_cores", "logical_cores"), "host"),
        "ram": {"total_bytes": 42},
    }
    result = {
        **dict.fromkeys(("checkpoint_sha256", "sample_ids", "preprocessing", "precision", "scope",
                        "tf32_matmul", "tf32_cudnn", "cudnn_benchmark"), "matching"),
        "hardware": hardware,
    }
    cpu = {"request": {**REQUEST, "device": "cpu"}, "result": result}
    gpu = {"request": {**REQUEST, "device": "cuda"}, "result": result.copy()}
    assert compatible(cpu, gpu)
    gpu["result"]["prediction_overlap"] = True
    assert not compatible(cpu, gpu)
    gpu["result"]["prediction_overlap"] = False
    gpu["result"]["sample_ids"] = ["other"]
    assert not compatible(cpu, gpu)

