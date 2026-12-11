from fastapi import APIRouter, HTTPException

from app.schemas import BenchmarkRequest, BenchmarkJobResponse
from app.services import benchmark_jobs, benchmark_store
from ml.benchmarking.hardware import hardware_info
from ml.models.checkpoints import MODEL_DIR, MODEL_FILES

router = APIRouter(prefix="/api/performance", tags=["Live Benchmark"])


@router.post("/live-benchmark", status_code=202, response_model=BenchmarkJobResponse)
def start_benchmark(request: BenchmarkRequest):
    hardware = hardware_info()
    if request.cpu_threads not in hardware["cpu"]["thread_options"]:
        raise HTTPException(422, "Unsupported CPU thread configuration.")
    if request.device == "cuda" and not hardware["cuda_available"]:
        raise HTTPException(503, "CUDA is unavailable.")
    if not (MODEL_DIR / MODEL_FILES[request.model]).is_file():
        raise HTTPException(404, "Selected checkpoint is missing.")
    try:
        return benchmark_jobs.start(request.model_dump())
    except benchmark_jobs.BusyError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/jobs/{job_id}", response_model=BenchmarkJobResponse)
def benchmark_status(job_id: str):
    benchmark_jobs.recover_jobs()
    job = benchmark_store.get(job_id)
    if job is None:
        raise HTTPException(404, "Benchmark job not found.")
    return job


@router.post("/jobs/{job_id}/cancel", response_model=BenchmarkJobResponse)
def cancel_benchmark(job_id: str):
    job = benchmark_jobs.cancel(job_id)
    if job is None:
        raise HTTPException(404, "Benchmark job not found.")
    return job

