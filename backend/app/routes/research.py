import json
from typing import Annotated

import torch
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from app.config import CLASS_NAMES, MAX_UPLOAD_SIZE_BYTES
from app.schemas import BenchmarkJobResponse
from app.services import benchmark_store
from app.services.research import evaluation_reports, export_records
from app.utils.image_utils import validate_image
from ml.benchmarking.telemetry import SystemMonitor
from ml.models.checkpoints import load_model
from ml.preprocessing.transforms import get_test_transforms

router = APIRouter(prefix="/api/research", tags=["Research"])
monitor = SystemMonitor()
TOLERANCE = 1e-4


@router.get("/telemetry")
def telemetry():
    return monitor.read()


@router.get("/evaluation")
def evaluation():
    return evaluation_reports()


def read_history(limit, offset=0):
    with benchmark_store.database() as connection:
        rows = connection.execute(
            "SELECT payload FROM jobs ORDER BY rowid DESC LIMIT ? OFFSET ?", (limit, offset)
        )
        return [json.loads(row["payload"]) for row in rows]


@router.get("/history", response_model=list[BenchmarkJobResponse])
def history(limit: Annotated[int, Query(ge=1, le=200)] = 100, offset: Annotated[int, Query(ge=0)] = 0):
    return read_history(limit, offset)


@router.get("/history.csv")
def history_csv(limit: Annotated[int, Query(ge=1, le=1000)] = 200, job_id: str | None = None):
    if job_id is None:
        records = read_history(limit)
    else:
        job = benchmark_store.get(job_id)
        if job is None:
            raise HTTPException(404, "Benchmark job not found.")
        records = [job]
    return Response(
        export_records(records), media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="skin-lesion-ai-benchmarks.csv"'},
    )


def compare_scores(cpu, gpu):
    differences = (cpu - gpu).abs()
    cpu_top, gpu_top = cpu.argsort(descending=True), gpu.argsort(descending=True)
    top1 = int(cpu_top[0]) == int(gpu_top[0])
    top3 = set(cpu_top[:3].tolist()) == set(gpu_top[:3].tolist())
    maximum = float(differences.max())
    near_tie = any(
        float(scores[order[rank]] - scores[order[rank + 1]]) <= TOLERANCE
        for scores, order in ((cpu, cpu_top), (gpu, gpu_top)) for rank in (0, 2)
    )
    return {
        "cpu_top3": [CLASS_NAMES[index] for index in cpu_top[:3]],
        "gpu_top3": [CLASS_NAMES[index] for index in gpu_top[:3]],
        "top1_agrees": top1, "top3_set_agrees": top3,
        "max_absolute_difference": maximum, "within_tolerance": maximum <= TOLERANCE,
        "near_tie": near_tie,
        "probabilities": [{"class": label, "cpu": float(cpu[i]), "gpu": float(gpu[i]),
                           "absolute_difference": float(differences[i])}
                          for i, label in enumerate(CLASS_NAMES)],
    }


@router.post("/consistency")
async def consistency(files: Annotated[list[UploadFile], File()]):
    if not 1 <= len(files) <= 4:
        raise HTTPException(422, "Select one to four images.")
    if not torch.cuda.is_available():
        raise HTTPException(503, "A usable CUDA device is required for comparison.")
    transform = get_test_transforms()
    tensors = []
    for file in files:
        contents = bytearray()
        while chunk := await file.read(64 * 1024):
            contents.extend(chunk)
            if len(contents) > MAX_UPLOAD_SIZE_BYTES:
                raise HTTPException(413, "Maximum size is 10 MiB per image.")
        try:
            tensors.append(transform(validate_image(contents, file.content_type)))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    batch = torch.stack(tensors)
    precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode():
            model = load_model("resnet18", torch.device("cpu"))
            cpu = model(batch).softmax(dim=1)
            gpu = model.to("cuda")(batch.to("cuda")).softmax(dim=1).cpu()
    except (OSError, RuntimeError) as exc:
        raise HTTPException(503, "The CPU/CUDA comparison could not complete.") from exc
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
    rows = [compare_scores(left, right) for left, right in zip(cpu, gpu)]
    return {"rows": rows, "count": len(rows), "precision": "FP32", "absolute_tolerance": TOLERANCE,
            "top1_count": sum(row["top1_agrees"] for row in rows),
            "top3_count": sum(row["top3_set_agrees"] for row in rows)}

