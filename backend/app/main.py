import asyncio
import os
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI

from app.routes.hardware import router as hardware_router
from app.routes.research import router as research_router
from app.services import benchmark_jobs
from app.services.explanation_store import expire_explanations
from fastapi.middleware.cors import CORSMiddleware

from app.config import ensure_directories
from app.routes import (
    explainability_router,
    health_router,
    prediction_router,
    performance_router,
    live_benchmark_router,
)

async def sweep_explanations():
    while True:
        await asyncio.to_thread(expire_explanations)
        await asyncio.sleep(3600)


@asynccontextmanager
async def lifespan(_app):
    ensure_directories()
    benchmark_jobs.recover_jobs()
    sweep = asyncio.create_task(sweep_explanations())
    try:
        yield
    finally:
        benchmark_jobs.shutdown()
        sweep.cancel()
        with suppress(asyncio.CancelledError):
            await sweep


app = FastAPI(
    lifespan=lifespan,
    title="Skin Lesion AI",
    description="AI-assisted skin lesion classification and Grad-CAM explainability system.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[item.strip() for item in os.getenv(
        "SKIN_CORS_ORIGINS",
        ",".join(f"http://{host}:{port}" for host in ("localhost", "127.0.0.1") for port in range(5173, 5176)),
    ).split(",") if item.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(prediction_router)
app.include_router(performance_router)
app.include_router(explainability_router)
app.include_router(live_benchmark_router)
app.include_router(hardware_router)
app.include_router(research_router)


@app.get("/")
def root():
    return {
        "name": "Skin Lesion AI",
        "status": "running",
        "message": "Skin Lesion AI backend is running successfully.",
    }
