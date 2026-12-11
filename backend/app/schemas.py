
from typing import Any, Dict, Literal

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    image_quality: dict[str, Any] | None = None

    predicted_class: str = Field(
        ...,
        description="Predicted HAM10000 diagnostic class code.",
    )

    predicted_class_name: str = Field(
        ...,
        description="Human-readable name of the predicted class.",
    )

    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence for the predicted class.",
    )

    probabilities: Dict[str, float] = Field(
        ...,
        description="Probability for each HAM10000 class.",
    )

    gradcam_url: str | None = Field(
        default=None,
        description="URL of the generated Grad-CAM visualization.",
    )

    inference_time_ms: float | None = Field(
        default=None,
        ge=0.0,
        description="Actual model inference time in milliseconds.",
    )

    total_processing_time_ms: float | None = Field(
        default=None,
        ge=0.0,
        description="Total prediction and Grad-CAM processing time in milliseconds.",
    )

    warning: str = Field(
        default=(
            "This result is for educational and research purposes only "
            "and is not a medical diagnosis."
        ),
    )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str

class BenchmarkRequest(BaseModel):
    model_config = {"extra": "forbid"}

    device: Literal["cpu", "cuda"]
    model: Literal["baseline", "weighted", "resnet18"] = "resnet18"
    sample_count: int = Field(32, ge=1, le=256)
    batch_size: Literal[1, 2, 4, 8, 16, 32] = 8
    cpu_threads: int = Field(1, ge=1)
    warmups: int = Field(2, ge=0, le=10)
    repeats: int = Field(3, ge=1, le=30)
    profile: bool = False
    sample_energy: bool = False


class BenchmarkJobResponse(BaseModel):
    id: str
    state: Literal["running", "cancelling", "cancelled", "succeeded", "failed", "interrupted"]
    request: BenchmarkRequest
    timestamp: str
    source: str
    error: str | None = None
    result: dict[str, Any] | None = None
    reference: dict[str, Any] | None = None
    reference_id: str | None = None
    gpu_speedup: float | None = None

