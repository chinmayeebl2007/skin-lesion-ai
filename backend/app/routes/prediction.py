
import time
from uuid import uuid4

import torch
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas import PredictionResponse
from app.services.gradcam_service import get_gradcam_service
from app.services.model_service import get_model_service
from app.utils.image_utils import validate_image
from app.config import MAX_UPLOAD_SIZE_BYTES, CLASS_DISPLAY_NAMES
from app.services.benchmark_store import prediction_activity
from app.services.research import inspect_quality


router = APIRouter(
    prefix="/api",
    tags=["Prediction"],
)


@router.post(
    "/predict",
    response_model=PredictionResponse,
)
async def predict(
    file: UploadFile = File(...),
):
    """
    Classify an uploaded skin-lesion image and
    generate a Grad-CAM visualization.

    Measures actual inference and total processing time.
    """

    try:
        contents = bytearray()
        while chunk := await file.read(64 * 1024):
            contents.extend(chunk)
            if len(contents) > MAX_UPLOAD_SIZE_BYTES:
                raise HTTPException(413, "Maximum upload size is 10 MiB.")

        image = validate_image(
            contents=contents,
            content_type=file.content_type,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    try:
        prediction_activity()
        model_service = get_model_service()

        device = model_service.device

        # Synchronize GPU before starting the timer.
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        total_start = time.perf_counter()

        # Measure actual model prediction time.
        inference_start = time.perf_counter()

        (
            predicted_class,
            confidence,
            probabilities,
        ) = model_service.predict(image)

        # Wait for GPU operations to finish.
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        inference_time_ms = (
            time.perf_counter() - inference_start
        ) * 1000

        unique_id = uuid4().hex

        output_name = unique_id

        gradcam_service = get_gradcam_service()

        (
            gradcam_path,
            gradcam_class,
        ) = gradcam_service.generate(
            image=image,
            output_name=output_name,
        )

        # Check prediction and Grad-CAM consistency.
        if gradcam_class != predicted_class:
            raise RuntimeError(
                "Prediction and Grad-CAM class mismatch."
            )

        # Synchronize before recording total processing time.
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        total_processing_time_ms = (
            time.perf_counter() - total_start
        ) * 1000

        gradcam_filename = gradcam_path
        prediction_activity()

        return PredictionResponse(
            predicted_class=predicted_class,
            predicted_class_name=CLASS_DISPLAY_NAMES[predicted_class],
            confidence=confidence,
            image_quality=inspect_quality(image, confidence),
            probabilities=probabilities,
            gradcam_url=(
                f"/api/explainability/{gradcam_filename}"
            ),
            inference_time_ms=round(
                inference_time_ms,
                2,
            ),
            total_processing_time_ms=round(
                total_processing_time_ms,
                2,
            ),
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction or explanation generation failed.",
        ) from exc
