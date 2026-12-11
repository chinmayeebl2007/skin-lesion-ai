from fastapi import APIRouter, HTTPException

from app.schemas import HealthResponse
from app.services.model_service import get_model_service


router = APIRouter(
    prefix="/api",
    tags=["Health"],
)


@router.get(
    "/health",
    response_model=HealthResponse,
)
async def health():
    """
    Check backend and model availability.
    """

    try:
        model_service = get_model_service()
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(503, "Backend is running, but the model is unavailable.") from exc

    return HealthResponse(
        status="ok",
        model_loaded=model_service.model is not None,
        device=str(model_service.device),
    )
