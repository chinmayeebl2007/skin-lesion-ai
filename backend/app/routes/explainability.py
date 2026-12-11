from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.services.explanation_store import explanation_path


router = APIRouter(
    prefix="/api",
    tags=["Explainability"],
)


@router.get(
    "/explainability/{filename}",
)
async def get_explainability_image(
    filename: str,
):
    """
    Return a generated Grad-CAM image.
    """

    file_path = explanation_path(filename)

    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Grad-CAM image not found.",
        )

    return FileResponse(
        path=file_path,
        media_type="image/jpeg",
    )
