from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import MAX_UPLOAD_SIZE_BYTES

FORMATS = {"JPEG": {"image/jpeg", "image/jpg"}, "PNG": {"image/png"}, "WEBP": {"image/webp"}}


def validate_image(contents: bytes, content_type: str | None) -> Image.Image:
    if not contents:
        raise ValueError("The uploaded file is empty.")
    if len(contents) > MAX_UPLOAD_SIZE_BYTES:
        raise ValueError("Maximum upload size is 10 MiB.")
    mime = (content_type or "").split(";", 1)[0].strip().lower()
    try:
        with Image.open(BytesIO(contents)) as image:
            if mime not in FORMATS.get(image.format, set()):
                raise ValueError("Use JPEG, PNG or WebP with a matching content type.")
            if min(image.size) < 1 or max(image.size) > 8192 or image.width * image.height > 20_000_000:
                raise ValueError("Image dimensions exceed the allowed size.")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Animated images are unsupported.")
            image.verify()
        with Image.open(BytesIO(contents)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc

