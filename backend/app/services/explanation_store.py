import json
import logging
import os
import re
import time
from pathlib import Path

import cv2

from app.config import EXPLAINABILITY_DIR

MANAGED = re.compile(r"[0-9a-f]{32}")
logger = logging.getLogger(__name__)


def save_explanation(run_id, original, overlay):
    if not MANAGED.fullmatch(run_id):
        raise ValueError("Invalid explanation ID")
    directory = EXPLAINABILITY_DIR / "managed"
    directory.mkdir(exist_ok=True, parents=True)
    entry = directory / run_id
    entry.mkdir()
    try:
        for name, image in (("original", original), ("gradcam", overlay)):
            if not cv2.imwrite(str(entry / f"{name}.jpg"), image):
                raise OSError("Unable to write explanation image")
        (entry / "manifest.json").write_text(json.dumps({"created": time.time()}), encoding="utf-8")
    except Exception:
        for name in ("original.jpg", "gradcam.jpg", "manifest.json"):
            (entry / name).unlink(missing_ok=True)
        entry.rmdir()
        raise
    return f"{run_id}_gradcam.jpg"


def explanation_path(filename):
    match = re.fullmatch(r"([0-9a-f]{32})_(original|gradcam)\.jpg", filename)
    if match:
        entry = EXPLAINABILITY_DIR / "managed" / match[1]
        candidate = entry / f"{match[2]}.jpg"
        if (entry / "manifest.json").is_file() and candidate.is_file():
            return candidate
    return EXPLAINABILITY_DIR / Path(filename).name


def expire_explanations():
    hours = float(os.getenv("SKIN_EXPLANATION_RETENTION_HOURS", "24"))
    if not hours > 0:
        return
    cutoff = time.time() - hours * 3600
    directory = EXPLAINABILITY_DIR / "managed"
    if not directory.is_dir():
        return
    for entry in directory.iterdir():
        if not MANAGED.fullmatch(entry.name) or not entry.is_dir() or entry.is_symlink():
            continue
        manifest = entry / "manifest.json"
        try:
            if manifest.is_symlink() or not manifest.is_file():
                continue
            if json.loads(manifest.read_text(encoding="utf-8"))["created"] > cutoff:
                continue
            names = {"original.jpg", "gradcam.jpg", "manifest.json"}
            if {path.name for path in entry.iterdir()} != names:
                continue
            for name in ("original.jpg", "gradcam.jpg", "manifest.json"):
                (entry / name).unlink(missing_ok=True)
            entry.rmdir()
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("Unable to expire managed explanation %s", entry.name)

