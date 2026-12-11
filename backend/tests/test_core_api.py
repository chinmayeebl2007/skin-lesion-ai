import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services import explanation_store
from app.utils.image_utils import validate_image

client = TestClient(app)


def png(width=224, height=224):
    contents = io.BytesIO()
    Image.new("RGB", (width, height), "orange").save(contents, "PNG")
    return contents.getvalue()


@pytest.mark.parametrize("contents,mime", [(b"bad", "image/png"), (png(), "image/jpeg"), (png(8193, 1), "image/png")])
def test_invalid_image(contents, mime):
    with pytest.raises(ValueError):
        validate_image(contents, mime)


def test_oversize_api():
    response = client.post("/api/predict", files={"file": ("large.png", b"x" * (10 * 2**20 + 1), "image/png")})
    assert response.status_code == 413


def test_saved_reports():
    response = client.get("/api/performance")
    assert response.is_success
    assert set(response.json()["experiments"]) == {"inference", "scalability", "threads"}
    assert "transfer" in response.json()["experiments"]["inference"]["measurement_scope"]


def test_prediction_and_managed_retention(tmp_path, monkeypatch):
    monkeypatch.setattr(explanation_store, "EXPLAINABILITY_DIR", tmp_path)
    legacy = tmp_path / "legacy.jpg"
    legacy.write_bytes(b"legacy")
    response = client.post("/api/predict", files={"file": ("sample.png", png(), "image/png")})
    assert response.is_success, response.text
    output = response.json()
    assert len(output["probabilities"]) == 7
    assert abs(sum(output["probabilities"].values()) - 1) < 1e-5
    assert output["predicted_class_name"] != output["predicted_class"]
    assert client.get(output["gradcam_url"]).headers["content-type"] == "image/jpeg"
    manifest, = tmp_path.glob("managed/*/manifest.json")
    manifest.write_text(json.dumps({"created": 0}), encoding="utf-8")
    explanation_store.expire_explanations()
    assert client.get(output["gradcam_url"]).status_code == 404
    assert legacy.read_bytes() == b"legacy"

