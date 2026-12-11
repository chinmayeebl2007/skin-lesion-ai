from pathlib import Path

import torch

from ml.models.baseline_cnn import BaselineCNN
from ml.models.resnet18_transfer import ResNet18Transfer

MODEL_FILES = {
    "baseline": "baseline_cnn_best.pth",
    "weighted": "baseline_cnn_class_weighted_best.pth",
    "resnet18": "resnet18_transfer_best.pth",
}
MODEL_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "models"


def load_model(model_id, device):
    model = (
        ResNet18Transfer(weights=None)
        if model_id == "resnet18"
        else BaselineCNN()
    )
    checkpoint = torch.load(
        MODEL_DIR / MODEL_FILES[model_id], map_location="cpu", weights_only=True
    )
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()

