from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from app.config import CLASS_NAMES
from ml.models.checkpoints import load_model
from ml.models.resnet18_transfer import ResNet18Transfer
from ml.preprocessing.transforms import get_validation_transforms


class ModelService:
    """
    Handles loading the trained ResNet-18 model and running inference.
    """

    def __init__(self) -> None:
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = self._load_model()
        self.transform = get_validation_transforms()

    def _load_model(self) -> ResNet18Transfer:
        """
        Load the final trained ResNet-18 checkpoint.
        """

        return load_model("resnet18", self.device)

    def predict(
        self,
        image: Image.Image,
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Run classification inference.

        Returns:
            predicted class,
            confidence,
            probabilities for all classes.
        """

        image = image.convert("RGB")

        tensor = self.transform(image)
        tensor = tensor.unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)

            probabilities = F.softmax(
                logits,
                dim=1,
            )[0]

        predicted_index = int(
            torch.argmax(probabilities).item()
        )

        predicted_class = CLASS_NAMES[predicted_index]

        confidence = float(
            probabilities[predicted_index].item()
        )

        probability_dict = {
            class_name: float(
                probabilities[index].item()
            )
            for index, class_name in enumerate(CLASS_NAMES)
        }

        return (
            predicted_class,
            confidence,
            probability_dict,
        )


_model_service: ModelService | None = None


def get_model_service() -> ModelService:
    """
    Return a lazily initialized singleton model service.
    """

    global _model_service

    if _model_service is None:
        _model_service = ModelService()

    return _model_service
