import cv2
import numpy as np
import torch
from PIL import Image

from app.config import CLASS_NAMES, EXPLAINABILITY_DIR
from app.services.model_service import get_model_service
from app.services.explanation_store import save_explanation


class GradCAMService:
    """
    Generates Grad-CAM visualizations for the trained ResNet-18 model.
    """

    def __init__(self) -> None:
        self.model_service = get_model_service()
        self.model = self.model_service.model
        self.device = self.model_service.device
        self.transform = self.model_service.transform

        self.activations = None
        self.gradients = None

        self.target_layer = self.model.model.layer4[-1]

        self.forward_handle = self.target_layer.register_forward_hook(
            self._forward_hook
        )

        self.backward_handle = self.target_layer.register_full_backward_hook(
            self._backward_hook
        )

        EXPLAINABILITY_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(
        self,
        image: Image.Image,
        output_name: str,
    ) -> tuple[str, str]:
        """
        Generate a Grad-CAM visualization.

        Returns:
            output file path,
            predicted class.
        """

        image = image.convert("RGB")

        input_tensor = self.transform(image)
        input_tensor = input_tensor.unsqueeze(0)
        input_tensor = input_tensor.to(self.device)

        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)

        predicted_index = int(
            torch.argmax(logits, dim=1).item()
        )

        predicted_class = CLASS_NAMES[predicted_index]

        score = logits[0, predicted_index]

        score.backward()

        if self.activations is None:
            raise RuntimeError(
                "Grad-CAM activations were not captured."
            )

        if self.gradients is None:
            raise RuntimeError(
                "Grad-CAM gradients were not captured."
            )

        activations = self.activations[0]
        gradients = self.gradients[0]

        weights = gradients.mean(
            dim=(1, 2),
            keepdim=True,
        )

        cam = (
            weights * activations
        ).sum(dim=0)

        cam = torch.relu(cam)

        cam -= cam.min()

        cam_max = cam.max()

        if cam_max > 0:
            cam /= cam_max

        cam = cam.cpu().numpy()

        original = np.array(image)

        height, width = original.shape[:2]

        cam = cv2.resize(
            cam,
            (width, height),
        )

        heatmap = np.uint8(
            255 * cam
        )

        heatmap_color = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET,
        )

        original_bgr = cv2.cvtColor(
            original,
            cv2.COLOR_RGB2BGR,
        )

        overlay = cv2.addWeighted(
            original_bgr,
            0.55,
            heatmap_color,
            0.45,
            0,
        )

        return save_explanation(output_name, original_bgr, overlay), predicted_class

    def close(self) -> None:
        """
        Remove registered PyTorch hooks.
        """

        self.forward_handle.remove()
        self.backward_handle.remove()


_gradcam_service: GradCAMService | None = None


def get_gradcam_service() -> GradCAMService:
    """
    Return a lazily initialized singleton Grad-CAM service.
    """

    global _gradcam_service

    if _gradcam_service is None:
        _gradcam_service = GradCAMService()

    return _gradcam_service
