"""
Grad-CAM Explainability for ResNet-18

This module generates Grad-CAM heatmaps for the trained
ResNet-18 HAM10000 classification model.

The implementation:
- Uses the final convolutional layer of ResNet-18.
- Computes gradients for the predicted class.
- Generates a Grad-CAM activation map.
- Resizes the heatmap to the original image size.
- Produces an overlay visualization.

No model training is performed.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image

from ml.models.resnet18_transfer import (
    ResNet18Transfer,
)

from ml.preprocessing.transforms import (
    get_test_transforms,
)

from ml.datasets.ham10000_dataset import (
    CLASS_NAMES,
)


# ============================================================
# CONFIGURATION
# ============================================================

NUM_CLASSES = len(
    CLASS_NAMES
)

MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "artifacts"
    / "models"
    / "resnet18_transfer_best.pth"
)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# GRAD-CAM CLASS
# ============================================================

class GradCAM:

    def __init__(
        self,
        model,
        target_layer,
    ):

        self.model = model

        self.target_layer = (
            target_layer
        )

        self.activations = None

        self.gradients = None

        self.forward_handle = (
            self.target_layer.register_forward_hook(
                self._forward_hook
            )
        )

        self.backward_handle = (
            self.target_layer.register_full_backward_hook(
                self._backward_hook
            )
        )

    # ========================================================
    # FORWARD HOOK
    # ========================================================

    def _forward_hook(
        self,
        module,
        input_data,
        output,
    ):

        self.activations = (
            output.detach()
        )

    # ========================================================
    # BACKWARD HOOK
    # ========================================================

    def _backward_hook(
        self,
        module,
        grad_input,
        grad_output,
    ):

        self.gradients = (
            grad_output[0].detach()
        )

    # ========================================================
    # GENERATE CAM
    # ========================================================

    def generate(
        self,
        input_tensor,
        target_class=None,
    ):

        self.model.zero_grad()

        output = self.model(
            input_tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1,
        )

        predicted_class = int(
            torch.argmax(
                probabilities,
                dim=1,
            ).item()
        )

        if target_class is None:

            target_class = (
                predicted_class
            )

        target_score = output[
            0,
            target_class,
        ]

        target_score.backward()

        if (
            self.activations is None
            or self.gradients is None
        ):

            raise RuntimeError(
                "Grad-CAM hooks did not "
                "capture activations or gradients."
            )

        # ----------------------------------------------------
        # Global average pooling of gradients
        # ----------------------------------------------------

        weights = (
            self.gradients.mean(
                dim=(2, 3),
                keepdim=True,
            )
        )

        # ----------------------------------------------------
        # Weighted activation maps
        # ----------------------------------------------------

        cam = (
            weights
            * self.activations
        ).sum(
            dim=1,
            keepdim=True,
        )

        # ----------------------------------------------------
        # ReLU
        # ----------------------------------------------------

        cam = F.relu(
            cam
        )

        # ----------------------------------------------------
        # Resize to input resolution
        # ----------------------------------------------------

        cam = F.interpolate(
            cam,
            size=(
                input_tensor.shape[2],
                input_tensor.shape[3],
            ),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam.squeeze()

        cam = cam.cpu().numpy()

        # ----------------------------------------------------
        # Normalize
        # ----------------------------------------------------

        cam_min = cam.min()

        cam_max = cam.max()

        if (
            cam_max
            - cam_min
            > 1e-8
        ):

            cam = (
                cam
                - cam_min
            ) / (
                cam_max
                - cam_min
            )

        else:

            cam = np.zeros_like(
                cam
            )

        return (
            cam,
            predicted_class,
            probabilities[
                0
            ].detach().cpu().numpy(),
        )

    # ========================================================
    # REMOVE HOOKS
    # ========================================================

    def remove_hooks(self):

        self.forward_handle.remove()

        self.backward_handle.remove()


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model checkpoint not found:\n"
            f"{MODEL_PATH}"
        )

    model = ResNet18Transfer(
        num_classes=NUM_CLASSES
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
    )

    if (
        isinstance(
            checkpoint,
            dict,
        )
        and
        "model_state_dict"
        in checkpoint
    ):

        state_dict = (
            checkpoint[
                "model_state_dict"
            ]
        )

    else:

        state_dict = checkpoint

    model.load_state_dict(
        state_dict
    )

    model.to(
        DEVICE
    )

    model.eval()

    return model


# ============================================================
# PREPROCESS IMAGE
# ============================================================

def preprocess_image(
    image_path,
):

    image = Image.open(
        image_path
    ).convert(
        "RGB"
    )

    transform = (
        get_test_transforms()
    )

    tensor = transform(
        image
    )

    tensor = tensor.unsqueeze(
        0
    )

    tensor = tensor.to(
        DEVICE
    )

    return (
        image,
        tensor,
    )


# ============================================================
# CREATE HEATMAP
# ============================================================

def create_heatmap(
    cam,
):

    heatmap = np.uint8(
        255
        * cam
    )

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET,
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB,
    )

    return heatmap


# ============================================================
# CREATE OVERLAY
# ============================================================

def create_overlay(
    image,
    heatmap,
):

    original = np.array(
        image
    )

    original = cv2.resize(
        original,
        (
            heatmap.shape[1],
            heatmap.shape[0],
        ),
    )

    overlay = cv2.addWeighted(
        original,
        0.55,
        heatmap,
        0.45,
        0,
    )

    return overlay


# ============================================================
# SAVE VISUALIZATIONS
# ============================================================

def save_visualizations(
    image,
    cam,
    output_dir,
    image_name,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    heatmap = create_heatmap(
        cam
    )

    overlay = create_overlay(
        image,
        heatmap,
    )

    original = np.array(
        image
    )

    original = cv2.resize(
        original,
        (
            heatmap.shape[1],
            heatmap.shape[0],
        ),
    )

    original_path = (
        output_dir
        / f"{image_name}_original.jpg"
    )

    heatmap_path = (
        output_dir
        / f"{image_name}_heatmap.jpg"
    )

    overlay_path = (
        output_dir
        / f"{image_name}_gradcam.jpg"
    )

    Image.fromarray(
        original
    ).save(
        original_path
    )

    Image.fromarray(
        heatmap
    ).save(
        heatmap_path
    )

    Image.fromarray(
        overlay
    ).save(
        overlay_path
    )

    return (
        original_path,
        heatmap_path,
        overlay_path,
    )


# ============================================================
# PREDICT IMAGE
# ============================================================

def predict_image(
    image_path,
    output_dir,
):

    model = load_model()

    original_image, input_tensor = (
        preprocess_image(
            image_path
        )
    )

    # --------------------------------------------------------
    # ResNet-18 layer4 is the final convolutional block.
    # --------------------------------------------------------

    target_layer = (
        model.model.layer4[-1]
    )

    gradcam = GradCAM(
        model,
        target_layer,
    )

    try:

        (
            cam,
            predicted_class,
            probabilities,
        ) = gradcam.generate(
            input_tensor
        )

    finally:

        gradcam.remove_hooks()

    image_name = (
        Path(image_path).stem
    )

    paths = save_visualizations(
        original_image,
        cam,
        output_dir,
        image_name,
    )

    return {
        "image": str(
            image_path
        ),

        "predicted_class": (
            CLASS_NAMES[
                predicted_class
            ]
        ),

        "confidence": float(
            probabilities[
                predicted_class
            ]
        ),

        "probabilities": {
            CLASS_NAMES[index]:
                float(
                    probabilities[
                        index
                    ]
                )
            for index in range(
                NUM_CLASSES
            )
        },

        "original_path": str(
            paths[0]
        ),

        "heatmap_path": str(
            paths[1]
        ),

        "gradcam_path": str(
            paths[2]
        ),
    }


# ============================================================
# MAIN TEST
# ============================================================

if __name__ == "__main__":

    print(
        "=" * 80
    )

    print(
        "GRAD-CAM MODULE TEST"
    )

    print(
        "=" * 80
    )

    print(
        f"\nDevice: {DEVICE}"
    )

    print(
        f"Model: {MODEL_PATH}"
    )

    print(
        "\nTarget layer:"
    )

    print(
        "ResNet-18 layer4[-1]"
    )

    print(
        "\nGrad-CAM module loaded successfully."
    )

    print(
        "\nUse predict_image() with a HAM10000 image "
        "to generate an explanation."
    )

    print(
        "\n"
        + "=" * 80
    )