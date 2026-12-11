"""
ResNet-18 Transfer Learning Model for HAM10000

This module defines a ResNet-18 model initialized with
ImageNet pretrained weights and adapted for the 7 HAM10000
diagnostic classes.

The pretrained backbone provides visual features learned
from ImageNet, while the final classification layer is
replaced for HAM10000 classification.
"""

import torch
import torch.nn as nn
from torchvision.models import (
    resnet18,
    ResNet18_Weights,
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

NUM_CLASSES = 7


# ============================================================
# RESNET-18 TRANSFER LEARNING MODEL
# ============================================================

class ResNet18Transfer(nn.Module):
    """
    ResNet-18 transfer learning model.

    The model uses ImageNet pretrained weights and replaces
    the original 1000-class classifier with a 7-class
    HAM10000 classifier.
    """

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        weights=ResNet18_Weights.DEFAULT,
    ):
        super().__init__()

        # ----------------------------------------------------
        # Load ResNet-18 with ImageNet pretrained weights
        # ----------------------------------------------------

        self.model = resnet18(
            weights=weights
        )

        # ----------------------------------------------------
        # Replace the original ImageNet classifier
        #
        # Original:
        # 512 -> 1000
        #
        # New:
        # 512 -> 7
        # ----------------------------------------------------

        in_features = (
            self.model.fc.in_features
        )

        self.model.fc = nn.Linear(
            in_features,
            num_classes,
        )

    # ========================================================
    # FORWARD PASS
    # ========================================================

    def forward(
        self,
        x,
    ):
        return self.model(x)


# ============================================================
# SIMPLE MODEL TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("RESNET-18 TRANSFER LEARNING MODEL TEST")
    print("=" * 70)

    model = ResNet18Transfer(
        num_classes=NUM_CLASSES
    )

    print(
        "\nModel created successfully."
    )

    print(
        f"Number of classes: {NUM_CLASSES}"
    )

    # Test input:
    # batch = 2
    # channels = 3
    # height = 224
    # width = 224

    test_input = torch.randn(
        2,
        3,
        224,
        224,
    )

    with torch.no_grad():

        output = model(
            test_input
        )

    print(
        f"\nInput shape: "
        f"{tuple(test_input.shape)}"
    )

    print(
        f"Output shape: "
        f"{tuple(output.shape)}"
    )

    print(
        "\nExpected output shape:"
    )

    print(
        "(2, 7)"
    )

    if tuple(output.shape) == (
        2,
        NUM_CLASSES,
    ):

        print(
            "\n✓ ResNet-18 model test passed."
        )

    else:

        print(
            "\n✗ ResNet-18 model test failed."
        )

    print(
        "\n" + "=" * 70
    )
