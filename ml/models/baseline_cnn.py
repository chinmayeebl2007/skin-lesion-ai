"""
Baseline CNN for HAM10000 Skin Lesion Classification.

Architecture:

Input
  ↓
Conv Block 1
  ↓
Conv Block 2
  ↓
Conv Block 3
  ↓
Adaptive Average Pooling
  ↓
Fully Connected Layer
  ↓
Dropout
  ↓
7-Class Output

This model is intentionally simple and serves as the
baseline model for later experiments involving transfer
learning, augmentation and class imbalance handling.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Basic convolutional block.

    Structure:

        Conv2D
        BatchNorm
        ReLU
        MaxPool
    """

    def __init__(
        self,
        in_channels,
        out_channels,
    ):
        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                out_channels
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2,
            ),
        )

    def forward(self, x):

        return self.block(x)


class BaselineCNN(nn.Module):
    """
    Baseline CNN for 7-class HAM10000 classification.
    """

    def __init__(
        self,
        num_classes=7,
    ):
        super().__init__()

        # ====================================================
        # CONVOLUTIONAL FEATURE EXTRACTOR
        # ====================================================

        self.features = nn.Sequential(

            # ------------------------------------------------
            # Block 1
            # 224 x 224 -> 112 x 112
            # ------------------------------------------------

            ConvBlock(
                in_channels=3,
                out_channels=32,
            ),

            # ------------------------------------------------
            # Block 2
            # 112 x 112 -> 56 x 56
            # ------------------------------------------------

            ConvBlock(
                in_channels=32,
                out_channels=64,
            ),

            # ------------------------------------------------
            # Block 3
            # 56 x 56 -> 28 x 28
            # ------------------------------------------------

            ConvBlock(
                in_channels=64,
                out_channels=128,
            ),
        )

        # ====================================================
        # GLOBAL FEATURE REDUCTION
        # ====================================================

        self.global_pool = nn.AdaptiveAvgPool2d(
            output_size=(1, 1)
        )

        # ====================================================
        # CLASSIFIER
        # ====================================================

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                in_features=128,
                out_features=128,
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Dropout(
                p=0.40
            ),

            nn.Linear(
                in_features=128,
                out_features=num_classes,
            ),
        )

    def forward(self, x):

        x = self.features(x)

        x = self.global_pool(x)

        x = self.classifier(x)

        return x


# ============================================================
# MODEL TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("BASELINE CNN MODEL TEST")
    print("=" * 70)

    model = BaselineCNN(
        num_classes=7
    )

    print("\nModel:")
    print(model)

    # --------------------------------------------------------
    # Test input
    # --------------------------------------------------------

    sample_input = torch.randn(
        2,
        3,
        224,
        224,
    )

    print(
        "\nInput shape:"
    )

    print(
        tuple(sample_input.shape)
    )

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(
            sample_input
        )

    print(
        "\nOutput shape:"
    )

    print(
        tuple(output.shape)
    )

    # --------------------------------------------------------
    # Parameter count
    # --------------------------------------------------------

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(
        f"\nTotal parameters: "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    expected_shape = (
        2,
        7,
    )

    if tuple(output.shape) != expected_shape:

        raise RuntimeError(
            "Unexpected output shape. "
            f"Expected {expected_shape}, "
            f"got {tuple(output.shape)}"
        )

    print(
        "\n✓ Forward pass successful."
    )

    print(
        "✓ Input shape is correct."
    )

    print(
        "✓ Output contains 7 class logits."
    )

    print(
        "\nBaseline CNN model is ready."
    )

    print("=" * 70)