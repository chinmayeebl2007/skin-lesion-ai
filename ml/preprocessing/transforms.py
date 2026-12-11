"""
HAM10000 Image Preprocessing and Augmentation

This module defines separate preprocessing pipelines for:

1. Training
   - Resize
   - Medical-image-conscious augmentation
   - Tensor conversion
   - Normalization

2. Validation
   - Resize
   - Tensor conversion
   - Normalization

3. Test
   - Resize
   - Tensor conversion
   - Normalization

Validation and test pipelines do not contain random
augmentation.
"""

from torchvision import transforms


# ============================================================
# IMAGE CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

# ImageNet normalization is commonly used with pretrained
# torchvision models such as ResNet, DenseNet and EfficientNet.
#
# We will use this consistently when we later compare
# transfer-learning architectures.

IMAGENET_MEAN = [
    0.485,
    0.456,
    0.406,
]

IMAGENET_STD = [
    0.229,
    0.224,
    0.225,
]


# ============================================================
# TRAINING TRANSFORMS
# ============================================================

def get_train_transforms():
    """
    Return the preprocessing and augmentation pipeline
    used only for training images.
    """

    return transforms.Compose([

        # Convert every image to a fixed input size.
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        # Small rotation to improve robustness.
        transforms.RandomRotation(
            degrees=15
        ),

        # Horizontal flipping is used conservatively.
        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        # Small translation and scaling changes.
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
        ),

        # Mild brightness and contrast changes.
        transforms.ColorJitter(
            brightness=0.10,
            contrast=0.10,
        ),

        # Convert PIL image into PyTorch tensor.
        transforms.ToTensor(),

        # Normalize using ImageNet statistics.
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])


# ============================================================
# VALIDATION TRANSFORMS
# ============================================================

def get_validation_transforms():
    """
    Return deterministic preprocessing for validation images.

    No random augmentation is applied.
    """

    return transforms.Compose([

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])


# ============================================================
# TEST TRANSFORMS
# ============================================================

def get_test_transforms():
    """
    Return deterministic preprocessing for test images.

    The test set must remain untouched by training
    augmentation.
    """

    return transforms.Compose([

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])