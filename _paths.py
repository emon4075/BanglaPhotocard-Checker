"""Shared path and benchmark constants for standalone or nested execution."""

from __future__ import annotations

import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PARENT = HERE.parent

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

FOLD_ASSIGNMENT = {
    0: ["KK", "BK", "ST", "BS"],
    1: ["DS", "DES", "IT", "GV"],
    2: ["PA", "PU", "RT", "XX"],
    3: ["JM", "JO", "JG"],
    4: ["CH", "CB", "SM", "MB"],
}

MODEL_ZOO = {
    "resnet50": "resnet50",
    "densenet121": "densenet121",
    "efficientnet_b0": "efficientnet_b0",
    "efficientnet_b3": "efficientnet_b3",
    "convnext_tiny": "convnext_tiny",
    "vit_b16": "vit_base_patch16_224",
    "deit_small": "deit_small_patch16_224",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}


def resolve_checkpoints_dir() -> pathlib.Path:
    """Prefer parent project checkpoints/ when nested; otherwise use ./checkpoints."""
    if (PARENT / "checkpoints").is_dir():
        return PARENT / "checkpoints"
    return HERE / "checkpoints"


def resolve_results_dir() -> pathlib.Path:
    """Use parent results/ when nested; otherwise fall back to bundled space/data/."""
    if (PARENT / "results").is_dir():
        return PARENT / "results"
    return HERE / "space" / "data"
