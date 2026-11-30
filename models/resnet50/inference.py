"""Standalone inference helper for BanglaFakeCard Hugging Face model repos."""

from __future__ import annotations

import json
import pathlib
from typing import Iterable

import timm
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms as T


def build_eval_transform(cfg: dict) -> T.Compose:
    """Exact evaluation transform matching bfc_common.build_transforms(train=False)."""
    pp = cfg["preprocessing"]
    return T.Compose([
        T.Resize(pp["resize_short_side"]),
        T.CenterCrop(pp["crop_size"]),
        T.ToTensor(),
        T.Normalize(pp["mean"], pp["std"]),
    ])


class BanglaFakeCardPredictor:
    """Load one or all folds of a BanglaFakeCard model from Hugging Face Hub or local dir."""

    def __init__(
        self,
        repo_id_or_dir: str,
        protocol: str = "outlet_disjoint",
        folds: Iterable[int] | None = None,
        device: str = "cpu",
    ) -> None:
        self.device = device
        local_dir = pathlib.Path(repo_id_or_dir)
        if local_dir.is_dir():
            cfg_path = local_dir / "config.json"
            load_weight = lambda rel: str(local_dir / rel)
        else:
            cfg_path = pathlib.Path(hf_hub_download(repo_id_or_dir, "config.json"))
            load_weight = lambda rel: hf_hub_download(repo_id_or_dir, rel)

        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        available = self.config["protocols"]
        if protocol not in available:
            raise ValueError(f"Protocol {protocol!r} not in {list(available)}")

        self.protocol = protocol
        self.folds = list(folds) if folds is not None else list(available[protocol])
        self.transform = build_eval_transform(self.config)
        self.id2label = {int(k): v for k, v in self.config["id2label"].items()}

        self.models: dict[int, torch.nn.Module] = {}
        for fold in self.folds:
            rel_weights = f"{protocol}/fold{fold}/model.safetensors"
            model = timm.create_model(
                self.config["timm_architecture"],
                pretrained=False,
                num_classes=self.config["num_classes"],
            )
            model.load_state_dict(load_file(load_weight(rel_weights), device=device))
            model.to(device).eval()
            self.models[fold] = model

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict:
        """Predict Real vs Fake probabilities by averaging softmax outputs across loaded folds."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        per_fold = {}
        fake_probs = []
        for fold, model in self.models.items():
            probs = torch.softmax(model(tensor).float(), dim=1)[0]
            p_real, p_fake = float(probs[0]), float(probs[1])
            per_fold[fold] = {"Real": p_real, "Fake": p_fake}
            fake_probs.append(p_fake)

        mean_fake = sum(fake_probs) / len(fake_probs)
        mean_real = 1.0 - mean_fake
        return {
            "label": "Fake" if mean_fake >= 0.5 else "Real",
            "probabilities": {"Real": mean_real, "Fake": mean_fake},
            "per_fold": per_fold,
        }
