"""Export BanglaFakeCard checkpoints into Hugging Face Hub model directories.

Reads trained `best.ckpt` checkpoints from `checkpoints/`, verifies numerical
equivalence against `timm`, writes `safetensors` weights, `config.json`,
`metrics.json`, a standalone `inference.py` helper, and an empirical Model Card
(`README.md`) backed by the repository's `results/*.csv` tables.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import onnx
import onnxruntime as ort
import numpy as np
import pandas as pd
import torch
import timm
from safetensors.torch import load_file, save_file

from _paths import HERE, resolve_checkpoints_dir, resolve_results_dir
import _paths as B  # noqa: E402

RESIZE_SHORT_SIDE = int(B.IMAGE_SIZE * 1.14)  # 255, exact match with bfc_common.build_transforms

# Mapping of model_key -> protocols & folds included on Hugging Face Hub.
EXPORT_PLAN: dict[str, dict[str, Any]] = {
    "densenet121": {
        "repo_suffix": "banglafakecard-densenet121",
        "display_name": "DenseNet-121",
        "family": "CNN",
        "protocols": {"outlet_disjoint": [0, 1, 2, 3, 4], "random": [0]},
        "role_summary": (
            "**#1** on Outlet-Disjoint (Macro-F1 0.697) and **#1** on Random Split (97.1% Acc). "
            "Compact 7.0M-parameter CNN; one of only two models clearing the 0.682 colour-histogram floor."
        ),
    },
    "resnet50": {
        "repo_suffix": "banglafakecard-resnet50",
        "display_name": "ResNet-50",
        "family": "CNN",
        "protocols": {"outlet_disjoint": [0, 1, 2, 3, 4]},
        "role_summary": (
            "**#2** on Outlet-Disjoint (Macro-F1 0.695) with the lowest fold-to-fold variance (SD 0.048) "
            "and highest ROC-AUC (0.792). Statistically tied with DenseNet-121 (p = 0.966)."
        ),
    },
    "swin_tiny": {
        "repo_suffix": "banglafakecard-swin-tiny",
        "display_name": "Swin-Tiny",
        "family": "Vision Transformer",
        "protocols": {"outlet_disjoint": [0, 1, 2, 3, 4], "random": [0]},
        "role_summary": (
            "**#3** on Outlet-Disjoint (Macro-F1 0.677, top Transformer) and **#3** on Random Split "
            "(95.6% Acc, highest Random ROC-AUC 0.9945; tied on F1/Acc with ResNet-50)."
        ),
    },
    "efficientnet_b0": {
        "repo_suffix": "banglafakecard-efficientnet-b0",
        "display_name": "EfficientNet-B0",
        "family": "CNN",
        "protocols": {"random": [0]},
        "role_summary": (
            "**#2** on Random Split (96.3% Acc, AUC 0.9944) and lightest benchmarked architecture "
            "(4.0M params, 0.40 GFLOPs). Included for the Random-Split top-3 showcase."
        ),
    },
}

STANDALONE_INFERENCE_CODE = '''"""Standalone inference helper for BanglaFakeCard Hugging Face model repos."""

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
'''


def _load_benchmark_tables() -> dict[str, pd.DataFrame]:
    """Load empirical benchmark CSVs from `results/` or bundled `space/data/`."""
    res = resolve_results_dir()
    return {
        "table1": pd.read_csv(res / "table1_outlet_disjoint.csv").set_index("model"),
        "ceiling": pd.read_csv(res / "table1b_ceiling.csv").set_index("name"),
        "per_fold": pd.read_csv(res / "per_fold_metrics.csv"),
        "tier": pd.read_csv(res / "table3_by_tier.csv"),
        "genre": pd.read_csv(res / "table3_by_genre.csv"),
        "complexity": pd.read_csv(res / "complexity.csv").set_index("model"),
        "bootstrap": pd.read_csv(res / "bootstrap_ci.csv").set_index("model"),
    }


def _collect_model_metrics(model_key: str, tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Assemble exact benchmark statistics for a given architecture."""
    t1 = tables["table1"].loc[model_key]
    ceil = tables["ceiling"].loc[model_key]
    comp = tables["complexity"].loc[model_key]
    boot = tables["bootstrap"].loc[model_key]

    pf = tables["per_fold"].query("model == @model_key")
    dis_folds = pf.query("protocol == 'outlet_disjoint'").sort_values("fold").to_dict(orient="records")
    rnd_rows = pf.query("protocol == 'random'").to_dict(orient="records")
    tier_rows = tables["tier"].query("model == @model_key").set_index("tier")["recall"].to_dict()
    genre_rows = tables["genre"].query("model == @model_key").set_index("news_genre")["macro_f1"].to_dict()

    return {
        "outlet_disjoint": {
            "macro_f1": float(t1["macro_f1"]),
            "macro_f1_sd": float(t1["macro_f1_sd"]),
            "balanced_accuracy": float(t1["bal_acc"]),
            "balanced_accuracy_sd": float(t1["bal_acc_sd"]),
            "roc_auc": float(t1["auc"]),
            "roc_auc_sd": float(t1["auc_sd"]),
            "accuracy": float(t1["accuracy"]),
            "bootstrap_95ci": [float(boot["lo"]), float(boot["hi"])],
            "per_fold": dis_folds,
        },
        "random_split": {
            "accuracy": float(ceil["random_split"]),
            "macro_f1": float(rnd_rows[0]["macro_f1"]) if rnd_rows else None,
            "balanced_accuracy": float(rnd_rows[0]["balanced_accuracy"]) if rnd_rows else None,
            "roc_auc": float(rnd_rows[0]["roc_auc"]) if rnd_rows else None,
            "shortcut_gap": float(ceil["shortcut_gap"]),
        },
        "tier_recall": {int(k): float(v) for k, v in tier_rows.items()},
        "genre_macro_f1": {str(k): float(v) for k, v in genre_rows.items()},
        "complexity": {
            "params_M": float(comp["params_M"]),
            "gflops": float(comp["gflops"]),
            "inference_ms_paper": float(comp["inference_ms"]),
        },
    }


def _export_single_checkpoint(
    ckpt_path: pathlib.Path,
    timm_arch: str,
    dest_file: pathlib.Path,
) -> dict[str, Any]:
    """Convert one `best.ckpt` to `model.safetensors` and single-file `model.onnx`."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_ckpt = timm.create_model(timm_arch, pretrained=False, num_classes=2)
    m_ckpt.load_state_dict(state["model"])
    m_ckpt.eval()

    dest_file.parent.mkdir(parents=True, exist_ok=True)
    # Clone tensors to ensure contiguous, non-shared storage for safetensors.
    tensors = {k: v.detach().cpu().contiguous().clone() for k, v in m_ckpt.state_dict().items()}
    save_file(tensors, str(dest_file))

    m_safe = timm.create_model(timm_arch, pretrained=False, num_classes=2)
    m_safe.load_state_dict(load_file(str(dest_file), device="cpu"))
    m_safe.eval()

    torch.manual_seed(0)
    probe_x = torch.randn(1, 3, B.IMAGE_SIZE, B.IMAGE_SIZE)
    with torch.no_grad():
        y_ckpt = m_ckpt(probe_x)
        y_safe = m_safe(probe_x)
        if not torch.allclose(y_ckpt, y_safe, atol=1e-6):
            raise AssertionError(f"Logit mismatch after safetensors export: {dest_file}")

    # Export single-file ONNX (for browser-side onnxruntime-web and cross-runtime inference).
    onnx_file = dest_file.with_name("model.onnx")
    tmp_onnx = dest_file.with_name("model.tmp.onnx")
    torch.onnx.export(
        m_safe,
        probe_x,
        str(tmp_onnx),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    onnx_proto = onnx.load_model(str(tmp_onnx), load_external_data=True)
    onnx.save_model(onnx_proto, str(onnx_file), save_as_external_data=False)
    tmp_onnx.unlink(missing_ok=True)
    ext_data = dest_file.with_name("model.tmp.onnx.data")
    if ext_data.exists():
        ext_data.unlink()

    sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    y_ort = sess.run(None, {"input": probe_x.numpy()})[0]
    max_diff = float(np.max(np.abs(y_ckpt.numpy() - y_ort)))
    if max_diff > 1e-4:
        raise AssertionError(f"ONNX logit mismatch ({max_diff:.2e}) for {onnx_file}")

    return {
        "epoch": int(state.get("epoch", -1)),
        "best_val_macro_f1": float(state.get("best_metric", float("nan"))),
        "safetensors_bytes": dest_file.stat().st_size,
        "onnx_bytes": onnx_file.stat().st_size,
        "onnx_max_diff": max_diff,
    }


def _build_model_card(
    model_key: str,
    spec: dict[str, Any],
    metrics: dict[str, Any],
    username: str,
) -> str:
    """Render an informative, empirical Model Card README.md for Hugging Face Hub."""
    repo_id = f"{username}/{spec['repo_suffix']}"
    od = metrics["outlet_disjoint"]
    rnd = metrics["random_split"]
    comp = metrics["complexity"]
    tier = metrics["tier_recall"]
    protocols_included = list(spec["protocols"].keys())

    fold_rows = "\n".join(
        f"| Fold {row['fold']} | {', '.join(B.FOLD_ASSIGNMENT[int(row['fold'])])} "
        f"| {row['macro_f1']:.3f} | {row['balanced_accuracy']:.3f} | {row['roc_auc']:.3f} |"
        for row in od["per_fold"]
    )

    included_lines = "\n".join(
        f"  - `{proto}` (folds: `{folds}`)" for proto, folds in spec["protocols"].items()
    )
    default_proto = "outlet_disjoint" if "outlet_disjoint" in spec["protocols"] else "random"

    return f"""---
license: mit
language:
  - bn
  - en
library_name: timm
pipeline_tag: image-classification
tags:
  - banglafakecard
  - fake-news-detection
  - bengali
  - photocard
  - image-classification
  - outlet-disjoint
  - shortcut-learning
  - onnx
  - safetensors
  - {model_key}
---

# {spec['display_name']} — BanglaFakeCard Photocard Authenticity Classifier

Image-only Bengali news photocard authenticity classifier (**Real** vs. **Fake**) trained on the **BanglaFakeCard** corpus (3,962 photocards across 19 outlets; companion release for ICCIT 2026).

> **Interactive Demo:** Try this model alongside protocol explanations and side-by-side comparison in the **[BanglaPhotocard Checker Space](https://huggingface.co/spaces/{username}/banglaphotocard-checker)**.

## Summary & Role in Benchmark

{spec['role_summary']}

- **Architecture:** `{B.MODEL_ZOO[model_key]}` ({spec['family']}, `{comp['params_M']:.2f}M` parameters, `{comp['gflops']:.2f}` GFLOPs)
- **Input:** `224x224` RGB (`Resize(255)` -> `CenterCrop(224)` -> ImageNet normalization)
- **Labels:** `0 = Real` (Authentic), `1 = Fake` (Fabricated)
- **Weights included in this repository (`model.safetensors` + single-file `model.onnx`):**
{included_lines}

## Benchmark Performance (ICCIT 2026)

| Protocol | Accuracy | Macro-F1 | Balanced Acc. | ROC-AUC | Notes |
|---|---|---|---|---|---|
| **Outlet-Disjoint (5-Fold CV)** | {od['accuracy']:.3f} | **{od['macro_f1']:.3f} ± {od['macro_f1_sd']:.3f}** | {od['balanced_accuracy']:.3f} ± {od['balanced_accuracy_sd']:.3f} | {od['roc_auc']:.3f} ± {od['roc_auc_sd']:.3f} | 95% outlet bootstrap CI: `[{od['bootstrap_95ci'][0]:.3f}, {od['bootstrap_95ci'][1]:.3f}]` |
| **Random Stratified (70/15/15)** | {rnd['accuracy']:.4f} | {rnd['macro_f1']:.4f} | {rnd['balanced_accuracy']:.4f} | {rnd['roc_auc']:.4f} | Seen-outlet shortcut ceiling (`Δ = {rnd['shortcut_gap']:.3f}`) |

### Why Outlet-Disjoint vs. Random Split Matters

In BanglaFakeCard, every outlet is either 100% Real or 100% Fake, and Real vs. Fake cards differ systematically in capture resolution. Under a stratified random split, models memorize outlet mastheads and resolution cues (a metadata-only classifier reading zero pixels gets `93.8%`, and a 16-bin colour histogram gets `82.6%`). Under **outlet-disjoint** evaluation—where entire parody pairs (`KK/BK`, `DS/DES`, `PA/PU`, `JM/JO`, `CH/CB`) are held out and `ResolutionJitter` is enforced during training—the colour-histogram floor is `0.682`.

### Outlet-Disjoint Per-Fold Breakdown

| Fold | Held-Out Outlets | Macro-F1 | Balanced Acc. | ROC-AUC |
|---|---|---|---|---|
{fold_rows}

### Credibility Tier Recall (Outlet-Disjoint)

| Credibility Tier | Recall | Description |
|---|---|---|
| **Tier 1 (Authentic)** | {tier.get(1, float('nan')):.3f} | Verified authentic outlet cards |
| **Tier 2 (Branded Fake)** | {tier.get(2, float('nan')):.3f} | Fabricated cards carrying consistent fake/parody branding |
| **Tier 3 (Unbranded Fake)** | {tier.get(3, float('nan')):.3f} | Generic unbranded fabrications (`XX`, Fold 2 only) |

## Quick Usage

```python
from PIL import Image
from huggingface_hub import hf_hub_download
import importlib.util

# Download helper & run inference
inf_path = hf_hub_download("{repo_id}", "inference.py")
spec = importlib.util.spec_from_file_location("bfc_inf", inf_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

predictor = mod.BanglaFakeCardPredictor("{repo_id}", protocol="{default_proto}")
result = predictor.predict(Image.open("photocard.jpg"))
print(result)
```

## Limitations & Responsible Use

- **Research benchmark only** — not suitable for automated content moderation or journalistic verification.
- Image-only models do **not** read Bengali headline text (OCR/multimodal fusion was excluded from this benchmark).
- Recall drops sharply on unbranded Tier-3 fabrications (`{tier.get(3, float('nan')):.1%}`), demonstrating reliance on visual branding conventions rather than factual truth.
- Dataset images are third-party copyrighted material and are **not** included here; request academic access via [Harvard Dataverse (DOI: 10.7910/DVN/W8K5BE)](https://doi.org/10.7910/DVN/W8K5BE).

## Citation

```bibtex
@misc{{banglafakecard,
  author    = {{Emon, Md Abdullah Al Mamun and Ali, Emran and Al Mahmud, Saad and Faruk, Omar and Fahim, Faysal and Alam Patwary, M. Jamshed}},
  title     = {{{{BanglaFakeCard}}: An {{OCR}}-Annotated Corpus of Authentic and Fabricated {{Bengali}} News Photocards}},
  year      = {{2026}},
  publisher = {{Harvard Dataverse}},
  doi       = {{10.7910/DVN/W8K5BE}},
  url       = {{https://doi.org/10.7910/DVN/W8K5BE}}
}}
```
"""


def export_architecture(
    model_key: str,
    checkpoints_dir: pathlib.Path,
    output_root: pathlib.Path,
    username: str,
    tables: dict[str, pd.DataFrame],
) -> pathlib.Path:
    """Export one architecture's weights, config, metrics, inference helper, and Model Card."""
    spec = EXPORT_PLAN[model_key]
    timm_arch = B.MODEL_ZOO[model_key]
    out_dir = output_root / model_key
    out_dir.mkdir(parents=True, exist_ok=True)

    exported_meta: dict[str, dict[str, Any]] = {}
    for protocol, folds in spec["protocols"].items():
        exported_meta[protocol] = {}
        for fold in folds:
            ckpt = checkpoints_dir / protocol / model_key / f"fold{fold}" / "best.ckpt"
            dest = out_dir / protocol / f"fold{fold}" / "model.safetensors"
            info = _export_single_checkpoint(ckpt, timm_arch, dest)
            exported_meta[protocol][str(fold)] = info
            print(
                f"  [verified] {model_key}/{protocol}/fold{fold} -> "
                f"{info['safetensors_bytes'] / 1e6:.2f} MB (.safetensors) | "
                f"{info['onnx_bytes'] / 1e6:.2f} MB (.onnx, diff={info['onnx_max_diff']:.2e})"
            )

    metrics = _collect_model_metrics(model_key, tables)
    config = {
        "model_key": model_key,
        "display_name": spec["display_name"],
        "family": spec["family"],
        "timm_architecture": timm_arch,
        "num_classes": 2,
        "id2label": {"0": "Real", "1": "Fake"},
        "label2id": {"Real": 0, "Fake": 1},
        "protocols": spec["protocols"],
        "fold_heldout_outlets": {str(k): v for k, v in B.FOLD_ASSIGNMENT.items()},
        "preprocessing": {
            "resize_short_side": RESIZE_SHORT_SIDE,
            "crop_size": B.IMAGE_SIZE,
            "mean": list(B.IMAGENET_MEAN),
            "std": list(B.IMAGENET_STD),
        },
        "exported_checkpoints": exported_meta,
    }
    preproc = {
        "do_resize": True,
        "size": {"shortest_edge": RESIZE_SHORT_SIDE},
        "do_center_crop": True,
        "crop_size": {"height": B.IMAGE_SIZE, "width": B.IMAGE_SIZE},
        "do_normalize": True,
        "image_mean": list(B.IMAGENET_MEAN),
        "image_std": list(B.IMAGENET_STD),
    }

    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "preprocessor_config.json").write_text(json.dumps(preproc, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "inference.py").write_text(STANDALONE_INFERENCE_CODE, encoding="utf-8")
    (out_dir / "README.md").write_text(
        _build_model_card(model_key, spec, metrics, username), encoding="utf-8"
    )
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-dir", type=pathlib.Path, default=resolve_checkpoints_dir())
    parser.add_argument("--output-dir", type=pathlib.Path, default=HERE / "models")
    parser.add_argument("--username", default="emon4075")
    parser.add_argument("--models", nargs="*", default=list(EXPORT_PLAN.keys()), choices=list(EXPORT_PLAN.keys()))
    args = parser.parse_args()

    tables = _load_benchmark_tables()
    for model_key in args.models:
        print(f"\n=== Exporting {model_key} -> {args.output_dir / model_key} ===")
        export_architecture(model_key, args.checkpoints_dir, args.output_dir, args.username, tables)

    print("\nAll selected models exported and verified cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
