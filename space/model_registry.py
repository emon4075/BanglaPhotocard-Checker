"""Model registry, lazy Hugging Face Hub loader, and benchmark guidance metadata."""

from __future__ import annotations

import functools
import pathlib
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms as T

SPACE_DIR = pathlib.Path(__file__).resolve().parent
LOCAL_MODELS_ROOT = SPACE_DIR.parent / "models"
DATA_DIR = SPACE_DIR / "data"

HF_USERNAME = "emon4075"
IMAGE_SIZE = 224
RESIZE_SHORT_SIDE = int(IMAGE_SIZE * 1.14)  # 255, exact match with bfc_common.py
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

EVAL_TRANSFORM = T.Compose([
    T.Resize(RESIZE_SHORT_SIDE),
    T.CenterCrop(IMAGE_SIZE),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

FOLD_ASSIGNMENT: dict[int, list[str]] = {
    0: ["KK", "BK", "ST", "BS"],
    1: ["DS", "DES", "IT", "GV"],
    2: ["PA", "PU", "RT", "XX"],
    3: ["JM", "JO", "JG"],
    4: ["CH", "CB", "SM", "MB"],
}

PROTOCOL_CHOICES = [
    "Outlet-disjoint (unseen outlets, recommended)",
    "Random split (seen outlets, shortcut ceiling)",
    "Compare both side by side",
]

PROTOCOL_CODES = {
    PROTOCOL_CHOICES[0]: "outlet_disjoint",
    PROTOCOL_CHOICES[1]: "random",
    PROTOCOL_CHOICES[2]: "compare",
}

ARCH_REGISTRY: dict[str, dict[str, Any]] = {
    "densenet121": {
        "repo_id": f"{HF_USERNAME}/banglafakecard-densenet121",
        "timm_arch": "densenet121",
        "label": "DenseNet-121",
        "family": "CNN",
        "params_M": 6.96,
        "gflops": 2.87,
        "outlet_disjoint": {
            "rank": 1,
            "folds": [0, 1, 2, 3, 4],
            "macro_f1": 0.697,
            "macro_f1_sd": 0.149,
            "bal_acc": 0.706,
            "auc": 0.765,
            "accuracy": 0.703,
            "tier1_recall": 0.715,
            "tier2_recall": 0.759,
            "tier3_recall": 0.298,
            "ci_95": [0.558, 0.820],
            "summary": (
                "Leads outlet-disjoint macro-F1 at 0.697 with 6.96M parameters, clearing the 0.682 "
                "colour-histogram baseline. Fold scores vary across splits (0.470 on Fold 1 up to "
                "0.886 on Fold 4), and recall on unbranded Tier-3 cards is 29.8%."
            ),
        },
        "random": {
            "rank": 1,
            "folds": [0],
            "accuracy": 0.9712,
            "macro_f1": 0.9712,
            "bal_acc": 0.9714,
            "auc": 0.9943,
            "shortcut_gap": 0.2682,
            "summary": (
                "Highest accuracy under the 70/15/15 random split at 97.1%. About 26.8 percentage "
                "points of that score come from outlet mastheads and image resolution cues that do "
                "not carry over to unseen outlets."
            ),
        },
    },
    "resnet50": {
        "repo_id": f"{HF_USERNAME}/banglafakecard-resnet50",
        "timm_arch": "resnet50",
        "label": "ResNet-50",
        "family": "CNN",
        "params_M": 23.51,
        "gflops": 4.11,
        "outlet_disjoint": {
            "rank": 2,
            "folds": [0, 1, 2, 3, 4],
            "macro_f1": 0.695,
            "macro_f1_sd": 0.048,
            "bal_acc": 0.700,
            "auc": 0.792,
            "accuracy": 0.703,
            "tier1_recall": 0.659,
            "tier2_recall": 0.830,
            "tier3_recall": 0.255,
            "ci_95": [0.564, 0.811],
            "summary": (
                "Matches DenseNet-121 in macro-F1 (0.695, p = 0.966) with the lowest cross-fold "
                "standard deviation (0.048) and highest ROC-AUC (0.792). It catches 83.0% of "
                "branded fakes (Tier 2), though authentic recall is 65.9% and unbranded recall is 25.5%."
            ),
        },
    },
    "swin_tiny": {
        "repo_id": f"{HF_USERNAME}/banglafakecard-swin-tiny",
        "timm_arch": "swin_tiny_patch4_window7_224",
        "label": "Swin-Tiny",
        "family": "Vision Transformer",
        "params_M": 27.52,
        "gflops": 4.51,
        "outlet_disjoint": {
            "rank": 3,
            "folds": [0, 1, 2, 3, 4],
            "macro_f1": 0.677,
            "macro_f1_sd": 0.134,
            "bal_acc": 0.687,
            "auc": 0.756,
            "accuracy": 0.686,
            "tier1_recall": 0.757,
            "tier2_recall": 0.671,
            "tier3_recall": 0.330,
            "ci_95": [0.564, 0.782],
            "summary": (
                "Strongest vision transformer in the benchmark, reaching 75.7% recall on authentic "
                "cards (Tier 1) and 33.0% on unbranded fakes (Tier 3). Its 0.677 macro-F1 sits just "
                "below the 0.682 colour-histogram baseline."
            ),
        },
        "random": {
            "rank": 3,
            "folds": [0],
            "accuracy": 0.9560,
            "macro_f1": 0.9560,
            "bal_acc": 0.9565,
            "auc": 0.9945,
            "shortcut_gap": 0.2700,
            "summary": (
                "Reaches the highest random-split ROC-AUC (0.9945) and ties ResNet-50 at 95.60% "
                "accuracy and macro-F1. Its accuracy drops 27.0 points on held-out outlets."
            ),
        },
    },
    "efficientnet_b0": {
        "repo_id": f"{HF_USERNAME}/banglafakecard-efficientnet-b0",
        "timm_arch": "efficientnet_b0",
        "label": "EfficientNet-B0",
        "family": "CNN",
        "params_M": 4.01,
        "gflops": 0.40,
        "random": {
            "rank": 2,
            "folds": [0],
            "accuracy": 0.9628,
            "macro_f1": 0.9628,
            "bal_acc": 0.9630,
            "auc": 0.9944,
            "shortcut_gap": 0.3087,
            "summary": (
                "Lightest model in the suite at 4.01M parameters and 0.40 GFLOPs, reaching 96.3% "
                "accuracy on seen outlets. On unseen outlets its score drops 30.9 points to 0.639 macro-F1."
            ),
        },
    },
}

OUTLET_DISJOINT_OPTIONS = [
    ("DenseNet-121 (5-fold): #1 macro-F1 (0.697), AUC 0.765", "densenet121"),
    ("ResNet-50 (5-fold): #2 macro-F1 (0.695), #1 AUC (0.792)", "resnet50"),
    ("Swin-Tiny (5-fold): #3 macro-F1 (0.677), top transformer", "swin_tiny"),
    ("Top-3 consensus: average DenseNet-121, ResNet-50, Swin-Tiny", "top3_consensus"),
]

RANDOM_OPTIONS = [
    ("DenseNet-121 (random): #1 accuracy (97.1%), AUC 0.994", "densenet121"),
    ("EfficientNet-B0 (random): #2 accuracy (96.3%), 4.0M params", "efficientnet_b0"),
    ("Swin-Tiny (random): #3 accuracy (95.6%), #1 AUC (0.995)", "swin_tiny"),
    ("Top-3 consensus: average DenseNet-121, EfficientNet-B0, Swin-Tiny", "top3_consensus"),
]

OPTION_KEY_MAP = dict(OUTLET_DISJOINT_OPTIONS + RANDOM_OPTIONS)


def options_for_mode(mode_label: str) -> tuple[list[str], str]:
    """Return valid architecture choices and default selection for a UI mode."""
    code = PROTOCOL_CODES[mode_label]
    if code == "random":
        labels = [lbl for lbl, _ in RANDOM_OPTIONS]
        return labels, labels[0]
    if code == "compare":
        only = "All top-3 models across both protocols (6 models / ensembles)"
        return [only], only
    labels = [lbl for lbl, _ in OUTLET_DISJOINT_OPTIONS]
    return labels, labels[0]


def protocol_guide_markdown(mode_label: str) -> str:
    """Plain-language summary explaining how the chosen protocol works."""
    code = PROTOCOL_CODES[mode_label]
    if code == "outlet_disjoint":
        return (
            "Training keeps entire news outlets and their parody pairs (such as Kaler Kontho and "
            "Baler Kontho) out of the test fold, and applies `ResolutionJitter` so models cannot "
            "rely on image size. On unseen outlets, top models reach 0.677 to 0.697 macro-F1, close "
            "to the 0.682 colour-histogram baseline, and recall on unbranded generic fakes drops to "
            "25.5% to 33.0%."
        )
    if code == "random":
        return (
            "Trained on a 70/15/15 random split where images from all 19 outlets appear in both "
            "training and testing. Accuracy reaches 95.6% to 97.1%, largely because models memorize "
            "outlet mastheads and image dimensions (a metadata tree reading zero pixels reaches "
            "91.8% to 93.8%). Use this option for cards from those 19 outlets or to see how much "
            "a random split inflates scores."
        )
    return (
        "Runs the top three outlet-disjoint models (DenseNet-121, ResNet-50, Swin-Tiny; 5 folds "
        "each) alongside the top three random-split models (DenseNet-121, EfficientNet-B0, "
        "Swin-Tiny) on the same card so you can compare how both setups behave."
    )


def model_cheat_sheet_markdown(mode_label: str, arch_label: str) -> str:
    """Short metric summary and behavior note for the selected model."""
    code = PROTOCOL_CODES[mode_label]
    if code == "compare":
        return (
            "Compares the outlet-disjoint top 3 (DenseNet-121, ResNet-50, Swin-Tiny) against the "
            "random-split top 3 (DenseNet-121, EfficientNet-B0, Swin-Tiny). Note that ResNet-50 "
            "ties Swin-Tiny at 95.60% accuracy and F1 under the random split (0.9933 vs. 0.9945 AUC)."
        )

    arch_key = OPTION_KEY_MAP.get(arch_label, "densenet121")
    if arch_key == "top3_consensus":
        if code == "outlet_disjoint":
            return (
                "Averages 5-fold predictions across DenseNet-121, ResNet-50, and Swin-Tiny "
                "(15 checkpoints total) to reduce single-model variance on unfamiliar outlets."
            )
        return (
            "Averages DenseNet-121, EfficientNet-B0, and Swin-Tiny trained on the 70/15/15 random split."
        )

    spec = ARCH_REGISTRY[arch_key]
    p = spec[code]
    if code == "outlet_disjoint":
        return (
            f"Macro-F1: `{p['macro_f1']:.3f} ± {p['macro_f1_sd']:.3f}` | "
            f"AUC: `{p['auc']:.3f}` | 95% CI: `[{p['ci_95'][0]:.3f}, {p['ci_95'][1]:.3f}]` | "
            f"`{spec['params_M']:.2f}M` params\n\n{p['summary']}"
        )
    return (
        f"Accuracy: `{p['accuracy']:.1%}` | AUC: `{p['auc']:.4f}` | "
        f"Shortcut gap: `{p['shortcut_gap']:.1%}` | `{spec['params_M']:.2f}M` params\n\n{p['summary']}"
    )


def _resolve_weight_path(arch_key: str, protocol: str, fold: int) -> pathlib.Path:
    """Prefer local staged model directory if present; otherwise download from HF Hub."""
    rel = f"{protocol}/fold{fold}/model.safetensors"
    local_candidate = LOCAL_MODELS_ROOT / arch_key / rel
    if local_candidate.exists():
        return local_candidate
    repo_id = ARCH_REGISTRY[arch_key]["repo_id"]
    return pathlib.Path(hf_hub_download(repo_id=repo_id, filename=rel))


@functools.lru_cache(maxsize=18)
def load_model(arch_key: str, protocol: str, fold: int) -> torch.nn.Module:
    """Load and cache a single exported safetensors model onto CPU."""
    timm_arch = ARCH_REGISTRY[arch_key]["timm_arch"]
    weight_path = _resolve_weight_path(arch_key, protocol, fold)
    model = timm.create_model(timm_arch, pretrained=False, num_classes=2)
    model.load_state_dict(load_file(str(weight_path), device="cpu"))
    model.eval()
    return model


@torch.no_grad()
def _score_tensor(arch_key: str, protocol: str, fold: int, tensor: torch.Tensor) -> tuple[float, float]:
    model = load_model(arch_key, protocol, fold)
    logits = model(tensor)
    probs = torch.softmax(logits.float(), dim=1)[0]
    return float(probs[0]), float(probs[1])


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Apply exact evaluation preprocessing matching bfc_common.build_transforms(train=False)."""
    return EVAL_TRANSFORM(image.convert("RGB")).unsqueeze(0)


_ICON_RULER = (
    "<svg class='bfc-icon' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
    "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
    "<path d='M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.41 2.41 0 0 1 0-3.4l2.6-2.6a2.41 2.41 0 0 1 3.4 0Z'/>"
    "<path d='m14.5 12.5 2-2'/><path d='m11.5 9.5 2-2'/><path d='m8.5 6.5 2-2'/><path d='m17.5 15.5 2-2'/>"
    "</svg>"
)

_ICON_SHIELD_CHECK = (
    "<svg class='bfc-icon bfc-verdict-icon' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
    "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
    "<path d='M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z'/>"
    "<path d='m9 12 2 2 4-4'/>"
    "</svg>"
)

_ICON_ALERT_TRIANGLE = (
    "<svg class='bfc-icon bfc-verdict-icon' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
    "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
    "<path d='m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z'/>"
    "<path d='M12 9v4'/><path d='M12 17h.01'/>"
    "</svg>"
)


def inspect_image_resolution(image: Image.Image) -> str:
    """Inspect uploaded dimensions against BanglaFakeCard's resolution skew."""
    w, h = image.size
    min_side = min(w, h)
    aspect = w / max(h, 1)

    if min_side < 478:
        note = (
            f"Because the short side ({min_side} px) is under 478 px, it falls in the low-resolution "
            "range where authentic cards cluster in BanglaFakeCard (206 to 526 px; no fake card in "
            "the dataset is below 478 px). Outlet-disjoint models trained with ResolutionJitter to "
            "reduce reliance on scale cues."
        )
    elif min_side <= 526:
        note = (
            f"The short side ({min_side} px) sits in the 478 to 526 px overlap zone shared by both "
            "real and fake cards in the dataset."
        )
    else:
        note = (
            "Cards wider than 526 px on the short side come mostly from fake outlets in "
            "BanglaFakeCard. Outlet-disjoint training uses ResolutionJitter to limit resampling cues."
        )

    return (
        "<div class='bfc-diag-box'>"
        f"<div class='bfc-diag-head'>{_ICON_RULER}<span>Image dimensions and preprocessing</span></div>"
        f"<p class='bfc-diag-dims'><code>{w} x {h} px</code> "
        f"(aspect ratio <code>{aspect:.2f}</code>), resized to <code>{RESIZE_SHORT_SIDE} px</code> "
        f"on the short side and center-cropped to <code>{IMAGE_SIZE} x {IMAGE_SIZE} px</code>.</p>"
        f"<p class='bfc-diag-note'>{note}</p>"
        "</div>"
    )


def _format_verdict_html(
    title: str,
    p_real: float,
    p_fake: float,
    subtitle: str,
    std_fake: float | None = None,
) -> str:
    is_fake = p_fake >= 0.5
    conf = max(p_real, p_fake)
    verdict = "Fabricated (Fake)" if is_fake else "Authentic (Real)"
    card_cls = "bfc-verdict-card bfc-fake" if is_fake else "bfc-verdict-card bfc-real"
    icon_svg = _ICON_ALERT_TRIANGLE if is_fake else _ICON_SHIELD_CHECK

    margin = abs(p_fake - p_real)
    if margin >= 0.5:
        strength = "High confidence"
    elif margin >= 0.2:
        strength = "Moderate confidence"
    else:
        strength = "Borderline"

    spread_str = f" (fold SD: ±{std_fake:.1%})" if std_fake is not None else ""
    return (
        f"<div class='{card_cls}'>"
        "<div class='bfc-verdict-top'>"
        f"<span class='bfc-verdict-title'>{title}</span>"
        f"<span class='bfc-verdict-badge'>{strength}</span>"
        "</div>"
        f"<div class='bfc-verdict-main'>{icon_svg}<span>{verdict} ({conf:.1%})</span></div>"
        f"<div class='bfc-verdict-probs'>P(Real): <b>{p_real:.1%}</b>, P(Fake): <b>{p_fake:.1%}</b>{spread_str}</div>"
        f"<div class='bfc-verdict-sub'>{subtitle}</div>"
        "</div>"
    )


def run_inference(
    image: Image.Image,
    mode_label: str,
    arch_label: str,
    fold_choice: str,
) -> tuple[str, dict[str, float], pd.DataFrame, str]:
    """Run single-model, 5-fold ensemble, consensus, or side-by-side comparison."""
    tensor = preprocess_image(image)
    res_html = inspect_image_resolution(image)
    code = PROTOCOL_CODES[mode_label]

    if code == "compare":
        rows = []
        od_fakes, rnd_fakes = [], []
        for arch_key in ("densenet121", "resnet50", "swin_tiny"):
            probs = [_score_tensor(arch_key, "outlet_disjoint", f, tensor) for f in range(5)]
            p_fake = float(np.mean([p[1] for p in probs]))
            sd_fake = float(np.std([p[1] for p in probs]))
            od_fakes.append(p_fake)
            rows.append({
                "Protocol": "Outlet-disjoint (5-fold)",
                "Architecture": ARCH_REGISTRY[arch_key]["label"],
                "P(Real)": round(1.0 - p_fake, 4),
                "P(Fake)": round(p_fake, 4),
                "Vote": "Fake" if p_fake >= 0.5 else "Real",
                "Fold spread": f"±{sd_fake:.3f}",
            })

        for arch_key in ("densenet121", "efficientnet_b0", "swin_tiny"):
            p_real, p_fake = _score_tensor(arch_key, "random", 0, tensor)
            rnd_fakes.append(p_fake)
            rows.append({
                "Protocol": "Random split (70/15/15)",
                "Architecture": ARCH_REGISTRY[arch_key]["label"],
                "P(Real)": round(p_real, 4),
                "P(Fake)": round(p_fake, 4),
                "Vote": "Fake" if p_fake >= 0.5 else "Real",
                "Fold spread": "Single split",
            })

        od_mean = float(np.mean(od_fakes))
        rnd_mean = float(np.mean(rnd_fakes))
        left_card = _format_verdict_html(
            "Outlet-disjoint top-3 consensus",
            1.0 - od_mean,
            od_mean,
            "Unseen outlets with ResolutionJitter",
            std_fake=float(np.std(od_fakes)),
        )
        right_card = _format_verdict_html(
            "Random-split top-3 consensus",
            1.0 - rnd_mean,
            rnd_mean,
            "Seen outlets, sensitive to masthead and scale",
            std_fake=float(np.std(rnd_fakes)),
        )
        delta = abs(od_mean - rnd_mean)
        compare_html = (
            "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;'>"
            f"{left_card}{right_card}"
            "</div>"
            f"<p style='margin:10px 0 0 0;font-size:0.86rem;color:#334155;'>"
            f"Difference in P(Fake): <code>{delta:.1%}</code>. A large gap suggests the random-split "
            "models are picking up on familiar outlet layouts or resolution cues."
            "</p>"
        )
        return (
            compare_html,
            {"Real (outlet-disjoint top-3)": 1.0 - od_mean, "Fake (outlet-disjoint top-3)": od_mean},
            pd.DataFrame(rows),
            res_html,
        )

    arch_key = OPTION_KEY_MAP.get(arch_label, "densenet121")

    if arch_key == "top3_consensus":
        members = (
            ("densenet121", "resnet50", "swin_tiny")
            if code == "outlet_disjoint"
            else ("densenet121", "efficientnet_b0", "swin_tiny")
        )
        rows = []
        member_fakes = []
        for m_key in members:
            folds = ARCH_REGISTRY[m_key][code]["folds"]
            probs = [_score_tensor(m_key, code, f, tensor) for f in folds]
            p_fake = float(np.mean([p[1] for p in probs]))
            sd_fake = float(np.std([p[1] for p in probs])) if len(folds) > 1 else 0.0
            member_fakes.append(p_fake)
            rows.append({
                "Architecture": ARCH_REGISTRY[m_key]["label"],
                "Folds": len(folds),
                "P(Real)": round(1.0 - p_fake, 4),
                "P(Fake)": round(p_fake, 4),
                "Vote": "Fake" if p_fake >= 0.5 else "Real",
                "Fold spread": f"±{sd_fake:.3f}" if len(folds) > 1 else "Single split",
            })
        mean_fake = float(np.mean(member_fakes))
        mean_real = 1.0 - mean_fake
        verdict_html = _format_verdict_html(
            f"Top-3 consensus ({'Outlet-disjoint' if code == 'outlet_disjoint' else 'Random split'})",
            mean_real,
            mean_fake,
            f"Averaged across {', '.join(ARCH_REGISTRY[m]['label'] for m in members)}",
            std_fake=float(np.std(member_fakes)),
        )
        return verdict_html, {"Real": mean_real, "Fake": mean_fake}, pd.DataFrame(rows), res_html

    spec = ARCH_REGISTRY[arch_key]
    available_folds = spec[code]["folds"]
    if code == "outlet_disjoint" and fold_choice.startswith("Fold "):
        sel_folds = [int(fold_choice.split()[1])]
    else:
        sel_folds = available_folds

    rows = []
    fakes = []
    for f in sel_folds:
        p_real, p_fake = _score_tensor(arch_key, code, f, tensor)
        fakes.append(p_fake)
        held_out = ", ".join(FOLD_ASSIGNMENT[f]) if code == "outlet_disjoint" else "30% stratified test"
        rows.append({
            "Fold": f"Fold {f}",
            "Held-out outlets": held_out,
            "P(Real)": round(p_real, 4),
            "P(Fake)": round(p_fake, 4),
            "Vote": "Fake" if p_fake >= 0.5 else "Real",
        })

    mean_fake = float(np.mean(fakes))
    mean_real = 1.0 - mean_fake
    sd_fake = float(np.std(fakes)) if len(fakes) > 1 else None
    mode_tag = "Outlet-disjoint" if code == "outlet_disjoint" else "Random split"
    fold_tag = f"{len(sel_folds)}-fold ensemble" if len(sel_folds) > 1 else f"Fold {sel_folds[0]}"
    verdict_html = _format_verdict_html(
        f"{spec['label']}, {mode_tag} ({fold_tag})",
        mean_real,
        mean_fake,
        f"Model repository: {spec['repo_id']}",
        std_fake=sd_fake,
    )
    return verdict_html, {"Real": mean_real, "Fake": mean_fake}, pd.DataFrame(rows), res_html


def load_benchmark_tables() -> dict[str, pd.DataFrame]:
    """Load and format the benchmark CSV tables bundled in `space/data/`."""
    t1 = pd.read_csv(DATA_DIR / "table1_outlet_disjoint.csv").round(4)
    ceil = pd.read_csv(DATA_DIR / "table1b_ceiling.csv").round(4)
    comp = pd.read_csv(DATA_DIR / "complexity.csv").round(3)
    tier_raw = pd.read_csv(DATA_DIR / "table3_by_tier.csv")
    tier = (
        tier_raw.pivot_table(index="model", columns="tier", values="recall")
        .rename(columns={1: "Tier 1 (Real)", 2: "Tier 2 (Branded Fake)", 3: "Tier 3 (Unbranded XX)"})
        .reset_index()
        .round(4)
    )
    genre_raw = pd.read_csv(DATA_DIR / "table3_by_genre.csv")
    genre = (
        genre_raw.pivot_table(index="model", columns="news_genre", values="macro_f1")
        .reset_index()
        .round(4)
    )
    return {
        "table1": t1,
        "ceiling": ceil,
        "complexity": comp,
        "tier": tier,
        "genre": genre,
    }
