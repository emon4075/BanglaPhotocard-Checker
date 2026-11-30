---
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
  - efficientnet_b0
---

# EfficientNet-B0 — BanglaFakeCard Photocard Authenticity Classifier

Image-only Bengali news photocard authenticity classifier (**Real** vs. **Fake**) trained on the **BanglaFakeCard** corpus (3,962 photocards across 19 outlets; companion release for ICCIT 2026).

> **Interactive Demo:** Try this model alongside protocol explanations and side-by-side comparison in the **[BanglaPhotocard Checker Space](https://huggingface.co/spaces/emon4075/banglaphotocard-checker)**.

## Summary & Role in Benchmark

**#2** on Random Split (96.3% Acc, AUC 0.9944) and lightest benchmarked architecture (4.0M params, 0.40 GFLOPs). Included for the Random-Split top-3 showcase.

- **Architecture:** `efficientnet_b0` (CNN, `4.01M` parameters, `0.40` GFLOPs)
- **Input:** `224x224` RGB (`Resize(255)` -> `CenterCrop(224)` -> ImageNet normalization)
- **Labels:** `0 = Real` (Authentic), `1 = Fake` (Fabricated)
- **Weights included in this repository (`model.safetensors` + single-file `model.onnx`):**
  - `random` (folds: `[0]`)

## Benchmark Performance (ICCIT 2026)

| Protocol | Accuracy | Macro-F1 | Balanced Acc. | ROC-AUC | Notes |
|---|---|---|---|---|---|
| **Outlet-Disjoint (5-Fold CV)** | 0.654 | **0.639 ± 0.045** | 0.652 ± 0.029 | 0.717 ± 0.016 | 95% outlet bootstrap CI: `[0.531, 0.750]` |
| **Random Stratified (70/15/15)** | 0.9628 | 0.9628 | 0.9630 | 0.9944 | Seen-outlet shortcut ceiling (`Δ = 0.309`) |

### Why Outlet-Disjoint vs. Random Split Matters

In BanglaFakeCard, every outlet is either 100% Real or 100% Fake, and Real vs. Fake cards differ systematically in capture resolution. Under a stratified random split, models memorize outlet mastheads and resolution cues (a metadata-only classifier reading zero pixels gets `93.8%`, and a 16-bin colour histogram gets `82.6%`). Under **outlet-disjoint** evaluation—where entire parody pairs (`KK/BK`, `DS/DES`, `PA/PU`, `JM/JO`, `CH/CB`) are held out and `ResolutionJitter` is enforced during training—the colour-histogram floor is `0.682`.

### Outlet-Disjoint Per-Fold Breakdown

| Fold | Held-Out Outlets | Macro-F1 | Balanced Acc. | ROC-AUC |
|---|---|---|---|---|
| Fold 0 | KK, BK, ST, BS | 0.672 | 0.676 | 0.731 |
| Fold 1 | DS, DES, IT, GV | 0.647 | 0.648 | 0.701 |
| Fold 2 | PA, PU, RT, XX | 0.562 | 0.610 | 0.706 |
| Fold 3 | JM, JO, JG | 0.641 | 0.641 | 0.708 |
| Fold 4 | CH, CB, SM, MB | 0.671 | 0.684 | 0.736 |

### Credibility Tier Recall (Outlet-Disjoint)

| Credibility Tier | Recall | Description |
|---|---|---|
| **Tier 1 (Authentic)** | 0.665 | Verified authentic outlet cards |
| **Tier 2 (Branded Fake)** | 0.692 | Fabricated cards carrying consistent fake/parody branding |
| **Tier 3 (Unbranded Fake)** | 0.362 | Generic unbranded fabrications (`XX`, Fold 2 only) |

## Quick Usage

```python
from PIL import Image
from huggingface_hub import hf_hub_download
import importlib.util

# Download helper & run inference
inf_path = hf_hub_download("emon4075/banglafakecard-efficientnet-b0", "inference.py")
spec = importlib.util.spec_from_file_location("bfc_inf", inf_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

predictor = mod.BanglaFakeCardPredictor("emon4075/banglafakecard-efficientnet-b0", protocol="random")
result = predictor.predict(Image.open("photocard.jpg"))
print(result)
```

## Limitations & Responsible Use

- **Research benchmark only** — not suitable for automated content moderation or journalistic verification.
- Image-only models do **not** read Bengali headline text (OCR/multimodal fusion was excluded from this benchmark).
- Recall drops sharply on unbranded Tier-3 fabrications (`36.2%`), demonstrating reliance on visual branding conventions rather than factual truth.
- Dataset images are third-party copyrighted material and are **not** included here; request academic access via [Harvard Dataverse (DOI: 10.7910/DVN/W8K5BE)](https://doi.org/10.7910/DVN/W8K5BE).

## Citation

```bibtex
@misc{banglafakecard,
  author    = {Emon, Md Abdullah Al Mamun and Ali, Emran and Al Mahmud, Saad and Faruk, Omar and Fahim, Faysal and Alam Patwary, M. Jamshed},
  title     = {{BanglaFakeCard}: An {OCR}-Annotated Corpus of Authentic and Fabricated {Bengali} News Photocards},
  year      = {2026},
  publisher = {Harvard Dataverse},
  doi       = {10.7910/DVN/W8K5BE},
  url       = {https://doi.org/10.7910/DVN/W8K5BE}
}
```
