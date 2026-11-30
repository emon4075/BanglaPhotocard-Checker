# BanglaPhotocard Checker

Hugging Face Space UI, local Gradio 6.3.0 app, and model export/publishing scripts for the **BanglaFakeCard** Bengali news photocard benchmark (IEEE ICCIT 2026).

- **Live Space (browser-side ONNX Runtime Web):** [emon4075/banglaphotocard-checker](https://huggingface.co/spaces/emon4075/banglaphotocard-checker)
- **Dataset (annotations CC BY 4.0; images restricted access):** [Harvard Dataverse (DOI: 10.7910/DVN/W8K5BE)](https://doi.org/10.7910/DVN/W8K5BE)

## Hosted Model Repositories

All four repositories include both `model.safetensors` and single-file opset-17 `model.onnx` weights alongside `config.json`, `metrics.json`, and `inference.py`:

| Repository | Protocols & Folds | Hub Link |
|---|---|---|
| DenseNet-121 | `outlet_disjoint` (folds 0 to 4) + `random` (fold 0) | [emon4075/banglafakecard-densenet121](https://huggingface.co/emon4075/banglafakecard-densenet121) |
| ResNet-50 | `outlet_disjoint` (folds 0 to 4) | [emon4075/banglafakecard-resnet50](https://huggingface.co/emon4075/banglafakecard-resnet50) |
| Swin-Tiny | `outlet_disjoint` (folds 0 to 4) + `random` (fold 0) | [emon4075/banglafakecard-swin-tiny](https://huggingface.co/emon4075/banglafakecard-swin-tiny) |
| EfficientNet-B0 | `random` (fold 0) | [emon4075/banglafakecard-efficientnet-b0](https://huggingface.co/emon4075/banglafakecard-efficientnet-b0) |

## Repository Layout

```text
.
├── static_space/              # Hugging Face Static Space (ONNX Runtime Web, client-side)
│   ├── index.html
│   ├── app.js
│   ├── styles.css
│   ├── data/benchmarks.json   # Benchmark tables embedded for the UI
│   └── build_static_assets.py
├── space/                     # Local Gradio 6.3.0 application (loads weights from HF Hub)
│   ├── app.py
│   ├── model_registry.py
│   ├── data/*.csv
│   └── requirements.txt
├── models/                    # Exported configs, metrics, inference.py, and Model Cards
├── download_checkpoints.py    # Selective Google Drive downloader for best.ckpt + DONE files
├── export_model.py            # Converts checkpoints to verified Safetensors + single-file ONNX
├── verify_local.py            # Parity, inference mode, and Gradio boot verification
└── push_to_hub.py             # Publishes model repos and Space via $env:HF_TOKEN
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Gradio 6.3.0 UI Locally

The Gradio app downloads weights lazily from Hugging Face Hub on first inference (or reads local `models/` if present):

```bash
python space/app.py
```

### 3. Re-Export or Publish Weights (Optional)

```bash
# Download the 18 checkpoints from Google Drive into ./checkpoints
python download_checkpoints.py

# Export verified Safetensors + ONNX weights, configs, and Model Cards into ./models
python export_model.py

# Run local verification tests
python verify_local.py

# Publish to Hugging Face Hub (pass your write token via HF_TOKEN)
export HF_TOKEN="hf_..."
python push_to_hub.py --username emon4075 --space-sdk static --wait-space
```

## Evaluation Context

In **BanglaFakeCard** (3,962 photocards across 19 outlets), every outlet is either 100% authentic or 100% fabricated, and the two classes differ systematically in image resolution. Under a 70/15/15 random split, models reach 92.2% to 97.1% accuracy by learning outlet mastheads and image size. Under 5-fold **outlet-disjoint** cross-validation (holding out complete parody pairs per fold with `ResolutionJitter`), top macro-F1 reaches 0.677 to 0.697, near the 0.682 colour-histogram baseline. The Space lets users inspect both protocols side by side.

## Licence

Code in this repository is MIT licensed. Dataset annotations, transcriptions, and splits are CC BY 4.0; the underlying photocard images remain under third-party outlet copyright and are not redistributed here.
