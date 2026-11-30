"""BanglaPhotocard Checker: local Gradio 6.3.0 application for BanglaFakeCard."""

from __future__ import annotations

import gradio as gr
import pandas as pd
from PIL import Image

import model_registry as R

CUSTOM_CSS = """
.app-banner {
    padding: 20px 24px;
    border-radius: 14px;
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 62%, #0f766e 100%);
    color: #f8fafc;
    margin-bottom: 12px;
}
.app-banner h1 { margin: 0 0 6px 0; color: #ffffff; font-size: 1.55rem; }
.app-banner p { margin: 0; color: #dbeafe; font-size: 0.93rem; line-height: 1.5; }
.guide-card {
    padding: 12px 14px;
    border-radius: 10px;
    border: 1px solid #dbe2ea;
    background: #f8fafc;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.guide-card:hover {
    border-color: #cbd5e1;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
}
button, select {
    transition: transform 0.16s ease, box-shadow 0.18s ease, background 0.18s ease !important;
}
button:hover { transform: translateY(-1px); }
button:active { transform: translateY(0); }
@media (max-width: 640px) {
    .app-banner { padding: 14px 16px; }
    .app-banner h1 { font-size: 1.25rem; }
    .app-banner p { font-size: 0.85rem; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { transition-duration: 0.01ms !important; }
}
"""

DECISION_GUIDE_ROWS = [
    [
        "Checking a card from a new or unfamiliar outlet",
        "Outlet-disjoint",
        "DenseNet-121 (5-fold) or Top-3 consensus",
        "Holds out full parody pairs and trains with ResolutionJitter. Clears the 0.682 colour-histogram baseline.",
    ],
    [
        "Steady performance across unseen outlets or ranking by AUC",
        "Outlet-disjoint",
        "ResNet-50 (5-fold)",
        "Lowest cross-fold standard deviation (0.048) and highest AUC (0.792). Tied with DenseNet-121 in macro-F1 (p = 0.966).",
    ],
    [
        "Comparing transformer behavior against CNNs",
        "Outlet-disjoint",
        "Swin-Tiny (5-fold)",
        "Top transformer (0.677 macro-F1) with 75.7% recall on authentic cards.",
    ],
    [
        "Testing cards from the 19 outlets in BanglaFakeCard",
        "Random split",
        "DenseNet-121 or EfficientNet-B0",
        "Reaches 96.3% to 97.1% accuracy, though 26.8 to 30.9 points depend on outlet mastheads and resolution.",
    ],
    [
        "Inspecting how random splits inflate confidence",
        "Compare both",
        "All top-3 models",
        "Scores the same uploaded image under both protocols at once.",
    ],
]

BIBTEX_STR = """@misc{banglafakecard,
  author    = {Emon, Md Abdullah Al Mamun and Ali, Emran and Al Mahmud, Saad and Faruk, Omar and Fahim, Faysal and Alam Patwary, M. Jamshed},
  title     = {{BanglaFakeCard}: An {OCR}-Annotated Corpus of Authentic and Fabricated {Bengali} News Photocards},
  year      = {2026},
  publisher = {Harvard Dataverse},
  doi       = {10.7910/DVN/W8K5BE},
  url       = {https://doi.org/10.7910/DVN/W8K5BE}
}"""


def on_mode_change(mode_label: str):
    """Update architecture choices, fold selector visibility, and guide cards."""
    choices, default_choice = R.options_for_mode(mode_label)
    code = R.PROTOCOL_CODES[mode_label]
    fold_visible = code == "outlet_disjoint"
    return (
        gr.update(choices=choices, value=default_choice, interactive=(code != "compare")),
        gr.update(visible=fold_visible, value="5-fold ensemble"),
        R.protocol_guide_markdown(mode_label),
        R.model_cheat_sheet_markdown(mode_label, default_choice),
    )


def on_arch_change(mode_label: str, arch_label: str):
    """Update the architecture summary and fold selector visibility."""
    code = R.PROTOCOL_CODES[mode_label]
    arch_key = R.OPTION_KEY_MAP.get(arch_label, "densenet121")
    fold_visible = code == "outlet_disjoint" and arch_key != "top3_consensus"
    return (
        gr.update(visible=fold_visible),
        R.model_cheat_sheet_markdown(mode_label, arch_label),
    )


def handle_predict(
    image: Image.Image | None,
    mode_label: str,
    arch_label: str,
    fold_choice: str,
):
    """Validate input and return prediction cards, probability bar, breakdown table, and resolution notes."""
    if image is None:
        empty_df = pd.DataFrame(columns=["Status"])
        prompt_html = (
            "<div style='padding:24px 16px;border-radius:10px;border:1px dashed #cbd5e1;"
            "background:#f8fafc;color:#475569;text-align:center;'>"
            "Upload a Bengali news photocard on the left and click <b>Run check</b>."
            "</div>"
        )
        return prompt_html, {}, empty_df, ""
    return R.run_inference(image, mode_label, arch_label, fold_choice)


def build_app() -> gr.Blocks:
    tables = R.load_benchmark_tables()
    default_mode = R.PROTOCOL_CHOICES[0]
    init_choices, init_arch = R.options_for_mode(default_mode)

    with gr.Blocks(title="BanglaPhotocard Checker") as demo:
        gr.HTML(
            """
            <div class="app-banner">
              <h1>BanglaPhotocard Checker</h1>
              <p>
                Test Bengali news photocards with models from the BanglaFakeCard benchmark (ICCIT 2026).
                Compare outlet-disjoint generalization (DenseNet-121, ResNet-50, Swin-Tiny) against the
                random-split ceiling (DenseNet-121, EfficientNet-B0, Swin-Tiny).
                <a href="https://doi.org/10.7910/DVN/W8K5BE" target="_blank" style="color:#99f6e4;text-decoration:underline;">Dataset on Harvard Dataverse</a>
              </p>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("Photocard checker"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        image_input = gr.Image(
                            type="pil",
                            sources=["upload", "clipboard"],
                            label="Upload a Bengali news photocard (PNG, JPG, or WebP)",
                            height=310,
                        )
                        with gr.Row():
                            predict_btn = gr.Button("Run check", variant="primary", size="lg")
                            clear_btn = gr.ClearButton(
                                components=[image_input],
                                value="Clear",
                            )
                        mode_radio = gr.Radio(
                            choices=R.PROTOCOL_CHOICES,
                            value=default_mode,
                            label="Evaluation protocol",
                        )
                        with gr.Row():
                            arch_dropdown = gr.Dropdown(
                                choices=init_choices,
                                value=init_arch,
                                label="Architecture",
                            )
                            fold_dropdown = gr.Dropdown(
                                choices=[
                                    "5-fold ensemble",
                                    "Fold 0 (KK, BK, ST, BS)",
                                    "Fold 1 (DS, DES, IT, GV)",
                                    "Fold 2 (PA, PU, RT, XX)",
                                    "Fold 3 (JM, JO, JG)",
                                    "Fold 4 (CH, CB, SM, MB)",
                                ],
                                value="5-fold ensemble",
                                label="Fold",
                                visible=True,
                            )
                        arch_card = gr.Markdown(
                            value=R.model_cheat_sheet_markdown(default_mode, init_arch),
                            elem_classes=["guide-card"],
                        )
                        with gr.Accordion("How this protocol was evaluated", open=True):
                            protocol_guide = gr.Markdown(
                                value=R.protocol_guide_markdown(default_mode),
                            )

                    with gr.Column(scale=6):
                        verdict_html = gr.HTML(
                            value=(
                                "<div style='padding:24px 16px;border-radius:10px;border:1px dashed #cbd5e1;"
                                "background:#f8fafc;color:#475569;text-align:center;'>"
                                "Upload a photocard on the left to run a check."
                                "</div>"
                            )
                        )
                        prob_label = gr.Label(
                            num_top_classes=2,
                            label="Class probabilities",
                        )
                        breakdown_df = gr.Dataframe(
                            label="Fold and model breakdown",
                            interactive=False,
                            wrap=True,
                        )
                        resolution_html = gr.HTML(value="")

                mode_radio.change(
                    fn=on_mode_change,
                    inputs=[mode_radio],
                    outputs=[arch_dropdown, fold_dropdown, protocol_guide, arch_card],
                )
                arch_dropdown.change(
                    fn=on_arch_change,
                    inputs=[mode_radio, arch_dropdown],
                    outputs=[fold_dropdown, arch_card],
                )
                predict_btn.click(
                    fn=handle_predict,
                    inputs=[image_input, mode_radio, arch_dropdown, fold_dropdown],
                    outputs=[verdict_html, prob_label, breakdown_df, resolution_html],
                )
                image_input.change(
                    fn=handle_predict,
                    inputs=[image_input, mode_radio, arch_dropdown, fold_dropdown],
                    outputs=[verdict_html, prob_label, breakdown_df, resolution_html],
                )

            with gr.Tab("Model guide and results"):
                gr.Markdown(
                    "### Which model fits your image?\n"
                    "Match a protocol and architecture to what you are testing."
                )
                gr.Dataframe(
                    value=pd.DataFrame(
                        DECISION_GUIDE_ROWS,
                        columns=["Goal", "Protocol", "Model", "Notes"],
                    ),
                    interactive=False,
                    wrap=True,
                )

                gr.Markdown(
                    "### Outlet-disjoint leaderboard (5-fold cross-validation)\n"
                    "A 16-bin colour histogram reaches 0.682 macro-F1 on the same folds. Only "
                    "DenseNet-121 (0.697) and ResNet-50 (0.695) exceed it, and they are statistically "
                    "tied (`p = 0.966`)."
                )
                gr.Dataframe(value=tables["table1"], interactive=False)

                gr.Markdown(
                    "### Shortcut gap across protocols (accuracy)\n"
                    "On a random split, a classifier reading only image width, height, and file size "
                    "(zero pixels read) reaches 93.8%, and neural models reach 92.2% to 97.1%. "
                    "Holding out outlets drops accuracy by 25.3 to 40.8 points."
                )
                gr.Dataframe(value=tables["ceiling"], interactive=False)

                with gr.Row():
                    with gr.Column():
                        gr.Markdown(
                            "### Recall by credibility tier (outlet-disjoint)\n"
                            "Tier 1 holds authentic cards, Tier 2 holds branded satire outlets, and "
                            "Tier 3 holds unbranded generic fakes (`XX`, Fold 2). Every model loses "
                            "roughly half its recall when branding is absent."
                        )
                        gr.Dataframe(value=tables["tier"], interactive=False)
                    with gr.Column():
                        gr.Markdown(
                            "### Architecture complexity\n"
                            "Larger capacity does not translate to better unseen-outlet generalization: "
                            "DenseNet-121 (7.0M parameters) leads while ViT-B/16 (85.8M parameters) "
                            "trails by 0.128 macro-F1."
                        )
                        gr.Dataframe(value=tables["complexity"], interactive=False)

                gr.Markdown(
                    "### Per-genre macro-F1 (outlet-disjoint)\n"
                    "International news (`INT`) is the most consistent genre across models "
                    "(0.664 to 0.721), while disaster (`DIS`) and politics (`POL`) are the hardest."
                )
                gr.Dataframe(value=tables["genre"], interactive=False)

            with gr.Tab("About and citation"):
                gr.Markdown(
                    """
### Key findings from the benchmark (ICCIT 2026)

1. Every outlet in BanglaFakeCard is either 100% authentic or 100% fabricated. On a random split, models memorize mastheads and image resolution to reach 92.2% to 97.1% accuracy. Holding out full parody pairs (`KK/BK`, `DS/DES`, `PA/PU`, `JM/JO`, `CH/CB`) drops macro-F1 to 0.481 to 0.697.
2. Outlet-level bootstrap confidence intervals place the 0.682 colour-histogram baseline inside the 95% interval of seven of the eight tested models. Only ConvNeXt-Tiny sits outside that interval, and it sits below it.
3. Mean recall across all eight models is 66.0% on branded fakes (Tier 2) and 31.9% on unbranded fakes (Tier 3), showing that vision classifiers depend heavily on mastheads.
4. Removing `ResolutionJitter` drops ResNet-50 from 0.695 to 0.665 macro-F1 and more than doubles its cross-fold standard deviation from 0.048 to 0.115.
5. This tool covers image-only classification. Text extraction (OCR), multimodal fusion, and explainability methods are excluded from this benchmark.

### Hosted model repositories

- [`emon4075/banglafakecard-densenet121`](https://huggingface.co/emon4075/banglafakecard-densenet121): outlet-disjoint (folds 0 to 4) and random split (`safetensors` and `onnx`)
- [`emon4075/banglafakecard-resnet50`](https://huggingface.co/emon4075/banglafakecard-resnet50): outlet-disjoint (folds 0 to 4) (`safetensors` and `onnx`)
- [`emon4075/banglafakecard-swin-tiny`](https://huggingface.co/emon4075/banglafakecard-swin-tiny): outlet-disjoint (folds 0 to 4) and random split (`safetensors` and `onnx`)
- [`emon4075/banglafakecard-efficientnet-b0`](https://huggingface.co/emon4075/banglafakecard-efficientnet-b0): random split (fold 0) (`safetensors` and `onnx`)

### Dataset access and licensing

- Annotations, transcriptions, split files, and out-of-fold predictions are published under CC BY 4.0 on [Harvard Dataverse (DOI: 10.7910/DVN/W8K5BE)](https://doi.org/10.7910/DVN/W8K5BE).
- The 3,962 photocard images are available for academic and non-commercial research upon request because copyright in the cards remains with the originating news outlets.
- These models are research benchmarks and should not be used for automated moderation or fact-checking.
                    """
                )
                gr.Code(value=BIBTEX_STR, language=None, label="BibTeX citation")

    return demo


demo = build_app()

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="teal"),
        css=CUSTOM_CSS,
    )
