"""BanglaPhotocard Checker: local Gradio 6.3.0 application for BanglaFakeCard."""

from __future__ import annotations

import gradio as gr
import pandas as pd
from PIL import Image

import model_registry as R

CUSTOM_CSS = """
.bfc-masthead {
    padding: 4px 0 14px 0;
    border-bottom: 1px solid #e4e4e7;
    margin-bottom: 6px;
}
.bfc-eyebrow {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #71717a;
    margin-bottom: 4px;
}
.bfc-masthead h1 {
    margin: 0;
    font-size: 1.4rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #111113;
}
.bfc-masthead p {
    margin: 5px 0 0 0;
    font-size: 0.88rem;
    color: #3f3f46;
    line-height: 1.5;
}
.bfc-masthead a {
    color: #1d4e78;
    text-decoration: underline;
    text-underline-offset: 2px;
}
.bfc-toolbar {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 4px;
}
.bfc-section-code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #71717a;
    margin-top: 14px;
}
.bfc-section-head {
    margin: 2px 0 3px 0;
    font-size: 1rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: #111113;
}
.bfc-section-sub {
    margin: 0 0 8px 0;
    font-size: 0.85rem;
    color: #3f3f46;
    line-height: 1.5;
}
.bfc-empty-box {
    padding: 20px;
    border-radius: 6px;
    border: 1px solid #e4e4e7;
    background: #f8f8f9;
    color: #3f3f46;
    font-size: 0.88rem;
}
.bfc-empty-kicker {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #71717a;
    margin-bottom: 5px;
}
.bfc-diag-box {
    padding: 14px 16px;
    border-radius: 6px;
    border: 1px solid #e4e4e7;
    background: #ffffff;
    color: #111113;
}
.bfc-diag-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 0.84rem;
    font-weight: 600;
    margin-bottom: 8px;
}
.bfc-diag-dims {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11.5px;
    font-weight: 400;
    color: #71717a;
}
.bfc-scale-track {
    position: relative;
    display: grid;
    grid-template-columns: 44% 11% 45%;
    height: 8px;
    border-radius: 3px;
    background: #e4e4e7;
    margin: 8px 0 6px 0;
}
.bfc-scale-real { background: #bbf7d0; border-radius: 3px 0 0 3px; }
.bfc-scale-overlap { background: #fde68a; }
.bfc-scale-fake { background: #fecaca; border-radius: 0 3px 3px 0; }
.bfc-scale-pin {
    position: absolute;
    top: -4px;
    width: 3px;
    height: 16px;
    background: #111113;
    border-radius: 1px;
    transform: translateX(-50%);
}
.bfc-scale-labels {
    display: flex;
    justify-content: space-between;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 10.5px;
    color: #71717a;
    margin-bottom: 8px;
}
.bfc-diag-note { margin: 0; font-size: 0.82rem; color: #3f3f46; line-height: 1.5; }
.bfc-verdict-card {
    padding: 15px 17px;
    border-radius: 6px;
    border: 1px solid #e4e4e7;
    border-left-width: 3px;
    background: #ffffff;
}
.bfc-verdict-card.bfc-real { border-left-color: #15803d; }
.bfc-verdict-card.bfc-fake { border-left-color: #b91c1c; }
.bfc-verdict-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 6px;
}
.bfc-verdict-title {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: #71717a;
}
.bfc-verdict-badge {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    padding: 2px 7px;
    border-radius: 4px;
    border: 1px solid #e4e4e7;
    background: #f8f8f9;
    color: #3f3f46;
    font-size: 11px;
    font-weight: 500;
}
.bfc-verdict-card.bfc-real .bfc-verdict-badge.bfc-high {
    background: #f0fdf4;
    border-color: #bbf7d0;
    color: #14532d;
}
.bfc-verdict-card.bfc-fake .bfc-verdict-badge.bfc-high {
    background: #fef2f2;
    border-color: #fecaca;
    color: #7f1d1d;
}
.bfc-verdict-main {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    margin-bottom: 10px;
}
.bfc-verdict-label {
    font-size: 1.3rem;
    font-weight: 600;
    letter-spacing: -0.02em;
}
.bfc-verdict-card.bfc-real .bfc-verdict-label { color: #14532d; }
.bfc-verdict-card.bfc-fake .bfc-verdict-label { color: #7f1d1d; }
.bfc-verdict-score {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 1.3rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    color: #111113;
}
.bfc-split-labels {
    display: flex;
    justify-content: space-between;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11.5px;
    color: #3f3f46;
    margin-bottom: 4px;
}
.bfc-split-bar {
    position: relative;
    display: flex;
    height: 7px;
    border-radius: 3px;
    overflow: hidden;
    background: #e4e4e7;
    margin-bottom: 8px;
}
.bfc-split-real { background: #15803d; }
.bfc-split-fake { background: #b91c1c; }
.bfc-split-mid {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 1.5px;
    background: #ffffff;
}
.bfc-verdict-sub {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11.5px;
    color: #71717a;
}
.bfc-delta-strip {
    margin-top: 10px;
    padding: 9px 12px;
    border: 1px solid #e4e4e7;
    border-radius: 6px;
    background: #f8f8f9;
    font-size: 0.83rem;
    color: #3f3f46;
}
.guide-card {
    padding: 12px 14px;
    border-radius: 6px;
    border: 1px solid #e4e4e7;
    background: #f8f8f9;
}
.dark .bfc-masthead { border-bottom-color: #232d40; }
.dark .bfc-eyebrow,
.dark .bfc-section-code,
.dark .bfc-empty-kicker,
.dark .bfc-diag-dims,
.dark .bfc-scale-labels,
.dark .bfc-verdict-title,
.dark .bfc-verdict-sub { color: #8b96aa; }
.dark .bfc-masthead h1,
.dark .bfc-section-head,
.dark .bfc-verdict-score { color: #f3f4f6; }
.dark .bfc-masthead p,
.dark .bfc-section-sub,
.dark .bfc-diag-note,
.dark .bfc-split-labels { color: #c5cddb; }
.dark .bfc-masthead a { color: #7cb3e5; }
.dark .bfc-empty-box,
.dark .bfc-delta-strip,
.dark .guide-card {
    background: #131a27;
    border-color: #232d40;
    color: #c5cddb;
}
.dark .bfc-diag-box,
.dark .bfc-verdict-card {
    background: #0f1520;
    border-color: #232d40;
    color: #f3f4f6;
}
.dark .bfc-verdict-card.bfc-real { border-left-color: #22c55e; }
.dark .bfc-verdict-card.bfc-fake { border-left-color: #ef4444; }
.dark .bfc-verdict-card.bfc-real .bfc-verdict-label { color: #86efac; }
.dark .bfc-verdict-card.bfc-fake .bfc-verdict-label { color: #fca5a5; }
.dark .bfc-verdict-badge {
    background: #131a27;
    border-color: #232d40;
    color: #c5cddb;
}
.dark .bfc-verdict-card.bfc-real .bfc-verdict-badge.bfc-high {
    background: rgba(22, 163, 74, 0.12);
    border-color: rgba(34, 197, 94, 0.3);
    color: #86efac;
}
.dark .bfc-verdict-card.bfc-fake .bfc-verdict-badge.bfc-high {
    background: rgba(220, 38, 38, 0.12);
    border-color: rgba(239, 68, 68, 0.32);
    color: #fca5a5;
}
.dark .bfc-scale-track,
.dark .bfc-split-bar { background: #232d40; }
.dark .bfc-scale-real { background: rgba(34, 197, 94, 0.35); }
.dark .bfc-scale-overlap { background: rgba(245, 158, 11, 0.35); }
.dark .bfc-scale-fake { background: rgba(239, 68, 68, 0.35); }
.dark .bfc-scale-pin { background: #f3f4f6; }
.dark .bfc-split-mid { background: #0f1520; }
"""

DECISION_GUIDE_ROWS = [
    [
        "Card from a new or unfamiliar news outlet",
        "Outlet-disjoint",
        "DenseNet-121 (5-fold) or Top-3 consensus",
        "Holds out full parody pairs and trains with ResolutionJitter. Clears the 0.682 colour-histogram baseline.",
    ],
    [
        "Low cross-fold variance or ranking by ROC-AUC",
        "Outlet-disjoint",
        "ResNet-50 (5-fold)",
        "Lowest cross-fold standard deviation (0.048) and highest AUC (0.792). Tied with DenseNet-121 in macro-F1 (p = 0.966).",
    ],
    [
        "Comparing Vision Transformer vs. CNN behavior",
        "Outlet-disjoint",
        "Swin-Tiny (5-fold)",
        "Top transformer (0.677 macro-F1) with 75.7% recall on authentic cards.",
    ],
    [
        "Card from the 19 outlets in BanglaFakeCard",
        "Random split",
        "DenseNet-121 or EfficientNet-B0",
        "Reaches 96.3% to 97.1% accuracy, though 26.8 to 30.9 points depend on outlet mastheads and resolution.",
    ],
    [
        "Measuring how random splits inflate confidence",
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


def _section_header_html(code: str, title: str, subtitle: str) -> str:
    return (
        f"<div class='bfc-section-code'>{code}</div>"
        f"<div class='bfc-section-head'>{title}</div>"
        f"<p class='bfc-section-sub'>{subtitle}</p>"
    )


def _empty_prompt_html(message: str) -> str:
    return (
        "<div class='bfc-empty-box'>"
        "<div class='bfc-empty-kicker'>Ready for input</div>"
        f"<div>{message}</div>"
        "</div>"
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
        prompt_html = _empty_prompt_html(
            "Upload a Bengali news photocard on the left and click <b>Run inference</b>."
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
            <div class="bfc-masthead">
              <div class="bfc-eyebrow">BanglaFakeCard · ICCIT 2026 · Local PyTorch / Safetensors</div>
              <h1>BanglaPhotocard Checker</h1>
              <p>
                Image-only authenticity classifier for Bengali news photocards. Compare outlet-disjoint
                generalization (DenseNet-121, ResNet-50, Swin-Tiny) against the random-split ceiling
                (DenseNet-121, EfficientNet-B0, Swin-Tiny).
                <a href="https://doi.org/10.7910/DVN/W8K5BE" target="_blank">Dataset on Harvard Dataverse</a>
              </p>
            </div>
            """
        )
        with gr.Row(elem_classes=["bfc-toolbar"]):
            theme_btn = gr.Button(
                "Toggle light / dark",
                variant="secondary",
                size="sm",
                scale=0,
                min_width=160,
            )

        with gr.Tabs():
            with gr.Tab("Checker"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        image_input = gr.Image(
                            type="pil",
                            sources=["upload", "clipboard"],
                            label="Photocard input (PNG, JPG, or WebP)",
                            height=300,
                        )
                        with gr.Row():
                            predict_btn = gr.Button("Run inference", variant="primary", size="lg")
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
                        with gr.Accordion("Protocol notes", open=False):
                            protocol_guide = gr.Markdown(
                                value=R.protocol_guide_markdown(default_mode),
                            )

                    with gr.Column(scale=6):
                        verdict_html = gr.HTML(
                            value=_empty_prompt_html("Upload a Bengali news photocard on the left to run inference.")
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

            with gr.Tab("Benchmarks"):
                gr.HTML(
                    _section_header_html(
                        "Guide",
                        "Selecting a protocol and architecture",
                        "Match a protocol and architecture to whether the outlet appears in BanglaFakeCard.",
                    )
                )
                gr.Dataframe(
                    value=pd.DataFrame(
                        DECISION_GUIDE_ROWS,
                        columns=["Goal", "Protocol", "Model", "Rationale"],
                    ),
                    interactive=False,
                    wrap=True,
                )

                gr.HTML(
                    _section_header_html(
                        "Table 1",
                        "Outlet-disjoint leaderboard (5-fold cross-validation)",
                        "A 16-bin colour histogram reaches 0.682 macro-F1 on the same folds. Only "
                        "DenseNet-121 (0.697) and ResNet-50 (0.695) exceed it, and they are statistically "
                        "tied (<code>p = 0.966</code>).",
                    )
                )
                gr.Dataframe(value=tables["table1"], interactive=False)

                gr.HTML(
                    _section_header_html(
                        "Table 1b",
                        "Protocol comparison and shortcut gap (accuracy)",
                        "On a random split, a classifier reading only image width, height, and file size "
                        "(zero pixels read) reaches 93.8%, and neural models reach 92.2% to 97.1%. "
                        "Holding out outlets drops accuracy by 25.3 to 40.8 points.",
                    )
                )
                gr.Dataframe(value=tables["ceiling"], interactive=False)

                with gr.Row():
                    with gr.Column():
                        gr.HTML(
                            _section_header_html(
                                "Table 3a",
                                "Recall by credibility tier (outlet-disjoint)",
                                "Tier 1 holds authentic cards, Tier 2 holds branded satire outlets, and "
                                "Tier 3 holds unbranded generic fakes (<code>XX</code>, Fold 2). Every model loses "
                                "roughly half its recall when branding is absent.",
                            )
                        )
                        gr.Dataframe(value=tables["tier"], interactive=False)
                    with gr.Column():
                        gr.HTML(
                            _section_header_html(
                                "Table 2",
                                "Architecture complexity",
                                "Larger capacity does not translate to better unseen-outlet generalization: "
                                "DenseNet-121 (7.0M parameters) leads while ViT-B/16 (85.8M parameters) "
                                "trails by 0.128 macro-F1.",
                            )
                        )
                        gr.Dataframe(value=tables["complexity"], interactive=False)

                gr.HTML(
                    _section_header_html(
                        "Table 3b",
                        "Per-genre macro-F1 (outlet-disjoint)",
                        "International news (<code>INT</code>) is the most consistent genre across models "
                        "(0.664 to 0.721), while disaster (<code>DIS</code>) and politics (<code>POL</code>) are the hardest.",
                    )
                )
                gr.Dataframe(value=tables["genre"], interactive=False)

            with gr.Tab("Paper & Citation"):
                gr.HTML(
                    _section_header_html(
                        "Summary",
                        "Key empirical findings (IEEE ICCIT 2026)",
                        "Outlet-disjoint generalization findings, credibility tier effects, and benchmark scope.",
                    )
                )
                gr.Markdown(
                    """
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

        theme_btn.click(
            fn=None,
            js="""
            () => {
                const isDark = document.body.classList.toggle('dark');
                document.documentElement.classList.toggle('dark', isDark);
                try { localStorage.setItem('bfc-gradio-theme', isDark ? 'dark' : 'light'); } catch (e) {}
            }
            """,
        )
        demo.load(
            fn=None,
            js="""
            () => {
                try {
                    const saved = localStorage.getItem('bfc-gradio-theme');
                    const isDark = saved ? saved === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
                    document.body.classList.toggle('dark', isDark);
                    document.documentElement.classList.toggle('dark', isDark);
                } catch (e) {}
            }
            """,
        )

    return demo


demo = build_app()

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Monochrome(
            font=[gr.themes.GoogleFont("IBM Plex Sans"), "ui-sans-serif", "system-ui", "sans-serif"],
            font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
        ),
        css=CUSTOM_CSS,
    )
