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
    margin-bottom: 10px;
}
.app-banner-title {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 6px;
}
.app-banner-badge {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.22);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    flex-shrink: 0;
}
.app-banner h1 { margin: 0; color: #ffffff; font-size: 1.55rem; }
.app-banner p { margin: 0; color: #dbeafe; font-size: 0.93rem; line-height: 1.5; }
.bfc-toolbar {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 8px;
}
.bfc-icon {
    width: 17px;
    height: 17px;
    flex-shrink: 0;
    vertical-align: -3px;
}
.bfc-verdict-icon {
    width: 24px;
    height: 24px;
}
.bfc-section-head {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 14px 0 2px 0;
    font-size: 1.05rem;
    font-weight: 700;
    color: #0f172a;
}
.bfc-section-sub {
    margin: 0 0 8px 0;
    font-size: 0.9rem;
    color: #475569;
    line-height: 1.5;
}
.bfc-empty-box {
    padding: 26px 16px;
    border-radius: 10px;
    border: 1px dashed #cbd5e1;
    background: #f8fafc;
    color: #475569;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
}
.bfc-empty-icon {
    width: 40px;
    height: 40px;
    border-radius: 10px;
    background: #eff6ff;
    color: #1d4ed8;
    display: flex;
    align-items: center;
    justify-content: center;
}
.bfc-diag-box {
    padding: 12px 14px;
    border-radius: 10px;
    border: 1px solid #dbe2ea;
    background: #f8fafc;
    color: #0f172a;
}
.bfc-diag-head {
    display: flex;
    align-items: center;
    gap: 7px;
    font-weight: 700;
    margin-bottom: 6px;
}
.bfc-diag-dims { margin: 0 0 6px 0; font-size: 0.9rem; }
.bfc-diag-note { margin: 0; font-size: 0.87rem; color: #334155; }
.bfc-verdict-card {
    padding: 16px 18px;
    border-radius: 10px;
    border: 2px solid #cbd5e1;
    transition: transform 0.16s ease, box-shadow 0.2s ease;
}
.bfc-verdict-card:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
}
.bfc-verdict-card.bfc-real {
    background: #ecfdf5;
    border-color: #10b981;
}
.bfc-verdict-card.bfc-fake {
    background: #fef2f2;
    border-color: #ef4444;
}
.bfc-verdict-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}
.bfc-verdict-title { font-size: 0.86rem; font-weight: 700; color: #334155; }
.bfc-verdict-badge {
    padding: 2px 9px;
    border-radius: 999px;
    color: #ffffff;
    font-size: 0.76rem;
    font-weight: 700;
}
.bfc-verdict-card.bfc-real .bfc-verdict-badge { background: #059669; }
.bfc-verdict-card.bfc-fake .bfc-verdict-badge { background: #dc2626; }
.bfc-verdict-main {
    display: flex;
    align-items: center;
    gap: 9px;
    font-size: 1.45rem;
    font-weight: 800;
    margin: 8px 0 4px 0;
    color: #0f172a;
}
.bfc-verdict-card.bfc-real .bfc-verdict-icon { color: #059669; }
.bfc-verdict-card.bfc-fake .bfc-verdict-icon { color: #dc2626; }
.bfc-verdict-probs { font-size: 0.88rem; color: #334155; }
.bfc-verdict-sub { font-size: 0.8rem; color: #475569; margin-top: 6px; }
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
.dark .app-banner {
    background: linear-gradient(135deg, #090e1a 0%, #152b47 62%, #0d5852 100%);
    border: 1px solid #1e293b;
}
.dark .bfc-section-head { color: #f1f5f9; }
.dark .bfc-section-sub { color: #cbd5e1; }
.dark .bfc-empty-box {
    background: #111927;
    border-color: #334155;
    color: #94a3b8;
}
.dark .bfc-empty-icon {
    background: #172554;
    color: #60a5fa;
}
.dark .bfc-diag-box,
.dark .guide-card {
    background: #111927;
    border-color: #263449;
    color: #f1f5f9;
}
.dark .bfc-diag-note { color: #cbd5e1; }
.dark .bfc-verdict-card.bfc-real {
    background: #06281e;
    border-color: #10b981;
}
.dark .bfc-verdict-card.bfc-fake {
    background: #2c0f14;
    border-color: #ef4444;
}
.dark .bfc-verdict-title,
.dark .bfc-verdict-probs { color: #cbd5e1; }
.dark .bfc-verdict-main { color: #f8fafc; }
.dark .bfc-verdict-sub { color: #94a3b8; }
.dark .bfc-verdict-card.bfc-real .bfc-verdict-icon { color: #34d399; }
.dark .bfc-verdict-card.bfc-fake .bfc-verdict-icon { color: #f87171; }
button, select {
    transition: transform 0.16s ease, box-shadow 0.18s ease, background 0.18s ease !important;
}
button:hover { transform: translateY(-1px); }
button:active { transform: translateY(0); }
@media (max-width: 640px) {
    .app-banner { padding: 14px 16px; }
    .app-banner h1 { font-size: 1.25rem; }
    .app-banner p { font-size: 0.85rem; }
    .bfc-verdict-main { font-size: 1.2rem; }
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


_SVG_SHIELD = (
    "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
    "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
    "<path d='M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z'/>"
    "<path d='m9 12 2 2 4-4'/>"
    "</svg>"
)

_SVG_EMPTY_IMAGE = (
    "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
    "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
    "<rect width='18' height='18' x='3' y='3' rx='2' ry='2'/>"
    "<circle cx='9' cy='9' r='2'/>"
    "<path d='m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21'/>"
    "</svg>"
)


def _svg_icon(paths: str) -> str:
    return (
        "<svg class='bfc-icon' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        f"stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>{paths}</svg>"
    )


def _section_header_html(paths: str, title: str, subtitle: str) -> str:
    return (
        f"<div class='bfc-section-head'>{_svg_icon(paths)}<span>{title}</span></div>"
        f"<p class='bfc-section-sub'>{subtitle}</p>"
    )


def _empty_prompt_html(message: str) -> str:
    return (
        "<div class='bfc-empty-box'>"
        f"<div class='bfc-empty-icon'>{_SVG_EMPTY_IMAGE}</div>"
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
            "Upload a Bengali news photocard on the left and click <b>Run check</b>."
        )
        return prompt_html, {}, empty_df, ""
    return R.run_inference(image, mode_label, arch_label, fold_choice)


def build_app() -> gr.Blocks:
    tables = R.load_benchmark_tables()
    default_mode = R.PROTOCOL_CHOICES[0]
    init_choices, init_arch = R.options_for_mode(default_mode)

    with gr.Blocks(title="BanglaPhotocard Checker") as demo:
        gr.HTML(
            f"""
            <div class="app-banner">
              <div class="app-banner-title">
                <span class="app-banner-badge">{_SVG_SHIELD}</span>
                <h1>BanglaPhotocard Checker</h1>
              </div>
              <p>
                Test Bengali news photocards with models from the BanglaFakeCard benchmark (ICCIT 2026).
                Compare outlet-disjoint generalization (DenseNet-121, ResNet-50, Swin-Tiny) against the
                random-split ceiling (DenseNet-121, EfficientNet-B0, Swin-Tiny).
                <a href="https://doi.org/10.7910/DVN/W8K5BE" target="_blank" style="color:#99f6e4;text-decoration:underline;">Dataset on Harvard Dataverse</a>
              </p>
            </div>
            """
        )
        with gr.Row(elem_classes=["bfc-toolbar"]):
            theme_btn = gr.Button(
                "Switch light / dark theme",
                variant="secondary",
                size="sm",
                scale=0,
                min_width=210,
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
                            value=_empty_prompt_html("Upload a photocard on the left to run a check.")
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
                gr.HTML(
                    _section_header_html(
                        "<line x1='4' x2='4' y1='21' y2='14'/><line x1='4' x2='4' y1='10' y2='3'/>"
                        "<line x1='12' x2='12' y1='21' y2='12'/><line x1='12' x2='12' y1='8' y2='3'/>"
                        "<line x1='20' x2='20' y1='21' y2='16'/><line x1='20' x2='20' y1='12' y2='3'/>"
                        "<line x1='2' x2='6' y1='14' y2='14'/><line x1='10' x2='14' y1='8' y2='8'/>"
                        "<line x1='18' x2='22' y1='16' y2='16'/>",
                        "Which model fits your image?",
                        "Match a protocol and architecture to what you are testing.",
                    )
                )
                gr.Dataframe(
                    value=pd.DataFrame(
                        DECISION_GUIDE_ROWS,
                        columns=["Goal", "Protocol", "Model", "Notes"],
                    ),
                    interactive=False,
                    wrap=True,
                )

                gr.HTML(
                    _section_header_html(
                        "<circle cx='12' cy='8' r='6'/><path d='M15.477 12.89 17 22l-5-3-5 3 1.523-9.11'/>",
                        "Outlet-disjoint leaderboard (5-fold cross-validation)",
                        "A 16-bin colour histogram reaches 0.682 macro-F1 on the same folds. Only "
                        "DenseNet-121 (0.697) and ResNet-50 (0.695) exceed it, and they are statistically "
                        "tied (<code>p = 0.966</code>).",
                    )
                )
                gr.Dataframe(value=tables["table1"], interactive=False)

                gr.HTML(
                    _section_header_html(
                        "<line x1='18' x2='18' y1='20' y2='10'/><line x1='12' x2='12' y1='20' y2='4'/>"
                        "<line x1='6' x2='6' y1='20' y2='14'/>",
                        "Shortcut gap across protocols (accuracy)",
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
                                "<path d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10'/>",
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
                                "<rect width='16' height='16' x='4' y='4' rx='2'/>"
                                "<rect width='6' height='6' x='9' y='9' rx='1'/>"
                                "<path d='M15 2v2'/><path d='M15 20v2'/><path d='M2 15h2'/>"
                                "<path d='M2 9h2'/><path d='M20 15h2'/><path d='M20 9h2'/>"
                                "<path d='M9 2v2'/><path d='M9 20v2'/>",
                                "Architecture complexity",
                                "Larger capacity does not translate to better unseen-outlet generalization: "
                                "DenseNet-121 (7.0M parameters) leads while ViT-B/16 (85.8M parameters) "
                                "trails by 0.128 macro-F1.",
                            )
                        )
                        gr.Dataframe(value=tables["complexity"], interactive=False)

                gr.HTML(
                    _section_header_html(
                        "<circle cx='12' cy='12' r='10'/><path d='M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20'/>"
                        "<path d='M2 12h20'/>",
                        "Per-genre macro-F1 (outlet-disjoint)",
                        "International news (<code>INT</code>) is the most consistent genre across models "
                        "(0.664 to 0.721), while disaster (<code>DIS</code>) and politics (<code>POL</code>) are the hardest.",
                    )
                )
                gr.Dataframe(value=tables["genre"], interactive=False)

            with gr.Tab("About and citation"):
                gr.HTML(
                    _section_header_html(
                        "<path d='M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z'/>"
                        "<path d='M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z'/>",
                        "Key findings from the benchmark (ICCIT 2026)",
                        "Summary of outlet-disjoint generalization findings, credibility tier effects, and benchmark scope.",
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
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="teal"),
        css=CUSTOM_CSS,
    )
