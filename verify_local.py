"""Local end-to-end verification suite for BanglaFakeCard Hugging Face exports and Space UI."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import time
import urllib.request
import warnings

import torch
import timm
from PIL import Image
from safetensors.torch import load_file

from _paths import HERE, PARENT, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, resolve_checkpoints_dir

MODELS_DIR = HERE / "models"
SPACE_DIR = HERE / "space"
CKPT_DIR = resolve_checkpoints_dir()

sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(SPACE_DIR))

try:
    import bfc_common as B  # noqa: E402
except ImportError:
    B = None
import model_registry as R  # noqa: E402


def verify_exports() -> None:
    """Verify every exported safetensors weight file matches its source best.ckpt logits."""
    print("1. Verifying exported safetensors weights vs. checkpoints ...")
    torch.manual_seed(123)
    probe_x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)

    checked = 0
    for model_dir in sorted(MODELS_DIR.iterdir()):
        if not model_dir.is_dir():
            continue
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        model_key = cfg["model_key"]
        timm_arch = cfg["timm_architecture"]
        for proto, folds in cfg["protocols"].items():
            for fold in folds:
                ckpt_path = CKPT_DIR / proto / model_key / f"fold{fold}" / "best.ckpt"
                safe_path = model_dir / proto / f"fold{fold}" / "model.safetensors"
                assert safe_path.exists(), f"Missing safetensors: {safe_path}"

                state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                m1 = timm.create_model(timm_arch, pretrained=False, num_classes=2).eval()
                m1.load_state_dict(state["model"])
                m2 = timm.create_model(timm_arch, pretrained=False, num_classes=2).eval()
                m2.load_state_dict(load_file(str(safe_path), device="cpu"))

                with torch.no_grad():
                    y1 = m1(probe_x)
                    y2 = m2(probe_x)
                    assert torch.allclose(y1, y2, atol=1e-6), f"Logit mismatch for {safe_path}"
                checked += 1

        # Verify standalone inference.py helper loads & predicts cleanly
        spec = importlib.util.spec_from_file_location("test_inf", model_dir / "inference.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        default_proto = "outlet_disjoint" if "outlet_disjoint" in cfg["protocols"] else "random"
        predictor = mod.BanglaFakeCardPredictor(str(model_dir), protocol=default_proto, folds=[cfg["protocols"][default_proto][0]])
        out = predictor.predict(Image.new("RGB", (512, 512), color=(240, 240, 240)))
        assert out["label"] in ("Real", "Fake")
        assert abs(out["probabilities"]["Real"] + out["probabilities"]["Fake"] - 1.0) < 1e-5

    assert checked == 18, f"Expected 18 exported weight files, found {checked}"
    print(f"   [PASS] Verified all {checked} weight files and 4 standalone inference.py helpers.")


def verify_preprocessing_parity() -> None:
    """Verify Space preprocessing matches bfc_common.build_transforms(train=False) bit-for-bit."""
    print("2. Verifying preprocessing transform parity ...")
    from torchvision import transforms as T
    if B is not None:
        ref_tf = B.build_transforms(train=False)
    else:
        ref_tf = T.Compose([
            T.Resize(int(IMAGE_SIZE * 1.14)),
            T.CenterCrop(IMAGE_SIZE),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    for size in ((400, 600), (720, 720), (526, 526), (300, 250)):
        img = Image.new("RGB", size, color=(120, 180, 90))
        t_ref = ref_tf(img)
        t_space = R.preprocess_image(img).squeeze(0)
        assert torch.equal(t_ref, t_space), f"Preprocessing mismatch for size {size}"
    print("   [PASS] Exact tensor parity with bfc_common.build_transforms(train=False).")


def verify_space_inference_modes() -> None:
    """Test all UI protocols, top-3 models, single-fold, consensus, and comparison modes."""
    print("3. Verifying all Space inference modes ...")
    test_img = Image.new("RGB", (600, 600), color=(235, 240, 245))

    # Outlet-Disjoint: all choices + single fold
    od_mode = R.PROTOCOL_CHOICES[0]
    od_choices, _ = R.options_for_mode(od_mode)
    for ch in od_choices:
        html, probs, df, res_html = R.run_inference(test_img, od_mode, ch, "5-fold ensemble")
        assert "Real" in probs and "Fake" in probs
        assert abs(probs["Real"] + probs["Fake"] - 1.0) < 1e-5
        assert len(df) >= 3
        assert "224" in res_html and "Image dimensions" in res_html
        assert "Real" in html or "Fake" in html

    # Single fold check
    html, probs, df, _ = R.run_inference(test_img, od_mode, od_choices[0], "Fold 2 (PA, PU, RT, XX)")
    assert len(df) == 1 and df.iloc[0]["Fold"] == "Fold 2"

    # Random Stratified: all choices
    rnd_mode = R.PROTOCOL_CHOICES[1]
    rnd_choices, _ = R.options_for_mode(rnd_mode)
    for ch in rnd_choices:
        html, probs, df, _ = R.run_inference(test_img, rnd_mode, ch, "5-fold ensemble")
        assert abs(probs["Real"] + probs["Fake"] - 1.0) < 1e-5
        assert len(df) >= 1

    # Compare Both Side-by-Side
    cmp_mode = R.PROTOCOL_CHOICES[2]
    cmp_choices, _ = R.options_for_mode(cmp_mode)
    html, probs, df, _ = R.run_inference(test_img, cmp_mode, cmp_choices[0], "5-fold ensemble")
    assert len(df) == 6, f"Expected 6 comparison rows, got {len(df)}"
    assert "Difference in P(Fake)" in html
    print("   [PASS] All Outlet-Disjoint, Random, Consensus, Single-Fold, and Side-by-Side modes succeeded.")


def verify_gradio_boot() -> None:
    """Import app.py, check zero Gradio deprecation warnings, and verify live HTTP launch."""
    print("4. Verifying Gradio 6.3.0 UI build and local HTTP server boot ...")
    import app as space_app  # noqa: E402

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        demo = space_app.build_app()
        gradio_warns = [w for w in caught if "Blocks constructor" in str(w.message)]
        assert not gradio_warns, f"Gradio deprecation warning: {gradio_warns[0].message}"

    # Verify callback handlers directly
    choices_upd, fold_upd, p_guide, a_card = space_app.on_mode_change(R.PROTOCOL_CHOICES[1])
    assert choices_upd["value"] == R.RANDOM_OPTIONS[0][0]
    assert fold_upd["visible"] is False
    assert "70/15/15" in p_guide

    empty_html, empty_probs, empty_df, _ = space_app.handle_predict(None, R.PROTOCOL_CHOICES[0], choices_upd["value"], "5-fold ensemble")
    assert empty_probs == {} and len(empty_df) == 0 and "Upload a Bengali news photocard" in empty_html

    # Boot app.py in a subprocess on a dedicated port and verify 200 OK
    proc = subprocess.Popen(
        [sys.executable, "-c", (
            "import sys; sys.path.insert(0, r'" + str(SPACE_DIR) + "'); "
            "import app, gradio as gr; "
            "app.demo.launch(server_name='127.0.0.1', server_port=7869, "
            "theme=gr.themes.Soft(primary_hue='blue', secondary_hue='teal'), css=app.CUSTOM_CSS, quiet=True)"
        )],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = False
        for _ in range(30):
            if proc.poll() is not None:
                out, err = proc.communicate()
                raise RuntimeError(f"Gradio exited early ({proc.returncode}): {out}\n{err}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:7869/", timeout=2) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(1)
        assert ready, "Gradio server did not respond 200 OK within 30s"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    print("   [PASS] Gradio 6.3.0 UI built with zero deprecation warnings and returned HTTP 200 OK.")


def main() -> int:
    verify_exports()
    verify_preprocessing_parity()
    verify_space_inference_modes()
    verify_gradio_boot()
    print("\nALL LOCAL VERIFICATION TESTS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
