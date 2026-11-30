"""Publish exported BanglaFakeCard models and Gradio Space to Hugging Face Hub.

Reads credentials from the HF_TOKEN environment variable (or cached local
huggingface-cli login). Never hardcode tokens inside source files.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

from huggingface_hub import HfApi

from _paths import HERE

MODEL_REPOS: dict[str, str] = {
    "densenet121": "banglafakecard-densenet121",
    "resnet50": "banglafakecard-resnet50",
    "swin_tiny": "banglafakecard-swin-tiny",
    "efficientnet_b0": "banglafakecard-efficientnet-b0",
}
SPACE_NAME = "banglaphotocard-checker"


def _get_api() -> HfApi:
    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    try:
        who = api.whoami()
        print(f"Authenticated on Hugging Face Hub as: {who.get('name', 'unknown')}")
    except Exception as exc:
        raise RuntimeError(
            "Hugging Face authentication failed. Set $env:HF_TOKEN or run `huggingface-cli login`."
        ) from exc
    return api


def push_models(api: HfApi, username: str, models_dir: pathlib.Path, selected: list[str]) -> list[str]:
    urls = []
    for key in selected:
        local_dir = models_dir / key
        if not local_dir.is_dir():
            raise FileNotFoundError(f"Exported model directory not found: {local_dir}")
        repo_id = f"{username}/{MODEL_REPOS[key]}"
        print(f"\n--- Uploading model {key} -> {repo_id} ---")
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {key} safetensors weights, config, metrics, and model card",
        )
        url = f"https://huggingface.co/{repo_id}"
        print(f"  Model live at: {url}")
        urls.append(url)
    return urls


def push_space(api: HfApi, username: str, space_dir: pathlib.Path, space_sdk: str = "static") -> str:
    if not space_dir.is_dir():
        raise FileNotFoundError(f"Space directory not found: {space_dir}")
    repo_id = f"{username}/{SPACE_NAME}"
    print(f"\n--- Uploading Space ({space_sdk}) -> {repo_id} ---")
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk=space_sdk, exist_ok=True)
    api.upload_folder(
        folder_path=str(space_dir),
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=["__pycache__/*", "*.pyc", ".gradio/*", "build_static_assets.py"],
        delete_patterns=["examples/*", "style.css"] if space_sdk == "static" else ["examples/*"],
        commit_message=f"Update BanglaPhotocard Checker ({space_sdk} SDK)",
    )
    url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"  Space live at: {url}")
    return url


def wait_for_space_running(api: HfApi, username: str, timeout_s: int = 300) -> str:
    repo_id = f"{username}/{SPACE_NAME}"
    deadline = time.time() + timeout_s
    last_stage = None
    while time.time() < deadline:
        rt = api.get_space_runtime(repo_id=repo_id)
        stage = getattr(rt, "stage", "UNKNOWN")
        if stage != last_stage:
            print(f"  Space runtime stage: {stage}")
            last_stage = stage
        if stage == "RUNNING":
            return stage
        if stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"}:
            raise RuntimeError(f"Space entered error stage: {stage}")
        time.sleep(10)
    return last_stage or "TIMEOUT"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", default="emon4075")
    parser.add_argument("--models-dir", type=pathlib.Path, default=HERE / "models")
    parser.add_argument("--space-dir", type=pathlib.Path, default=HERE / "static_space")
    parser.add_argument("--space-sdk", default="static", choices=["static", "gradio"])
    parser.add_argument("--models", nargs="*", default=list(MODEL_REPOS.keys()), choices=list(MODEL_REPOS.keys()))
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--skip-space", action="store_true")
    parser.add_argument("--wait-space", action="store_true", help="Poll Space runtime until RUNNING")
    args = parser.parse_args()

    api = _get_api()
    if not args.skip_models:
        push_models(api, args.username, args.models_dir, args.models)
    if not args.skip_space:
        push_space(api, args.username, args.space_dir, space_sdk=args.space_sdk)
        if args.wait_space:
            print("\nPolling Hugging Face Space build status...")
            final_stage = wait_for_space_running(api, args.username)
            print(f"Final Space stage: {final_stage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
