"""Selectively download required BanglaFakeCard checkpoints from Google Drive.

Downloads only the 18 best.ckpt and DONE files for the top-3 architectures under
both protocols (outlet_disjoint and random) into `checkpoints/`, avoiding a full
multi-gigabyte transfer of unused runs and optimizer states.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import sys

import gdown

from _paths import HERE, resolve_checkpoints_dir

REPO_ROOT = HERE.parent
DEFAULT_CKPT_DIR = resolve_checkpoints_dir()

# Verified Google Drive file IDs from the shared project checkpoints folder.
CHECKPOINT_FILES: list[tuple[str, str, int, str, str]] = [
    # (protocol, model, fold, best_ckpt_id, done_id)
    ("outlet_disjoint", "densenet121", 0, "1wSDRCmQwNPDA4peBhhDJY_7nNp8dkzSo", "1gx6wg0z8TXOwKgIxUxUrJ2c76KkaKxAe"),
    ("outlet_disjoint", "densenet121", 1, "1F8xus64PSO3U-BOwy8nbREPbik_Z78ol", "1C9E4ddIJpHLmJkfiaFOrwfuKH4VCWwE0"),
    ("outlet_disjoint", "densenet121", 2, "1lwGywKwWAhcE7vAFeRnymRrZfVDYI3YI", "18xc6akmQ3TFDbbICGL1OoEQ12DDiEEFo"),
    ("outlet_disjoint", "densenet121", 3, "1HnFoE0SgqX6A7QNjHLBR5xXejDyFdpwd", "1m-SLIjhly2R9j6PVdnbhEO5g2p4JOxgo"),
    ("outlet_disjoint", "densenet121", 4, "1UrqAprlU5J1QHEixNZVhqYoBH2pYIN76", "1j2WiNs_lu-Pctuq6ujMRcnwuhsiDkilj"),
    ("outlet_disjoint", "resnet50", 0, "1xA0G5nc9ubSkgjiFc6-ARY3PtL_FYHrx", "13GltQyyAxawjOntrcbaLyhlnwuQgsZ4b"),
    ("outlet_disjoint", "resnet50", 1, "1g1EGyIGbExXaawjFPcqYjFt5bZEG2G1g", "1EgWcSvV8doPXOykAJ_0crYlVOou9JdNo"),
    ("outlet_disjoint", "resnet50", 2, "1W4KPdhtqB47Fis51MFgEmW6TIcuulnJ7", "1EyS3_20OY8yoFNvwmX46a5XMozmC-sg7"),
    ("outlet_disjoint", "resnet50", 3, "1BQ3hiyoGhfkKBaXHZgadMAOPAT1gPCpa", "1h3MDfLO25YFTGvyiEpTllkP1RiBxlcjk"),
    ("outlet_disjoint", "resnet50", 4, "15Lq9bnZYukZXAWPaZHCzX6Yl32Q6JO59", "1gf2kMBSevV1W1wZlFjcg7IUAIM4Kzwvz"),
    ("outlet_disjoint", "swin_tiny", 0, "1FyWaKDhGT0Y1xVY1y-UT0N1gCDyjezrN", "1h_c4X_QiEMNxl0umEwAUHloZWg406-4w"),
    ("outlet_disjoint", "swin_tiny", 1, "1LXaBAb2-u7CC2-4r1l2bLGy_9aT3g5pX", "1Lw_02ZDXUnN-gwUKkxk7iFtyxJensnof"),
    ("outlet_disjoint", "swin_tiny", 2, "1nQhNK7pGTtQp83NJ_42CNxfdQwdfJbig", "15dBO6Pn7y2Xd5BqrbbOmRZhOs6vg6PZ9"),
    ("outlet_disjoint", "swin_tiny", 3, "1PMDxlWwBhNM050SZWQ8fEYIVtJXSCRxL", "1nHNEwgu8x5XLUwA9xDu2yZrE7yG20Eoy"),
    ("outlet_disjoint", "swin_tiny", 4, "1B4xgOwtt5NQ6NWMm4fkGMwAjRzlgnMXv", "1RbLNJpC20iQVvFJSHJRaGGUjPrddXG4g"),
    ("random", "densenet121", 0, "1Y-z3BlXqTTShxpaAdWukF5ji_Jrm1VHK", "1TDTtb4qYNNZBl3jElZIGjUIEK58US_FF"),
    ("random", "efficientnet_b0", 0, "1gy6nHZhTdOJTD7MRr8NADEG_xEdVq9sn", "1tvpVEw0oyP8LX1X2VXPdd2iiQWb1bFq_"),
    ("random", "swin_tiny", 0, "1SAtb6xJselkTlE6UrrTfQ6JQOjlOCJVJ", "157hQYrpw-ModQdGf5l5ix8XJkmFjnVU6"),
]


def _download_if_missing(file_id: str, dest: pathlib.Path, force: bool = False) -> None:
    """Download a single Google Drive file if absent or empty."""
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  [skip] {dest} ({dest.stat().st_size:,} bytes)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    url = f"https://drive.google.com/uc?id={file_id}"
    out = gdown.download(id=file_id, output=str(tmp), quiet=False, retries=3)
    if out is None or not tmp.exists() or tmp.stat().st_size == 0:
        raise RuntimeError(f"Failed to download Google Drive file {file_id} -> {dest}")
    tmp.replace(dest)
    print(f"  [ok]   {dest} ({dest.stat().st_size:,} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-dir", type=pathlib.Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    stale_dir = REPO_ROOT / "checkpoints_dl"
    if stale_dir.exists():
        print(f"Removing stale partial download folder: {stale_dir}")
        shutil.rmtree(stale_dir, ignore_errors=True)

    print(f"Downloading {len(CHECKPOINT_FILES)} checkpoint runs into {args.checkpoints_dir} ...")
    for protocol, model, fold, ckpt_id, done_id in CHECKPOINT_FILES:
        run_path = args.checkpoints_dir / protocol / model / f"fold{fold}"
        print(f"\n=== {protocol} / {model} / fold{fold} ===")
        _download_if_missing(ckpt_id, run_path / "best.ckpt", force=args.force)
        _download_if_missing(done_id, run_path / "DONE", force=args.force)

    print("\nAll 18 checkpoint runs downloaded cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
