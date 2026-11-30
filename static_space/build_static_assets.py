"""Build static Space benchmark JSON data from `results/*.csv`."""

from __future__ import annotations

import json
import pathlib

import sys
import pandas as pd

STATIC_DIR = pathlib.Path(__file__).resolve().parent
HF_DIR = STATIC_DIR.parent
sys.path.insert(0, str(HF_DIR))

from _paths import resolve_results_dir  # noqa: E402

RESULTS_DIR = resolve_results_dir()


def main() -> None:
    data_dir = STATIC_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    t1 = pd.read_csv(RESULTS_DIR / "table1_outlet_disjoint.csv").round(4)
    ceil = pd.read_csv(RESULTS_DIR / "table1b_ceiling.csv").round(4)
    comp = pd.read_csv(RESULTS_DIR / "complexity.csv").round(3)
    tier = (
        pd.read_csv(RESULTS_DIR / "table3_by_tier.csv")
        .pivot_table(index="model", columns="tier", values="recall")
        .rename(columns={1: "Tier 1 (Real)", 2: "Tier 2 (Branded Fake)", 3: "Tier 3 (Unbranded XX)"})
        .reset_index()
        .round(4)
    )
    genre = (
        pd.read_csv(RESULTS_DIR / "table3_by_genre.csv")
        .pivot_table(index="model", columns="news_genre", values="macro_f1")
        .reset_index()
        .round(4)
    )

    payload = {
        "table1": t1.to_dict(orient="records"),
        "ceiling": ceil.to_dict(orient="records"),
        "complexity": comp.to_dict(orient="records"),
        "tier": tier.to_dict(orient="records"),
        "genre": genre.to_dict(orient="records"),
    }
    (data_dir / "benchmarks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {data_dir / 'benchmarks.json'}")


if __name__ == "__main__":
    main()
