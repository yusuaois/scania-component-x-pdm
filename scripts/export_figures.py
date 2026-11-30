"""Export the report figures from the stored notebook outputs.

Usage:
    python scripts/export_figures.py

Each figure is the first PNG output of the listed notebook cell (cell indices count all cells from 0). Run after
scripts/run_notebooks.py.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = {
    "fig1_survival.png": ("01_problem_and_eda", 11),
    "fig2_age_decoupling.png": ("02a_preprocessing_features", 32),
    "fig3_lifetime.png": ("04_survival_and_decision", 4),
    "fig4_cross_validation.png": ("04_survival_and_decision", 25),
}


def main() -> int:
    out = ROOT / "report" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for name, (nb_name, cell) in FIGURES.items():
        nb = json.loads((ROOT / "notebooks" / f"{nb_name}.ipynb").read_text(encoding="utf-8"))
        pngs = [o["data"]["image/png"] for o in nb["cells"][cell].get("outputs", [])
                if "image/png" in o.get("data", {})]
        if not pngs:
            raise SystemExit(f"{nb_name} cell {cell}: no PNG output")
        (out / name).write_bytes(base64.b64decode(pngs[0]))
        print(f"{name}: {nb_name} cell {cell}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
