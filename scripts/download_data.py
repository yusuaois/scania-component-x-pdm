"""Download the SCANIA Component X dataset (Version 3) from the Swedish National Data Service.

Usage:
    python scripts/download_data.py [--parquet] [--force]

The nine CSV files are written to data/. With --parquet, a Parquet copy with compact dtypes is written to
data_parquet/; the notebooks read Parquet when it is available, which is faster and needs less memory.

Dataset: Lindgren, T., Steinert, O., Andersson Reyna, O., Kharazian, Z., & Magnússon, S. (2025). SCANIA Component X
Dataset (Version 3). Scania CV AB. https://doi.org/10.5878/bnh5-ka77, licensed under CC BY 4.0.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://api.researchdata.se/dataset/2024-34/3/file/data/"
FILES = [
    "train_operational_readouts", "train_specifications", "train_tte",
    "validation_operational_readouts", "validation_specifications", "validation_labels",
    "test_operational_readouts", "test_specifications", "test_labels",
]


def download(name: str, dest: Path, force: bool) -> None:
    if dest.exists() and not force:
        print(f"{dest.name}: present, skipped")
        return
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(BASE + f"{name}.csv") as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r{dest.name}: {done / total:6.1%} of {total / 2**20:.0f} MiB", end="", flush=True)
    if total and done != total:
        tmp.unlink()
        raise RuntimeError(f"{dest.name}: incomplete download ({done} of {total} bytes)")
    shutil.move(tmp, dest)
    print(f"\r{dest.name}: {done / 2**20:.1f} MiB")


def to_parquet(src: Path, dest: Path) -> None:
    import pandas as pd
    df = pd.read_csv(src)
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    for c in df.select_dtypes("int64").columns:
        df[c] = pd.to_numeric(df[c], downcast="integer")
    df.to_parquet(dest, index=False)
    print(f"{dest.name}: {len(df):,} rows")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--parquet", action="store_true", help="also write a Parquet copy to data_parquet/")
    ap.add_argument("--force", action="store_true", help="download again even if a file exists")
    args = ap.parse_args()
    (ROOT / "data").mkdir(exist_ok=True)
    for name in FILES:
        download(name, ROOT / "data" / f"{name}.csv", args.force)
    if args.parquet:
        (ROOT / "data_parquet").mkdir(exist_ok=True)
        for name in FILES:
            to_parquet(ROOT / "data" / f"{name}.csv", ROOT / "data_parquet" / f"{name}.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
