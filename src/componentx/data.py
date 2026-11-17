"""Data paths, loading of the raw tables and memory management."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd


HERE = os.path.dirname(os.path.abspath(__file__))

ROOT = os.path.dirname(os.path.dirname(HERE))

PARQUET_DIR = os.environ.get("COMPONENTX_PARQUET", os.path.join(ROOT, "data_parquet"))

CSV_DIR = os.path.join(ROOT, "data")

PROCESSED_DIR = os.environ.get("COMPONENTX_PROCESSED", os.path.join(ROOT, "processed"))

os.makedirs(PROCESSED_DIR, exist_ok=True)


def load(name: str) -> pd.DataFrame:
    """Load one table, preferring the Parquet cache over the CSV file."""
    pq = os.path.join(PARQUET_DIR, f"{name}.parquet")
    if os.path.exists(pq):
        import pyarrow.parquet as _pq
        df = _pq.read_table(pq).to_pandas(split_blocks=True, self_destruct=True)
    else:
        df = pd.read_csv(os.path.join(CSV_DIR, f"{name}.csv"))
        fl = df.select_dtypes("float64").columns
        df[fl] = df[fl].astype("float32")
    if "time_step" in df.columns:
        key = df["vehicle_id"].to_numpy(np.int64) * 10_000_000 + np.round(df["time_step"].to_numpy() * 10).astype(np.int64)
        if not (np.diff(key) > 0).all():  # sort only if needed (saves memory)
            df = df.sort_values(["vehicle_id", "time_step"], kind="stable").reset_index(drop=True)
    return df


def load_split(split: str):
    """Return (readouts, specifications, target) for 'train', 'validation' or 'test'."""
    ro = load(f"{split}_operational_readouts")
    spec = load(f"{split}_specifications")
    target = load("train_tte") if split == "train" else load(f"{split}_labels")
    return ro, spec, target


def free_memory():
    """Return unused memory to the operating system (malloc_trim on Linux, otherwise gc only)."""
    import gc, ctypes, sys
    gc.collect()
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass
