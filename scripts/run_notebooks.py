"""Execute the analysis notebooks in order and store their outputs.

Usage:
    python scripts/run_notebooks.py [--threads N] [--timeout SECONDS] [--only 02a 03a ...]

The notebooks are executed in place, one after another, in a fresh kernel each. Results that rely on parallel
floating-point operations may differ slightly with the number of threads: the script prints the thread counts of
the BLAS and OpenMP libraries, and --threads N fixes them for the kernels. Temporary cell file names that
IPython prints in warnings are replaced by "<cell>", so that the stored outputs do not contain machine-specific
paths.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import platform
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    "00_data_audit", "01_problem_and_eda", "02a_preprocessing_features", "02b_feature_selection",
    "02c_class_imbalance", "02d_sensitivity", "03a_anomaly_detection", "03b_anomaly_variants",
    "04_survival_and_decision", "05_diagnosis",
]
CELL_PATH = re.compile(
    r"(?:[A-Za-z]:\\[^\s\"']*?\\|/[^\s\"']*?/)ipykernel_\d+[\\/]\d+\.py")


def clean_outputs(nb) -> int:
    """Replace temporary cell paths in text outputs; return the number of replacements."""
    n = 0
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            if "text" in out:
                new, k = CELL_PATH.subn("<cell>", out["text"])
                out["text"], n = new, n + k
            if out.get("output_type") == "error":
                tb = []
                for line in out.get("traceback", []):
                    new, k = CELL_PATH.subn("<cell>", line)
                    tb.append(new); n += k
                out["traceback"] = tb
        cell.metadata.pop("execution", None)
    return n


def thread_pools() -> str:
    """Thread counts of the BLAS/OpenMP libraries as loaded by numpy and scikit-learn."""
    try:
        import numpy  # noqa: F401
        import sklearn.ensemble  # noqa: F401
        from threadpoolctl import threadpool_info
    except ImportError:
        return "unknown (threadpoolctl not installed)"
    return ", ".join(f"{p['internal_api']} {p['num_threads']}" for p in threadpool_info())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--threads", type=int, default=None,
                    help="fix the BLAS/OpenMP threads of the kernels (default: library defaults)")
    ap.add_argument("--timeout", type=int, default=6 * 3600, help="timeout per cell in seconds")
    ap.add_argument("--only", nargs="*", help="notebook prefixes to run, e.g. 02a 04")
    args = ap.parse_args()

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    if args.threads:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = str(args.threads)
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src")] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
    os.environ.setdefault("MPLBACKEND", "module://matplotlib_inline.backend_inline")

    names = [n for n in NOTEBOOKS if not args.only or any(n.startswith(p) for p in args.only)]
    print(f"python {platform.python_version()}, logical CPUs {os.cpu_count()}, notebooks: {', '.join(names)}")
    print("thread pools:", thread_pools())
    for name in names:
        path = ROOT / "notebooks" / f"{name}.ipynb"
        nb = nbformat.read(path, as_version=4)
        t0 = time.time()
        client = NotebookClient(nb, timeout=args.timeout, kernel_name="python3", record_timing=False,
                                resources={"metadata": {"path": str(path.parent)}})
        try:
            client.execute()
        finally:
            n = clean_outputs(nb)
            nb.metadata.get("language_info", {}).pop("codemirror_mode", None)
            nbformat.write(nb, path)
        print(f"{name}: {time.time() - t0:.0f} s, {n} cell paths normalised", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
