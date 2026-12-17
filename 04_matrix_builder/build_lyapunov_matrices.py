#!/usr/bin/env python3
"""Historical principal-row matrix builder (not the homogeneous publication fields).
Use reconstruct_base_window.py for the publication matrices.

Each .dat file fixes A and stores rows over B.  The first four numeric columns are
    B, lambda1, lambda2, lambda3
and the published field is
    lambda_max(A,B) = max(lambda1, lambda2, lambda3).

The input may be either a ZIP archive or an extracted directory. TRACE files are
ignored.  The script validates omega and initial_state whenever those headers are
present and requires a common 100 x 1001 grid by default.
"""
from __future__ import annotations

import argparse
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

DATASETS = {
    "omega0p5_plus": dict(omega=0.5, ci=(2.0, 2.0, 0.0), source="omega0cinco.zip",
                           output="MatrizMaxLyapunov_omega0p5_CI_2_2_0_AxB.csv"),
    "omega1_plus": dict(omega=1.0, ci=(2.0, 2.0, 0.0), source="omega1.zip",
                         output="MatrizMaxLyapunov_omega1_CI_2_2_0_AxB.csv"),
    "omega2_plus": dict(omega=2.0, ci=(2.0, 2.0, 0.0), source="omega2.zip",
                         output="MatrizMaxLyapunov_omega2_CI_2_2_0_AxB.csv"),
    "omega0p5_minus": dict(omega=0.5, ci=(-2.0, -2.0, 0.0), source="omega0cincocuenca3.zip",
                            output="MatrizMaxLyapunov_omega0p5_CI_m2_m2_0_AxB.csv"),
    "omega1_minus": dict(omega=1.0, ci=(-2.0, -2.0, 0.0), source="omega1cuenca2.zip",
                          output="MatrizMaxLyapunov_omega1_CI_m2_m2_0_AxB.csv"),
    "omega2_minus": dict(omega=2.0, ci=(-2.0, -2.0, 0.0), source="omega2cuenca2.zip",
                          output="MatrizMaxLyapunov_omega2_CI_m2_m2_0_AxB.csv"),
}

A_FILE_RE = re.compile(r"_A_([A-Za-z0-9]+)_omega_([A-Za-z0-9]+)\.dat$", re.I)
HEADER_A_RE = re.compile(r"^#\s*A\s*=\s*([-+0-9.eE]+)\s*$", re.M)
HEADER_OMEGA_RE = re.compile(r"^#\s*omega\s*=\s*([-+0-9.eE]+)\s*$", re.M)
HEADER_CI_RE = re.compile(r"^#\s*initial_state\s*=\s*[\[(]?\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*[\])]?[\s]*$", re.M)


def token_float(s: str) -> float:
    return float(s.replace("menos", "-").replace("punto", "."))


def parse_filename(name: str) -> tuple[float, float]:
    m = A_FILE_RE.search(Path(name).name)
    if not m:
        raise ValueError(f"Cannot parse A/omega from filename: {name}")
    return token_float(m.group(1)), token_float(m.group(2))


def numeric_text_to_array(text: str, origin: str) -> np.ndarray:
    arr = np.loadtxt(io.StringIO(text), comments="#", dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < 4:
        raise ValueError(f"{origin}: expected at least four numeric columns")
    return arr


def header_values(text: str):
    ma = HEADER_A_RE.search(text)
    mw = HEADER_OMEGA_RE.search(text)
    mc = HEADER_CI_RE.search(text)
    A = float(ma.group(1)) if ma else None
    omega = float(mw.group(1)) if mw else None
    ci = tuple(float(mc.group(i)) for i in range(1, 4)) if mc else None
    return A, omega, ci


def iter_dat_texts(source: Path) -> Iterator[tuple[str, str]]:
    if source.is_dir():
        files = sorted(p for p in source.rglob("*.dat") if "trace" not in p.name.lower())
        for p in files:
            yield p.name, p.read_text(encoding="utf-8", errors="strict")
        return
    if source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source, "r") as zf:
            names = sorted(n for n in zf.namelist()
                           if n.lower().endswith(".dat") and "trace" not in Path(n).name.lower())
            for n in names:
                yield Path(n).name, zf.read(n).decode("utf-8", errors="strict")
        return
    raise FileNotFoundError(f"Input source not found or unsupported: {source}")


def build_matrix(source: Path, expected_omega: float, expected_ci: tuple[float,float,float],
                 expected_nA: int = 100, expected_nB: int = 1001):
    records = []
    for name, text in iter_dat_texts(source):
        try:
            A_file, w_file = parse_filename(name)
        except ValueError:
            continue
        A_hdr, w_hdr, ci_hdr = header_values(text)
        A = A_hdr if A_hdr is not None else A_file
        w = w_hdr if w_hdr is not None else w_file
        if not np.isclose(w, expected_omega, atol=1e-12, rtol=0):
            continue
        if ci_hdr is not None and not np.allclose(ci_hdr, expected_ci, atol=1e-12, rtol=0):
            continue
        arr = numeric_text_to_array(text, name)
        B = arr[:, 0]
        spectrum = arr[:, 1:4]
        if not np.all(np.isfinite(B)) or not np.all(np.isfinite(spectrum)):
            raise ValueError(f"{name}: non-finite B or Lyapunov spectrum")
        lam_max = np.max(spectrum, axis=1)
        records.append((float(A), B.copy(), lam_max, name))

    if not records:
        raise RuntimeError(f"No consistent .dat files found in {source}")
    records.sort(key=lambda r: r[0])
    A = np.array([r[0] for r in records], dtype=float)
    if np.any(np.diff(A) <= 0):
        raise ValueError(f"Duplicate/non-increasing A values in {source}")
    B = records[0][1]
    for _, Bj, _, name in records[1:]:
        if Bj.shape != B.shape or not np.allclose(Bj, B, atol=1e-12, rtol=0):
            raise ValueError(f"B grid mismatch in {name}")
    M = np.vstack([r[2] for r in records])
    if expected_nA and len(A) != expected_nA:
        raise ValueError(f"{source.name}: expected {expected_nA} A values, found {len(A)}")
    if expected_nB and len(B) != expected_nB:
        raise ValueError(f"{source.name}: expected {expected_nB} B values, found {len(B)}")
    return A, B, M


def save_csv(path: Path, A: np.ndarray, B: np.ndarray, M: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(M, index=A, columns=B)
    df.index.name = "A/B"
    df.to_csv(path, float_format="%.12g")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("../03_raw_lyapunov"))
    ap.add_argument("--output-dir", type=Path, default=Path("../05_matrices/rebuilt"))
    ap.add_argument("--dataset", choices=["all", *DATASETS], default="all")
    args = ap.parse_args()

    keys = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for key in keys:
        cfg = DATASETS[key]
        src = args.raw_dir / cfg["source"]
        A, B, M = build_matrix(src, cfg["omega"], cfg["ci"])
        out = args.output_dir / cfg["output"]
        save_csv(out, A, B, M)
        print(f"{key}: {src.name} -> {out.name}, shape={M.shape}, min={M.min():.12g}, max={M.max():.12g}")


if __name__ == "__main__":
    main()
