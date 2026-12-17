import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time

# Controlled BLAS/OpenMP threading. Parallelism is handled across A values.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from dataclasses import asdict, dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.integrate import solve_ivp


"""
Duffing5_canonical.py
=====================

Canonical, parameterized implementation of the Duffing5 family used for the
Lyapunov-map calculations.  The six production runs differ only in forcing
frequency and initial condition:

    omega in {0.5, 1.0, 2.0}
    z0 in {(2,2,0), (-2,-2,0)}

The numerical field written to each .dat file ALWAYS uses the base observation
window ``t_obs`` (126 by default).  Longer windows (2*t_obs and 4*t_obs by
default) are validation controls only; they must never replace the base field
values.  This separation prevents a validation subgrid from contaminating a
nominally homogeneous finite-time Lyapunov map.

The first three numerical columns after B are therefore the canonical ordered
QR Lyapunov estimates used downstream to construct the maximum-Lyapunov
matrices.
"""


# ============================================================
# CONFIGURACION
# ============================================================


@dataclass(frozen=True)
class IntegratorConfig:
    method: str = "DOP853"
    rtol: float = 1e-9
    atol: float = 1e-12
    max_step: float = 0.05


@dataclass(frozen=True)
class QRConfig:
    dt_qr: float = 0.1
    ortho_tol: float = 1e-10
    reqr_every: int = 0
    eps: float = 1e-30


@dataclass(frozen=True)
class ValidationConfig:
    enabled: bool = True
    divergence_tol: float = 1e-6
    zero_tol: float = 1e-4
    convergence_tol: float = 5e-4
    windows: Tuple[int, ...] = (1, 2, 4)
    require_convergence_for_accept: bool = True
    require_zero_for_accept: bool = True
    validate_policy: str = "subset"  # subset | all | none
    validate_A_stride: int = 20
    validate_B_stride: int = 200
    trace_policy: str = "subset"  # subset | all | none
    trace_A_stride: int = 20
    trace_B_stride: int = 200
    force_edge_points: bool = True


@dataclass(frozen=True)
class SelectionConfig:
    A_indices: Optional[Tuple[int, ...]] = None
    B_window: Optional[Tuple[float, float]] = None


@dataclass(frozen=True)
class Config:
    profile: str = "publication"  # exploratory | publication

    # malla
    A_min: float = 0.0
    A_max: float = 0.5
    nA: int = 100

    B_min: float = 0.0
    B_max: float = 50.0
    dB: float = 0.05

    # sistema
    omega: float = 1.0
    initial_state: Tuple[float, float, float] = (2.0, 2.0, 0.0)

    # tiempos
    t_trans: float = 63.0
    t_obs: float = 126.0

    # control numerico separado
    transient_integrator: IntegratorConfig = field(default_factory=IntegratorConfig)
    lyap_integrator: IntegratorConfig = field(default_factory=IntegratorConfig)
    qr: QRConfig = field(default_factory=QRConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)

    # ejecucion
    mode: str = "cell"  # cell | continuation
    n_workers: int = min(8, max(os.cpu_count() or 1, 1))
    print_every_B: int = 200
    resume: bool = True

    # salida
    out_dir: str = "salidas_duffing5_canonical"
    prefix: str = "EspectroLEduffing5"
    write_json_metadata: bool = True
    write_postvalidation_summary: bool = True


CFG = Config()


# ============================================================
# UTILIDADES GENERALES
# ============================================================

TWO_PI = 2.0 * math.pi


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)



def decimal_token(x: float, ndigits: int = 6) -> str:
    s = f"{x:.{ndigits}f}"
    return s.replace(".", "punto").replace("-", "menos")



def build_grid_A_npoints(vmin: float, vmax: float, npoints: int) -> np.ndarray:
    if npoints < 2:
        raise ValueError("nA debe ser >= 2")
    vals = np.linspace(vmin, vmax, npoints, dtype=float)
    return np.round(vals, decimals=12)



def build_grid_B(vmin: float, vmax: float, dv: float) -> np.ndarray:
    if dv <= 0.0:
        raise ValueError("dB debe ser positivo")
    n = int(round((vmax - vmin) / dv))
    vals = vmin + dv * np.arange(n + 1, dtype=float)
    decimals = max(0, int(round(-math.log10(dv))) + 2) if dv < 1 else 8
    return np.round(vals, decimals=decimals)



def filter_A_indices(A_values: np.ndarray, selection: SelectionConfig) -> Tuple[np.ndarray, np.ndarray]:
    idx_full = np.arange(len(A_values), dtype=int)
    if selection.A_indices is None:
        return idx_full, A_values
    wanted = sorted(set(int(i) for i in selection.A_indices if 0 <= int(i) < len(A_values)))
    idx = np.array(wanted, dtype=int)
    return idx, A_values[idx]



def filter_B_values(B_values: np.ndarray, selection: SelectionConfig) -> np.ndarray:
    if selection.B_window is None:
        return B_values
    bmin, bmax = selection.B_window
    mask = (B_values >= min(bmin, bmax)) & (B_values <= max(bmin, bmax))
    return B_values[mask]



def parse_last_B_from_file(path: str) -> Optional[float]:
    if not os.path.exists(path):
        return None
    last_b = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if not parts:
                continue
            try:
                last_b = float(parts[0])
            except ValueError:
                continue
    return last_b



def script_sha256() -> str:
    try:
        with open(__file__, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return "unknown"



def metadata_dict(cfg: Config, nA_eff: int, nB_eff: int) -> Dict:
    return {
        "profile": cfg.profile,
        "system": "Duffing autonomo 3D en R^2 x S^1",
        "basin_note": (
            "Se trabaja con una sola condicion inicial base; el espectro se estima "
            "por la cuenca seleccionada por esa condicion inicial."
        ),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "script_sha256": script_sha256(),
        "nA_effective": nA_eff,
        "nB_effective": nB_eff,
        "config": asdict(cfg),
    }



def write_metadata_file(cfg: Config, nA_eff: int, nB_eff: int) -> None:
    if not cfg.write_json_metadata:
        return
    ensure_dir(cfg.out_dir)
    path = os.path.join(cfg.out_dir, "run_metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata_dict(cfg, nA_eff, nB_eff), f, indent=2, ensure_ascii=False)


# ============================================================
# SISTEMA Y JACOBIANO
# ============================================================


def _theta_mod(theta: float) -> float:
    return float(np.remainder(theta, TWO_PI))



def duffing_3d(t: float, state: np.ndarray, A: float, omega: float, B: float) -> np.ndarray:
    x, y, theta = state
    th = _theta_mod(theta)
    return np.array([y, -A * y - x**3 + B * math.cos(th), omega], dtype=float)



def jacobian_duffing(state: np.ndarray, A: float, omega: float, B: float) -> np.ndarray:
    x, y, theta = state
    th = _theta_mod(theta)
    return np.array(
        [
            [0.0, 1.0, 0.0],
            [-3.0 * x * x, -A, -B * math.sin(th)],
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )



def extended_system(t: float, z: np.ndarray, A: float, omega: float, B: float) -> np.ndarray:
    u = z[0:3]
    Q = z[3:].reshape((3, 3))
    du = duffing_3d(t, u, A, omega, B)
    J = jacobian_duffing(u, A, omega, B)
    dQ = J @ Q
    return np.concatenate([du, dQ.reshape(-1)], axis=0)


# ============================================================
# CRITERIOS Y DIAGNOSTICOS
# ============================================================


def sort_spectrum_desc(lambdas: np.ndarray) -> np.ndarray:
    return np.sort(np.asarray(lambdas, dtype=float))[::-1]



def divergence_error(lambdas_sorted: np.ndarray, A: float) -> float:
    return float(abs(np.sum(lambdas_sorted) + A))



def zero_exponent_error(lambdas_sorted: np.ndarray) -> float:
    return float(np.min(np.abs(lambdas_sorted)))



def convergence_error_from_history(history: Sequence[np.ndarray]) -> float:
    if len(history) < 2:
        return float("nan")
    err = 0.0
    prev = np.asarray(history[0], dtype=float)
    for cur in history[1:]:
        cur = np.asarray(cur, dtype=float)
        err = max(err, float(np.linalg.norm(cur - prev, ord=np.inf)))
        prev = cur
    return err



def build_accept_flag(
    is_finite: bool,
    e_div: float,
    e_zero: float,
    e_conv: float,
    validated: bool,
    vcfg: ValidationConfig,
) -> bool:
    if not is_finite:
        return False
    if e_div > vcfg.divergence_tol:
        return False
    if vcfg.require_zero_for_accept and e_zero > vcfg.zero_tol:
        return False
    if validated and vcfg.require_convergence_for_accept and np.isfinite(e_conv) and e_conv > vcfg.convergence_tol:
        return False
    return True



def is_edge_index(idx: int, n: int) -> bool:
    return idx in (0, max(0, n - 1))



def should_sample_point(
    a_idx: int,
    b_idx: int,
    nA: int,
    nB: int,
    policy: str,
    stride_A: int,
    stride_B: int,
    force_edges: bool,
) -> bool:
    if policy == "all":
        return True
    if policy == "none":
        return False
    hit_stride = (a_idx % max(1, stride_A) == 0) and (b_idx % max(1, stride_B) == 0)
    if force_edges and ((is_edge_index(a_idx, nA) and b_idx % max(1, stride_B) == 0) or (is_edge_index(b_idx, nB) and a_idx % max(1, stride_A) == 0)):
        return True
    return hit_stride



def should_validate_cell(a_idx: int, b_idx: int, nA: int, nB: int, cfg: Config) -> bool:
    if not cfg.validation.enabled:
        return False
    return should_sample_point(
        a_idx,
        b_idx,
        nA,
        nB,
        cfg.validation.validate_policy,
        cfg.validation.validate_A_stride,
        cfg.validation.validate_B_stride,
        cfg.validation.force_edge_points,
    )



def should_trace_cell(a_idx: int, b_idx: int, nA: int, nB: int, cfg: Config) -> bool:
    return should_sample_point(
        a_idx,
        b_idx,
        nA,
        nB,
        cfg.validation.trace_policy,
        cfg.validation.trace_A_stride,
        cfg.validation.trace_B_stride,
        cfg.validation.force_edge_points,
    )


# ============================================================
# INTEGRACION Y LYAPUNOV
# ============================================================


def integrate_transient(
    u0: np.ndarray,
    A: float,
    omega: float,
    B: float,
    t_trans: float,
    integrator: IntegratorConfig,
) -> Tuple[bool, np.ndarray]:
    if t_trans <= 0.0:
        out = np.asarray(u0, dtype=float).copy()
        out[2] = _theta_mod(out[2])
        return True, out

    sol = solve_ivp(
        fun=lambda t, y: duffing_3d(t, y, A, omega, B),
        t_span=(0.0, t_trans),
        y0=np.asarray(u0, dtype=float),
        method=integrator.method,
        rtol=integrator.rtol,
        atol=integrator.atol,
        max_step=integrator.max_step,
        dense_output=False,
    )
    if (not sol.success) or sol.y.shape[1] == 0:
        return False, np.full(3, np.nan)
    out = sol.y[:, -1].astype(float)
    out[2] = _theta_mod(out[2])
    return True, out



def lyapunov_qr(
    u_start: np.ndarray,
    A: float,
    omega: float,
    B: float,
    t_obs: float,
    lyap_integrator: IntegratorConfig,
    qr_cfg: QRConfig,
    save_trace: bool = False,
) -> Tuple[bool, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    if t_obs <= 0.0 or qr_cfg.dt_qr <= 0.0:
        return False, np.full(3, np.nan), np.full(3, np.nan), None

    N = int(math.floor(t_obs / qr_cfg.dt_qr))
    if N < 1:
        return False, np.full(3, np.nan), np.full(3, np.nan), None

    z = np.concatenate([np.asarray(u_start, dtype=float), np.eye(3, dtype=float).reshape(-1)], axis=0)
    s = np.zeros(3, dtype=float)
    I = np.eye(3, dtype=float)
    rows: List[List[float]] = [] if save_trace else None  # type: ignore[assignment]

    t0 = 0.0
    for k in range(1, N + 1):
        t1 = t0 + qr_cfg.dt_qr
        sol = solve_ivp(
            fun=lambda t, zz: extended_system(t, zz, A, omega, B),
            t_span=(t0, t1),
            y0=z,
            method=lyap_integrator.method,
            rtol=lyap_integrator.rtol,
            atol=lyap_integrator.atol,
            max_step=lyap_integrator.max_step,
            dense_output=False,
        )
        if (not sol.success) or sol.y.shape[1] == 0:
            return False, np.full(3, np.nan), np.full(3, np.nan), None

        z_end = sol.y[:, -1].astype(float)
        u_end = z_end[0:3]
        u_end[2] = _theta_mod(u_end[2])
        Q_end = z_end[3:].reshape((3, 3))

        Q_ortho, R = np.linalg.qr(Q_end)
        d = np.sign(np.diag(R))
        d[d == 0.0] = 1.0
        D = np.diag(d)
        Q_ortho = Q_ortho @ D
        R = D @ R

        ortho_err = np.linalg.norm(Q_ortho.T @ Q_ortho - I, ord="fro")
        if ortho_err > qr_cfg.ortho_tol:
            Q_ortho, R2 = np.linalg.qr(Q_ortho)
            d2 = np.sign(np.diag(R2))
            d2[d2 == 0.0] = 1.0
            Q_ortho = Q_ortho @ np.diag(d2)

        if qr_cfg.reqr_every and (k % qr_cfg.reqr_every == 0):
            Q_ortho, R2 = np.linalg.qr(Q_ortho)
            d2 = np.sign(np.diag(R2))
            d2[d2 == 0.0] = 1.0
            Q_ortho = Q_ortho @ np.diag(d2)

        diagR = np.maximum(np.abs(np.diag(R)), qr_cfg.eps)
        s += np.log(diagR)

        z = np.concatenate([u_end, Q_ortho.reshape(-1)], axis=0)
        t0 = t1
        if not np.all(np.isfinite(z)):
            return False, np.full(3, np.nan), np.full(3, np.nan), None

        if save_trace and rows is not None:
            lambdas_k = sort_spectrum_desc(s / (k * qr_cfg.dt_qr))
            rows.append([float(k), float(t0), float(lambdas_k[0]), float(lambdas_k[1]), float(lambdas_k[2])])

    lambdas = sort_spectrum_desc(s / (N * qr_cfg.dt_qr))
    trace_arr = np.array(rows, dtype=float) if save_trace and rows is not None else None
    return True, lambdas, u_end, trace_arr



def compute_cell_spectrum(
    u_post: np.ndarray,
    A: float,
    B: float,
    a_idx: int,
    b_idx: int,
    nA: int,
    nB: int,
    cfg: Config,
) -> Dict:
    """Compute the base finite-time spectrum and optional validation controls.

    Scientific invariant of the canonical implementation:
      * ``lambdas`` is ALWAYS the spectrum at ``cfg.t_obs``.
      * longer validation windows never overwrite the base field value.
      * ``E_conv`` compares the base and longer-window estimates when validation
        is requested.
      * the optional TRACE file is written for the longest validation window.

    This is the key difference from the historical family versions in which a
    validated cell could accidentally write ``histories[-1]`` into the main
    .dat stream.
    """
    validated = should_validate_cell(a_idx, b_idx, nA, nB, cfg)
    save_trace = should_trace_cell(a_idx, b_idx, nA, nB, cfg)

    windows = tuple(sorted(set(int(w) for w in cfg.validation.windows if int(w) >= 1)))
    if 1 not in windows:
        windows = (1,) + windows

    histories: List[np.ndarray] = []
    longest_trace = None
    base_u_end = np.full(3, np.nan)
    base_lambdas = np.full(3, np.nan)
    base_ok = False

    multipliers = windows if validated else (1,)

    for mult in multipliers:
        save_trace_this = save_trace and (mult == max(multipliers))
        ok, lambdas, u_end, trace = lyapunov_qr(
            u_start=u_post,
            A=A,
            omega=cfg.omega,
            B=B,
            t_obs=cfg.t_obs * float(mult),
            lyap_integrator=cfg.lyap_integrator,
            qr_cfg=cfg.qr,
            save_trace=save_trace_this,
        )
        if not ok:
            return {
                "ok": False,
                "validated": int(validated),
                "trace": None,
                "u_end": np.full(3, np.nan),
                "lambdas": np.full(3, np.nan),
                "e_div": float("nan"),
                "e_zero": float("nan"),
                "e_conv": float("nan"),
                "accept": 0,
                "t_obs_eff": float(cfg.t_obs),
                "n_blocks": int(math.floor(cfg.t_obs / cfg.qr.dt_qr)),
                "validation_t_obs_max": float(cfg.t_obs * max(multipliers)),
            }

        histories.append(lambdas.copy())
        if mult == 1:
            base_ok = True
            base_lambdas = lambdas.copy()
            base_u_end = u_end.copy()
        if save_trace_this:
            longest_trace = trace

    if not base_ok:
        return {
            "ok": False,
            "validated": int(validated),
            "trace": longest_trace,
            "u_end": np.full(3, np.nan),
            "lambdas": np.full(3, np.nan),
            "e_div": float("nan"),
            "e_zero": float("nan"),
            "e_conv": float("nan"),
            "accept": 0,
            "t_obs_eff": float(cfg.t_obs),
            "n_blocks": int(math.floor(cfg.t_obs / cfg.qr.dt_qr)),
            "validation_t_obs_max": float(cfg.t_obs * max(multipliers)),
        }

    # Main field: ALWAYS the base observation window.
    chosen = base_lambdas
    e_div = divergence_error(chosen, A)
    e_zero = zero_exponent_error(chosen)
    e_conv = convergence_error_from_history(histories) if validated else float("nan")
    accept = build_accept_flag(
        np.all(np.isfinite(chosen)),
        e_div,
        e_zero,
        e_conv,
        validated,
        cfg.validation,
    )

    return {
        "ok": True,
        "validated": int(validated),
        "trace": longest_trace,
        "u_end": base_u_end,
        "lambdas": chosen,
        "e_div": e_div,
        "e_zero": e_zero,
        "e_conv": e_conv,
        "accept": int(accept),
        "t_obs_eff": float(cfg.t_obs),
        "n_blocks": int(math.floor(cfg.t_obs / cfg.qr.dt_qr)),
        "validation_t_obs_max": float(cfg.t_obs * max(multipliers)),
    }


# ============================================================
# I/O
# ============================================================


def output_path_for_A(A: float, omega: float, cfg: Config) -> str:
    A_tok = decimal_token(A, ndigits=6)
    w_tok = decimal_token(omega, ndigits=2)
    return os.path.join(cfg.out_dir, f"{cfg.prefix}_A_{A_tok}_omega_{w_tok}.dat")



def output_trace_path_for_cell(A: float, B: float, omega: float, cfg: Config) -> str:
    A_tok = decimal_token(A, ndigits=6)
    B_tok = decimal_token(B, ndigits=6)
    w_tok = decimal_token(omega, ndigits=2)
    return os.path.join(cfg.out_dir, f"{cfg.prefix}_TRACE_A_{A_tok}_B_{B_tok}_omega_{w_tok}.dat")



def write_header_if_new(fpath: str, A: float, cfg: Config) -> None:
    if os.path.exists(fpath) and os.path.getsize(fpath) > 0:
        return
    with open(fpath, "w", encoding="utf-8") as f:
        f.write("# Duffing5: Duffing autonomo 3D en R^2 x S^1\n")
        f.write("# x'=y, y'=-A y - x^3 + B cos(theta), theta'=omega\n")
        f.write(f"# profile={cfg.profile} mode={cfg.mode}\n")
        f.write("# Una sola condicion inicial base por corrida; el espectro se interpreta por su cuenca.\n")
        f.write("# IMPORTANTE: lambda1..lambda3 siempre corresponden a t_obs_base; ventanas largas son solo controles.\n")
        f.write(f"# A={A}\n")
        f.write(f"# omega={cfg.omega}\n")
        f.write(f"# initial_state={cfg.initial_state}\n")
        f.write(f"# t_trans={cfg.t_trans} t_obs_base={cfg.t_obs}\n")
        f.write(
            f"# transient_integrator={cfg.transient_integrator.method} rtol={cfg.transient_integrator.rtol} "
            f"atol={cfg.transient_integrator.atol} max_step={cfg.transient_integrator.max_step}\n"
        )
        f.write(
            f"# lyap_integrator={cfg.lyap_integrator.method} rtol={cfg.lyap_integrator.rtol} "
            f"atol={cfg.lyap_integrator.atol} max_step={cfg.lyap_integrator.max_step}\n"
        )
        f.write(
            f"# qr: dt_qr={cfg.qr.dt_qr} ortho_tol={cfg.qr.ortho_tol} reqr_every={cfg.qr.reqr_every} eps={cfg.qr.eps}\n"
        )
        f.write(
            f"# validation: enabled={cfg.validation.enabled} policy={cfg.validation.validate_policy} "
            f"windows={cfg.validation.windows} div_tol={cfg.validation.divergence_tol} "
            f"zero_tol={cfg.validation.zero_tol} conv_tol={cfg.validation.convergence_tol}\n"
        )
        f.write(
            "# Columns: B lambda1 lambda2 lambda3 sum_lambda wall_time_sec E_div E_zero "
            "E_conv accept validated t_obs_eff n_blocks\n"
        )
        f.write("# Matrix rule: use max(lambda1,lambda2,lambda3) from THESE base-window columns.\n"
        )



def write_trace_file(path: str, trace: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# k t lambda1 lambda2 lambda3\n")
        for row in trace:
            f.write(f"{int(row[0])} {row[1]:.12g} {row[2]:.12g} {row[3]:.12g} {row[4]:.12g}\n")



def row_to_line(B: float, lambdas: np.ndarray, wall: float, diag: Dict) -> str:
    l1, l2, l3 = [float(x) for x in lambdas]
    ssum = float(np.sum(lambdas))
    e_div = float(diag["e_div"])
    e_zero = float(diag["e_zero"])
    e_conv = float(diag["e_conv"])
    accept = int(diag["accept"])
    validated = int(diag["validated"])
    t_obs_eff = float(diag["t_obs_eff"])
    n_blocks = int(diag["n_blocks"])
    return (
        f"{B:.12g} {l1:.12g} {l2:.12g} {l3:.12g} {ssum:.12g} {wall:.6f} "
        f"{e_div:.12g} {e_zero:.12g} {e_conv:.12g} {accept:d} {validated:d} {t_obs_eff:.12g} {n_blocks:d}\n"
    )



def nan_row_line(B: float, wall: float, validated: int, t_obs_eff: float, n_blocks: int) -> str:
    return (
        f"{B:.12g} nan nan nan nan {wall:.6f} nan nan nan 0 {validated:d} {t_obs_eff:.12g} {n_blocks:d}\n"
    )


# ============================================================
# BARRIDO POR A
# ============================================================


def run_for_single_A(A: float, a_idx: int, nA_eff: int, B_values: np.ndarray, cfg: Config) -> Dict:
    ensure_dir(cfg.out_dir)
    fpath = output_path_for_A(A, cfg.omega, cfg)
    write_header_if_new(fpath, A, cfg)

    start_idx = 0
    if cfg.resume:
        last_b = parse_last_B_from_file(fpath)
        if last_b is not None:
            idx = np.where(np.isclose(B_values, last_b, atol=1e-12, rtol=0.0))[0]
            if idx.size > 0:
                start_idx = int(idx[0]) + 1

    if start_idx >= len(B_values):
        return {
            "A": A,
            "status": "skipped_already_complete",
            "file": fpath,
            "n_written": 0,
            "failures": 0,
            "accepted": 0,
            "validated": 0,
            "elapsed_sec": 0.0,
        }

    print(f"[A={A:.6f}] Inicio -> {os.path.basename(fpath)} | idx B inicial={start_idx}")

    u0_base = np.array(cfg.initial_state, dtype=float)
    u0_base[2] = _theta_mod(u0_base[2])
    ci_state = u0_base.copy()

    n_written = 0
    failures = 0
    accepted = 0
    validated_count = 0
    tA0 = time.perf_counter()

    with open(fpath, "a", encoding="utf-8") as f:
        for b_local_idx in range(start_idx, len(B_values)):
            B = float(B_values[b_local_idx])
            t_cell0 = time.perf_counter()

            ci_in = u0_base if cfg.mode == "cell" else ci_state
            ok_tr, u_post = integrate_transient(ci_in, A, cfg.omega, B, cfg.t_trans, cfg.transient_integrator)

            if not ok_tr:
                failures += 1
                validated = int(should_validate_cell(a_idx, b_local_idx, nA_eff, len(B_values), cfg))
                wall = time.perf_counter() - t_cell0
                f.write(nan_row_line(B, wall, validated, cfg.t_obs, int(math.floor(cfg.t_obs / cfg.qr.dt_qr))))
                if (b_local_idx % cfg.print_every_B) == 0:
                    print(f"[A={A:.6f}] B={B:.4f} -> FALLA transitorio | t={wall:.2f}s")
                continue

            diag = compute_cell_spectrum(u_post, A, B, a_idx, b_local_idx, nA_eff, len(B_values), cfg)
            wall = time.perf_counter() - t_cell0

            if not diag["ok"] or np.any(~np.isfinite(diag["lambdas"])):
                failures += 1
                f.write(nan_row_line(B, wall, int(diag["validated"]), float(diag["t_obs_eff"]), int(diag["n_blocks"])))
                if (b_local_idx % cfg.print_every_B) == 0:
                    print(f"[A={A:.6f}] B={B:.4f} -> FALLA Lyapunov | t={wall:.2f}s")
                continue

            f.write(row_to_line(B, np.asarray(diag["lambdas"], dtype=float), wall, diag))
            n_written += 1
            accepted += int(diag["accept"])
            validated_count += int(diag["validated"])

            trace = diag["trace"]
            if trace is not None:
                write_trace_file(output_trace_path_for_cell(A, B, cfg.omega, cfg), trace)

            if cfg.mode == "continuation":
                ci_state = np.asarray(diag["u_end"], dtype=float).copy()

            if (b_local_idx % cfg.print_every_B) == 0:
                elapsedA = time.perf_counter() - tA0
                print(
                    f"[A={A:.6f}] B={B:.4f} ({b_local_idx+1}/{len(B_values)}) | "
                    f"ok={n_written} fail={failures} acc={accepted} val={validated_count} | tA={elapsedA:.1f}s"
                )

    elapsed = time.perf_counter() - tA0
    print(f"[A={A:.6f}] FIN | ok={n_written} fail={failures} acc={accepted} val={validated_count} | t={elapsed:.1f}s")
    return {
        "A": A,
        "status": "done",
        "file": fpath,
        "n_written": n_written,
        "failures": failures,
        "accepted": accepted,
        "validated": validated_count,
        "elapsed_sec": elapsed,
    }


# ============================================================
# POSTVALIDACION
# ============================================================


def summarize_output_file(path: str) -> Dict[str, float]:
    total = 0
    accepted = 0
    validated = 0
    nan_rows = 0
    max_e_div = float("nan")
    max_e_zero = float("nan")
    max_e_conv = float("nan")

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 13:
                continue
            total += 1
            if parts[1].lower() == "nan":
                nan_rows += 1
                continue
            try:
                accepted += int(parts[9])
                validated += int(parts[10])
                e_div = float(parts[6])
                e_zero = float(parts[7])
                e_conv = float(parts[8])
            except ValueError:
                continue
            max_e_div = e_div if not np.isfinite(max_e_div) else max(max_e_div, e_div)
            max_e_zero = e_zero if not np.isfinite(max_e_zero) else max(max_e_zero, e_zero)
            if np.isfinite(e_conv):
                max_e_conv = e_conv if not np.isfinite(max_e_conv) else max(max_e_conv, e_conv)

    return {
        "total_rows": total,
        "accepted_rows": accepted,
        "validated_rows": validated,
        "nan_rows": nan_rows,
        "max_E_div": max_e_div,
        "max_E_zero": max_e_zero,
        "max_E_conv": max_e_conv,
    }



def write_postvalidation_summary(results: Sequence[Dict], cfg: Config) -> None:
    if not cfg.write_postvalidation_summary:
        return
    path = os.path.join(cfg.out_dir, "postvalidation_summary.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "A",
                "file",
                "status",
                "total_rows",
                "accepted_rows",
                "validated_rows",
                "nan_rows",
                "max_E_div",
                "max_E_zero",
                "max_E_conv",
            ]
        )
        for r in results:
            if not r.get("file") or not os.path.exists(r["file"]):
                writer.writerow([r.get("A"), r.get("file"), r.get("status"), 0, 0, 0, 0, "nan", "nan", "nan"])
                continue
            sm = summarize_output_file(r["file"])
            writer.writerow(
                [
                    r.get("A"),
                    os.path.basename(r["file"]),
                    r.get("status"),
                    sm["total_rows"],
                    sm["accepted_rows"],
                    sm["validated_rows"],
                    sm["nan_rows"],
                    sm["max_E_div"],
                    sm["max_E_zero"],
                    sm["max_E_conv"],
                ]
            )


# ============================================================
# PERFIL
# ============================================================


def resolve_profile(cfg: Config) -> Config:
    if cfg.profile == "publication":
        return cfg
    if cfg.profile == "exploratory":
        validation = ValidationConfig(
            enabled=True,
            divergence_tol=5e-5,
            zero_tol=5e-3,
            convergence_tol=5e-3,
            windows=(1, 2),
            require_convergence_for_accept=False,
            require_zero_for_accept=False,
            validate_policy="subset",
            validate_A_stride=max(1, cfg.validation.validate_A_stride * 2),
            validate_B_stride=max(1, cfg.validation.validate_B_stride * 2),
            trace_policy="subset",
            trace_A_stride=max(1, cfg.validation.trace_A_stride * 2),
            trace_B_stride=max(1, cfg.validation.trace_B_stride * 2),
            force_edge_points=True,
        )
        return Config(
            profile=cfg.profile,
            A_min=cfg.A_min,
            A_max=cfg.A_max,
            nA=cfg.nA,
            B_min=cfg.B_min,
            B_max=cfg.B_max,
            dB=cfg.dB,
            omega=cfg.omega,
            initial_state=cfg.initial_state,
            t_trans=cfg.t_trans,
            t_obs=cfg.t_obs,
            transient_integrator=cfg.transient_integrator,
            lyap_integrator=cfg.lyap_integrator,
            qr=cfg.qr,
            validation=validation,
            selection=cfg.selection,
            mode=cfg.mode,
            n_workers=cfg.n_workers,
            print_every_B=cfg.print_every_B,
            resume=cfg.resume,
            out_dir=cfg.out_dir,
            prefix=cfg.prefix,
            write_json_metadata=cfg.write_json_metadata,
            write_postvalidation_summary=cfg.write_postvalidation_summary,
        )
    raise ValueError("profile debe ser 'exploratory' o 'publication'")


# ============================================================
# MAIN
# ============================================================


def main(cfg: Config) -> None:
    cfg = resolve_profile(cfg)
    ensure_dir(cfg.out_dir)

    A_full = build_grid_A_npoints(cfg.A_min, cfg.A_max, cfg.nA)
    A_indices, A_values = filter_A_indices(A_full, cfg.selection)
    B_full = build_grid_B(cfg.B_min, cfg.B_max, cfg.dB)
    B_values = filter_B_values(B_full, cfg.selection)

    write_metadata_file(cfg, len(A_values), len(B_values))

    dA_eff = float(A_values[1] - A_values[0]) if len(A_values) > 1 else float("nan")

    print("============================================================")
    print(" Duffing5 | Lyapunov por Benettin-QR + validacion")
    print("============================================================")
    print(f"profile={cfg.profile} | mode={cfg.mode}")
    print("NOTA: una sola CI base; el espectro se interpreta por cuenca de la CI.")
    print(f"A: [{cfg.A_min}, {cfg.A_max}] nA_total={cfg.nA} -> nA_eff={len(A_values)} dA_eff≈{dA_eff:.12g}")
    print(f"B: [{cfg.B_min}, {cfg.B_max}] paso={cfg.dB} -> nB_eff={len(B_values)}")
    print(f"omega={cfg.omega} | initial_state={cfg.initial_state}")
    print(f"t_trans={cfg.t_trans} | t_obs_base={cfg.t_obs} | dt_qr={cfg.qr.dt_qr}")
    print(
        f"transient_integrator={cfg.transient_integrator.method} rtol={cfg.transient_integrator.rtol} "
        f"atol={cfg.transient_integrator.atol} max_step={cfg.transient_integrator.max_step}"
    )
    print(
        f"lyap_integrator={cfg.lyap_integrator.method} rtol={cfg.lyap_integrator.rtol} "
        f"atol={cfg.lyap_integrator.atol} max_step={cfg.lyap_integrator.max_step}"
    )
    print(
        f"validation: enabled={cfg.validation.enabled} policy={cfg.validation.validate_policy} "
        f"trace_policy={cfg.validation.trace_policy} windows={cfg.validation.windows}"
    )
    print(f"workers={cfg.n_workers} | out_dir={cfg.out_dir} | resume={cfg.resume}")
    print("============================================================")

    t0 = time.perf_counter()
    results: List[Dict] = []

    with ProcessPoolExecutor(max_workers=cfg.n_workers) as ex:
        futs = {
            ex.submit(run_for_single_A, float(A), int(a_idx), len(A_values), B_values, cfg): (float(A), int(a_idx))
            for a_idx, A in zip(A_indices, A_values)
        }
        for fut in as_completed(futs):
            A, a_idx = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                print(f"[A={A:.6f} | idx={a_idx}] ERROR: {repr(e)}")
                res = {
                    "A": A,
                    "status": "error",
                    "file": None,
                    "n_written": 0,
                    "failures": 0,
                    "accepted": 0,
                    "validated": 0,
                    "elapsed_sec": 0.0,
                }
            results.append(res)

    total = time.perf_counter() - t0
    results.sort(key=lambda d: d.get("A", 0.0))
    write_postvalidation_summary(results, cfg)

    print("\n==================== RESUMEN ====================")
    ok_files = 0
    total_written = 0
    total_fail = 0
    total_acc = 0
    total_val = 0
    for r in results:
        if r["status"] in ("done", "skipped_already_complete"):
            ok_files += 1
        total_written += int(r.get("n_written", 0))
        total_fail += int(r.get("failures", 0))
        total_acc += int(r.get("accepted", 0))
        total_val += int(r.get("validated", 0))
        print(
            f"A={r['A']:.6f} | status={r['status']:>24} | ok={r['n_written']:>5} | "
            f"fail={r['failures']:>4} | acc={r['accepted']:>5} | val={r['validated']:>5} | t={r['elapsed_sec']:.1f}s"
        )
    print("-------------------------------------------------")
    print(f"Archivos procesados: {ok_files}/{len(results)}")
    print(f"Registros OK: {total_written}")
    print(f"Registros aceptados: {total_acc}")
    print(f"Registros validados (subset/all): {total_val}")
    print(f"Fallos (NaN): {total_fail}")
    print(f"Tiempo total de pared: {total:.1f}s")
    if cfg.write_postvalidation_summary:
        print(f"Resumen de postvalidacion: {os.path.join(cfg.out_dir, 'postvalidation_summary.csv')}")
    print("=================================================\n")


def parse_cli() -> Config:
    parser = argparse.ArgumentParser(
        description=(
            "Canonical Duffing5 generator. Writes one .dat file per A; "
            "lambda1..lambda3 always use the base observation window."
        )
    )
    parser.add_argument("--omega", type=float, choices=(0.5, 1.0, 2.0), default=CFG.omega)
    parser.add_argument(
        "--ci",
        choices=("plus", "minus"),
        default="plus",
        help="plus=(2,2,0), minus=(-2,-2,0)",
    )
    parser.add_argument("--x0", type=float, default=None)
    parser.add_argument("--y0", type=float, default=None)
    parser.add_argument("--theta0", type=float, default=None)
    parser.add_argument("--workers", type=int, default=CFG.n_workers)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--profile", choices=("publication", "exploratory"), default=CFG.profile)
    parser.add_argument("--mode", choices=("cell", "continuation"), default=CFG.mode)
    parser.add_argument("--A-indices", type=int, nargs="*", default=None)
    parser.add_argument("--B-window", type=float, nargs=2, metavar=("BMIN", "BMAX"), default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.ci == "plus":
        initial_state = (2.0, 2.0, 0.0)
    else:
        initial_state = (-2.0, -2.0, 0.0)

    if args.x0 is not None or args.y0 is not None or args.theta0 is not None:
        initial_state = (
            float(initial_state[0] if args.x0 is None else args.x0),
            float(initial_state[1] if args.y0 is None else args.y0),
            float(initial_state[2] if args.theta0 is None else args.theta0),
        )

    ci_token = "plus" if initial_state == (2.0, 2.0, 0.0) else (
        "minus" if initial_state == (-2.0, -2.0, 0.0) else "custom"
    )
    out_dir = args.out_dir or f"salidas_duffing5_canonical_omega{args.omega:g}_{ci_token}"

    selection = SelectionConfig(
        A_indices=None if args.A_indices is None else tuple(args.A_indices),
        B_window=None if args.B_window is None else (float(args.B_window[0]), float(args.B_window[1])),
    )

    return replace(
        CFG,
        omega=float(args.omega),
        initial_state=initial_state,
        profile=args.profile,
        mode=args.mode,
        n_workers=max(1, int(args.workers)),
        resume=not args.no_resume,
        out_dir=out_dir,
        selection=selection,
    )


if __name__ == "__main__":
    main(parse_cli())
