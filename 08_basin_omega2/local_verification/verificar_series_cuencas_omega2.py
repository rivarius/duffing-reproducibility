#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Verificación directa de coexistencia de regímenes para el oscilador
forzado de Duffing escrito como sistema autónomo tridimensional:

    x'     = y
    y'     = -A y - x^3 + B cos(theta)
    theta' = omega

Compara las condiciones iniciales (2,2,0) y (-2,-2,0) para
A=0.29, omega=2 y B=48, 49.5. Conserva DOP853, las tolerancias
del cálculo original y el procedimiento de Benettin–QR.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


# ============================================================
# CONFIGURACIÓN
# ============================================================
A = 0.29
OMEGA = 2.0

CASOS = (
    (48.0, (2.0, 2.0, 0.0)),
    (48.0, (-2.0, -2.0, 0.0)),
    (49.5, (2.0, 2.0, 0.0)),
    (49.5, (-2.0, -2.0, 0.0)),
)

T_TRANS = 63.0
T_OBS_LYAP = 504.0
DT_QR = 0.1

# Se integra hasta t=700 y se muestran los últimos 60 tiempos.
T_FINAL_SERIES = 700.0
T_WINDOW = 60.0
DT_SAMPLE = 0.01

METHOD = "DOP853"
RTOL = 1.0e-9
ATOL = 1.0e-12
MAX_STEP = 0.05

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "series_cuencas_omega2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 13,
        "axes.labelsize": 17,
        "axes.titlesize": 15,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
)


# ============================================================
# SISTEMA Y VARIACIONALES
# ============================================================
def duffing_rhs(
    t: float,
    state: np.ndarray,
    A: float,
    B: float,
    omega: float,
) -> np.ndarray:
    x, y, theta = state
    theta_mod = theta % (2.0 * math.pi)
    return np.array(
        [
            y,
            -A * y - x**3 + B * np.cos(theta_mod),
            omega,
        ],
        dtype=float,
    )


def jacobian_duffing(
    state: np.ndarray,
    A: float,
    B: float,
) -> np.ndarray:
    x, _, theta = state
    theta_mod = theta % (2.0 * math.pi)
    return np.array(
        [
            [0.0, 1.0, 0.0],
            [-3.0 * x**2, -A, -B * np.sin(theta_mod)],
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )


def extended_rhs(
    t: float,
    z: np.ndarray,
    A: float,
    B: float,
    omega: float,
) -> np.ndarray:
    state = z[:3]
    q = z[3:].reshape(3, 3)
    state_dot = duffing_rhs(t, state, A, B, omega)
    q_dot = jacobian_duffing(state, A, B) @ q
    return np.concatenate((state_dot, q_dot.ravel()))


# ============================================================
# TRANSITORIO Y LYAPUNOV
# ============================================================
def integrate_transient(
    initial_state: Iterable[float],
    A: float,
    B: float,
    omega: float,
) -> np.ndarray:
    sol = solve_ivp(
        duffing_rhs,
        (0.0, T_TRANS),
        np.asarray(initial_state, dtype=float),
        args=(A, B, omega),
        method=METHOD,
        rtol=RTOL,
        atol=ATOL,
        max_step=MAX_STEP,
    )

    if not sol.success:
        raise RuntimeError(
            f"Falló el transitorio para A={A}, B={B}, CI={initial_state}."
        )

    state = sol.y[:, -1].copy()
    state[2] = float(np.mod(state[2], 2.0 * np.pi))
    return state


def lyapunov_qr(
    state_after_transient: np.ndarray,
    A: float,
    B: float,
    omega: float,
) -> np.ndarray:
    n_blocks = int(math.floor(T_OBS_LYAP / DT_QR))

    z = np.concatenate(
        (
            np.asarray(state_after_transient, dtype=float),
            np.eye(3, dtype=float).ravel(),
        )
    )

    sums = np.zeros(3, dtype=float)
    t0 = 0.0

    for _ in range(n_blocks):
        t1 = t0 + DT_QR

        sol = solve_ivp(
            extended_rhs,
            (t0, t1),
            z,
            args=(A, B, omega),
            method=METHOD,
            rtol=RTOL,
            atol=ATOL,
            max_step=MAX_STEP,
        )

        if not sol.success:
            raise RuntimeError(f"Falló Benettin–QR para A={A}, B={B}.")

        z_end = sol.y[:, -1]
        state_end = z_end[:3].copy()
        state_end[2] = float(np.mod(state_end[2], 2.0 * np.pi))
        q_end = z_end[3:].reshape(3, 3)

        q_ortho, r = np.linalg.qr(q_end)

        signs = np.sign(np.diag(r))
        signs[signs == 0.0] = 1.0
        d = np.diag(signs)

        q_ortho = q_ortho @ d
        r = d @ r

        diag_r = np.maximum(np.abs(np.diag(r)), 1.0e-30)
        sums += np.log(diag_r)

        z = np.concatenate((state_end, q_ortho.ravel()))
        t0 = t1

    spectrum = sums / (n_blocks * DT_QR)
    return np.sort(spectrum)[::-1]


# ============================================================
# SERIES Y MUESTREO ESTROBOSCÓPICO
# ============================================================
def integrate_series(
    initial_state: Iterable[float],
    A: float,
    B: float,
    omega: float,
):
    sol = solve_ivp(
        duffing_rhs,
        (0.0, T_FINAL_SERIES),
        np.asarray(initial_state, dtype=float),
        args=(A, B, omega),
        method=METHOD,
        rtol=RTOL,
        atol=ATOL,
        max_step=MAX_STEP,
        dense_output=True,
    )

    if not sol.success or sol.sol is None:
        raise RuntimeError(
            f"Falló la serie temporal para A={A}, B={B}, CI={initial_state}."
        )

    t_start = T_FINAL_SERIES - T_WINDOW
    t_plot = np.arange(
        t_start,
        T_FINAL_SERIES + 0.5 * DT_SAMPLE,
        DT_SAMPLE,
    )
    x_plot = sol.sol(t_plot)[0]

    forcing_period = 2.0 * np.pi / omega
    n0 = int(math.ceil(300.0 / forcing_period))
    n1 = int(math.floor(T_FINAL_SERIES / forcing_period))
    n_values = np.arange(n0, n1 + 1)
    x_strobe = sol.sol(n_values * forcing_period)[0]

    return t_plot, x_plot, n_values, x_strobe


def classify(lambda_max: float) -> str:
    return "caótico" if lambda_max > 1.0e-3 else "periódico/regular"


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================
def main() -> None:
    results = []
    series_data = {}

    for B, initial_state in CASOS:
        post = integrate_transient(initial_state, A, B, OMEGA)
        spectrum = lyapunov_qr(post, A, B, OMEGA)
        t_plot, x_plot, n_values, x_strobe = integrate_series(
            initial_state,
            A,
            B,
            OMEGA,
        )

        unique_strobe = int(
            np.unique(np.round(x_strobe[-100:], decimals=6)).size
        )

        series_data[(B, initial_state)] = (t_plot, x_plot, n_values, x_strobe)
        results.append(
            {
                "A": A,
                "B": B,
                "x0": initial_state[0],
                "y0": initial_state[1],
                "theta0": initial_state[2],
                "lambda1": spectrum[0],
                "lambda2": spectrum[1],
                "lambda3": spectrum[2],
                "sum_lambda": float(np.sum(spectrum)),
                "error_divergencia": abs(float(np.sum(spectrum)) + A),
                "puntos_estroboscopicos_distintos_ultimos_100": unique_strobe,
                "clasificacion": classify(float(spectrum[0])),
            }
        )

    # Escala vertical común para las dos condiciones iniciales de cada B.
    pair_limits = {}
    for B in sorted({case[0] for case in CASOS}):
        all_x = np.concatenate(
            [
                series_data[(B, initial_state)][1]
                for case_B, initial_state in CASOS
                if case_B == B
            ]
        )
        margin = 0.05 * (float(np.max(all_x)) - float(np.min(all_x)))
        pair_limits[B] = (
            float(np.min(all_x) - margin),
            float(np.max(all_x) + margin),
        )

    for row in results:
        B = row["B"]
        initial_state = (row["x0"], row["y0"], row["theta0"])
        t_plot, x_plot, n_values, x_strobe = series_data[(B, initial_state)]

        ci_tag = "CI_2_2_0" if row["x0"] > 0 else "CI_m2_m2_0"
        b_tag = str(B).replace(".", "p")
        image_path = OUT_DIR / f"serie_A0p29_B{b_tag}_{ci_tag}.png"

        fig, ax = plt.subplots(figsize=(10.0, 4.2), dpi=300)
        ax.plot(t_plot, x_plot, linewidth=0.9)
        ax.set_xlim(t_plot[0], t_plot[-1])
        ax.set_ylim(*pair_limits[B])
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$x(t)$")
        ax.set_title(
            rf"$A=0.29,\ B={B:g},\ \omega=2,\ "
            rf"(x_0,y_0,\theta_0)=({row['x0']:g},{row['y0']:g},0)$"
            "\n"
            rf"$\lambda_{{\max}}={row['lambda1']:.6f}$ — "
            f"{row['clasificacion']}"
        )
        ax.grid(True, linewidth=0.35, alpha=0.35)
        ax.tick_params(direction="out", length=4, width=0.8)

        for spine in ax.spines.values():
            spine.set_linewidth(0.9)

        fig.tight_layout()
        fig.savefig(image_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Serie estroboscópica: últimos 100 cruces con theta = 2 pi n.
        strobe_path = OUT_DIR / (
            f"serie_estroboscopica_A0p29_B{b_tag}_{ci_tag}.png"
        )
        n_last = n_values[-100:]
        x_last = x_strobe[-100:]

        fig_s, ax_s = plt.subplots(figsize=(10.0, 4.2), dpi=300)
        ax_s.plot(n_last, x_last, marker="o", markersize=2.8, linewidth=0.7)
        ax_s.set_xlabel(r"$n$")
        ax_s.set_ylabel(r"$x(nT)$")
        ax_s.set_title(
            rf"Serie estroboscópica: $A=0.29,\ B={B:g},\ \omega=2$, "
            rf"CI$=({row['x0']:g},{row['y0']:g},0)$"
            "\n"
            rf"puntos distintos $={row['puntos_estroboscopicos_distintos_ultimos_100']}$"
        )
        ax_s.grid(True, linewidth=0.35, alpha=0.35)
        ax_s.tick_params(direction="out", length=4, width=0.8)
        for spine in ax_s.spines.values():
            spine.set_linewidth(0.9)
        fig_s.tight_layout()
        fig_s.savefig(strobe_path, dpi=300, bbox_inches="tight")
        plt.close(fig_s)

    csv_path = OUT_DIR / "resumen_verificacion_cuencas_omega2.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("=" * 72)
    print("VERIFICACIÓN NUMÉRICA DE LAS DOS CUENCAS")
    print("=" * 72)
    for row in results:
        print(
            f"B={row['B']:4.1f} | CI=({row['x0']:g},{row['y0']:g},0) | "
            f"LE=({row['lambda1']:.9f}, {row['lambda2']:.9f}, "
            f"{row['lambda3']:.9f}) | "
            f"estroboscópicos={row['puntos_estroboscopicos_distintos_ultimos_100']:3d} | "
            f"{row['clasificacion']}"
        )
    print("=" * 72)
    print(f"Resultados guardados en: {OUT_DIR}")


if __name__ == "__main__":
    main()
