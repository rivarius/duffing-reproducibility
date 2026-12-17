#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cuencaOmega2UnDia.py
=====================

Cálculo de publicación de cuencas de atracción para el oscilador de
Duffing forzado escrito como sistema autónomo tridimensional

    x'     = y,
    y'     = -A y - x^3 + B cos(theta),
    theta' = omega.

El programa NO presupone que el atractor periódico tenga periodo tres.
Para cada condición inicial (x0,y0,theta0), con theta0 fijo, realiza:

1. Integración del transitorio y muestreo estroboscópico.
2. Búsqueda automática del periodo mínimo p=1,...,p_max.
3. Separación de atractores periódicos distintos, aunque tengan el
   mismo periodo, mediante la distancia de Hausdorff entre sus órbitas
   estroboscópicas.
4. Agrupamiento de respuestas no periódicas mediante una signatura
   estadística y un histograma de la sección de Poincaré.
5. Cálculo validado del espectro de Lyapunov, con Benettin-QR, para un
   representante de cada atractor descubierto.
6. Clasificación de los representantes como periódicos,
   cuasiperiódicos, caóticos o no concluyentes.

El cálculo se paraleliza por filas de la malla y guarda puntos de control,
por lo que puede reanudarse después de una interrupción.

Ejecución recomendada (perfil de aproximadamente un día, 501x501):

    python cuencaOmega2UnDia.py

Prueba muy pequeña de infraestructura:

    python cuencaOmega2UnDia.py --profile smoke

Malla de alta resolución 1001x1001 (muy costosa):

    python cuencaOmega2UnDia.py --profile publication1001

Dependencias: numpy, scipy y matplotlib.

Nota científica: este perfil prioriza terminar en aproximadamente un día.
Antes de publicar, debe validarse una muestra de celdas con transitorios y
ventanas de observación más largos para descartar clasificaciones transitorias.
"""

from __future__ import annotations

# Evita sobresuscripción: cada proceso de Python usa un solo hilo BLAS.
import os

for _name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.integrate import solve_ivp


# ============================================================
# CÓDIGOS DE ESTADO Y TIPO DINÁMICO
# ============================================================
STATUS_OK = 0
STATUS_ESCAPE = -2
STATUS_INTEGRATION_FAILURE = -3

TYPE_UNCLASSIFIED = -1
TYPE_ESCAPE = -2
TYPE_FAILURE = -3
TYPE_PERIODIC = 1
TYPE_QUASIPERIODIC = 2
TYPE_CHAOTIC = 3
TYPE_APERIODIC_UNRESOLVED = 4

TYPE_NAMES = {
    TYPE_UNCLASSIFIED: "no_clasificado",
    TYPE_ESCAPE: "escape",
    TYPE_FAILURE: "fallo_numerico",
    TYPE_PERIODIC: "periodico",
    TYPE_QUASIPERIODIC: "cuasiperiodico",
    TYPE_CHAOTIC: "caotico",
    TYPE_APERIODIC_UNRESOLVED: "aperiodico_no_concluyente",
}

TWO_PI = 2.0 * math.pi


# ============================================================
# CONFIGURACIÓN
# ============================================================
@dataclass(frozen=True)
class IntegratorConfig:
    method: str = "DOP853"
    rtol: float = 1.0e-9
    atol: float = 1.0e-12
    max_step: float = 0.05


@dataclass(frozen=True)
class QRConfig:
    dt_qr: float = 0.1
    ortho_tol: float = 1.0e-10
    reqr_every: int = 0
    eps: float = 1.0e-30


@dataclass(frozen=True)
class ValidationConfig:
    divergence_tol: float = 1.0e-6
    zero_tol: float = 1.0e-4
    convergence_tol: float = 5.0e-4
    windows: Tuple[int, ...] = (1, 2, 4)


@dataclass(frozen=True)
class BasinConfig:
    profile: str

    # Parámetros del sistema.
    A: float = 0.29
    B: float = 49.5
    omega: float = 2.0
    theta0: float = 0.0

    # Plano de condiciones iniciales.
    x_min: float = -4.0
    x_max: float = 4.0
    y_min: float = -4.0
    y_max: float = 4.0
    nx: int = 81
    ny: int = 81

    # Muestreo estroboscópico.
    transient_periods: int = 40
    poincare_points: int = 64
    p_max: int = 24
    period_abs_tol: float = 1.0e-7
    period_rel_tol: float = 1.0e-6
    period_min_comparisons: int = 24
    period_cycles_to_average: int = 6

    # Clasificación de atractores periódicos distintos.
    periodic_cluster_abs_tol: float = 2.0e-4
    periodic_cluster_rel_tol: float = 2.0e-4

    # Signatura de respuestas no periódicas.
    hist_bins_x: int = 14
    hist_bins_y: int = 14
    hist_x_min: float = -6.0
    hist_x_max: float = 6.0
    hist_y_min: float = -25.0
    hist_y_max: float = 25.0
    nonperiodic_hist_tol: float = 0.40
    nonperiodic_stats_tol: float = 1.25

    # Consolidación posterior de candidatos no periódicos. Esta segunda
    # etapa evita que fluctuaciones de muestreo de un mismo atractor caótico
    # produzcan decenas de etiquetas artificiales.
    nonperiodic_merge_hist_tol: float = 0.58
    nonperiodic_merge_stats_tol: float = 2.25
    chaotic_lambda_merge_tol: float = 0.08
    quasiperiodic_lambda_merge_tol: float = 0.015

    # Umbrales para clasificar el espectro de un representante.
    chaos_tol: float = 1.0e-2
    torus_zero_tol: float = 2.0e-3
    torus_negative_tol: float = 5.0e-3

    # Cálculo de Lyapunov para cada atractor descubierto.
    t_obs_base: float = 126.0
    integrator: IntegratorConfig = IntegratorConfig(max_step=0.08)
    qr: QRConfig = QRConfig()
    validation: ValidationConfig = ValidationConfig()

    # Control de escape y ejecución.
    escape_radius: float = 1.0e4
    n_workers: int = 1
    resume: bool = True
    output_dir: str = "salidas_cuencaOmega2_un_dia"


PROFILES: Dict[str, Dict[str, object]] = {
    # Solo para verificar instalación, paralelización y escritura.
    "smoke": {
        "nx": 7,
        "ny": 7,
        "transient_periods": 8,
        "poincare_points": 48,
        "p_max": 12,
        "period_min_comparisons": 16,
        "period_cycles_to_average": 4,
        "t_obs_base": 20.0,
        "validation": ValidationConfig(windows=(1, 2)),
        "output_dir": "salidas_cuencaOmega2_smoke",
    },
    # Diagnóstico de resolución intermedia. No debe utilizarse como figura final.
    "diagnostic": {
        "nx": 101,
        "ny": 101,
        "transient_periods": 100,
        "poincare_points": 256,
        "p_max": 64,
        "period_min_comparisons": 64,
        "period_cycles_to_average": 12,
        "output_dir": "salidas_cuencaOmega2_diagnostico",
    },
    # Compromiso de alta resolución espacial y tiempo total cercano a un día.
    # Conserva 501x501 condiciones iniciales, pero reduce la longitud temporal.
    "publication": {
        "nx": 501,
        "ny": 501,
        "transient_periods": 40,
        "poincare_points": 64,
        "p_max": 24,
        "period_min_comparisons": 24,
        "period_cycles_to_average": 6,
        "hist_bins_x": 16,
        "hist_bins_y": 16,
        "t_obs_base": 126.0,
        "integrator": IntegratorConfig(max_step=0.08),
        "output_dir": "salidas_cuencaOmega2_un_dia",
    },
    # Resolución de confirmación para refinamiento de frontera y fractalidad.
    "publication1001": {
        "nx": 1001,
        "ny": 1001,
        "transient_periods": 200,
        "poincare_points": 512,
        "p_max": 128,
        "period_min_comparisons": 96,
        "period_cycles_to_average": 16,
        "hist_bins_x": 16,
        "hist_bins_y": 16,
        "t_obs_base": 252.0,
        "output_dir": "salidas_cuencaOmega2_publicacion1001",
    },
}


def default_workers() -> int:
    """Número prudente de procesos, dejando recursos al sistema."""
    count = os.cpu_count() or 1
    if count <= 2:
        return 1
    return max(1, min(12, count - 2))


def make_config(profile: str, workers: Optional[int]) -> BasinConfig:
    if profile not in PROFILES:
        raise ValueError(f"Perfil desconocido: {profile}")

    cfg = BasinConfig(profile=profile, n_workers=default_workers())
    cfg = replace(cfg, **PROFILES[profile])

    if workers is not None:
        if workers < 1:
            raise ValueError("--workers debe ser al menos 1.")
        cfg = replace(cfg, n_workers=int(workers))

    if cfg.poincare_points < cfg.p_max + cfg.period_min_comparisons:
        raise ValueError(
            "poincare_points es insuficiente respecto de p_max y "
            "period_min_comparisons."
        )

    return cfg


# ============================================================
# SISTEMA DE DUFFING Y SISTEMA VARIACIONAL
# ============================================================
def theta_mod(theta: float) -> float:
    return float(np.remainder(theta, TWO_PI))


def duffing_3d(
    t: float,
    state: np.ndarray,
    A: float,
    omega: float,
    B: float,
) -> np.ndarray:
    x, y, theta = state
    th = theta_mod(theta)
    return np.array(
        [
            y,
            -A * y - x**3 + B * math.cos(th),
            omega,
        ],
        dtype=float,
    )


def jacobian_duffing(
    state: np.ndarray,
    A: float,
    omega: float,
    B: float,
) -> np.ndarray:
    x, _y, theta = state
    th = theta_mod(theta)
    return np.array(
        [
            [0.0, 1.0, 0.0],
            [-3.0 * x * x, -A, -B * math.sin(th)],
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )


def extended_system(
    t: float,
    z: np.ndarray,
    A: float,
    omega: float,
    B: float,
) -> np.ndarray:
    state = z[:3]
    Q = z[3:].reshape(3, 3)
    dstate = duffing_3d(t, state, A, omega, B)
    dQ = jacobian_duffing(state, A, omega, B) @ Q
    return np.concatenate((dstate, dQ.ravel()))


# ============================================================
# INTEGRACIÓN Y SECCIÓN DE POINCARÉ
# ============================================================
def integrate_poincare(
    initial_state: np.ndarray,
    cfg: BasinConfig,
) -> Tuple[int, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Integra desde la condición inicial y devuelve:

    status, puntos de Poincaré (N x 2), estado final.
    """
    period = TWO_PI / cfg.omega
    t_trans = cfg.transient_periods * period
    sample_times = t_trans + period * np.arange(
        1, cfg.poincare_points + 1, dtype=float
    )
    t_end = float(sample_times[-1])

    def escape_event(_t: float, state: np.ndarray) -> float:
        return cfg.escape_radius - max(abs(float(state[0])), abs(float(state[1])))

    escape_event.terminal = True  # type: ignore[attr-defined]
    escape_event.direction = -1.0  # type: ignore[attr-defined]

    try:
        sol = solve_ivp(
            fun=lambda t, u: duffing_3d(t, u, cfg.A, cfg.omega, cfg.B),
            t_span=(0.0, t_end),
            y0=np.asarray(initial_state, dtype=float),
            method=cfg.integrator.method,
            rtol=cfg.integrator.rtol,
            atol=cfg.integrator.atol,
            max_step=cfg.integrator.max_step,
            t_eval=sample_times,
            events=escape_event,
            dense_output=False,
        )
    except Exception:
        return STATUS_INTEGRATION_FAILURE, None, None

    if sol.t_events and len(sol.t_events[0]) > 0:
        return STATUS_ESCAPE, None, None

    if (
        (not sol.success)
        or sol.y.shape[1] != cfg.poincare_points
        or (not np.all(np.isfinite(sol.y)))
    ):
        return STATUS_INTEGRATION_FAILURE, None, None

    points = np.column_stack((sol.y[0], sol.y[1])).astype(float)
    final_state = sol.y[:, -1].astype(float)
    final_state[2] = theta_mod(final_state[2])

    return STATUS_OK, points, final_state


# ============================================================
# DETECCIÓN AUTOMÁTICA DEL PERIODO
# ============================================================
def detect_minimal_period(
    points: np.ndarray,
    cfg: BasinConfig,
) -> Tuple[int, float, Optional[np.ndarray]]:
    """
    Busca el menor periodo p entre 1 y p_max.

    Devuelve (p, error, órbita canónica). Si no se detecta periodicidad,
    devuelve (0, NaN, None).
    """
    points = np.asarray(points, dtype=float)
    n = len(points)

    span_x = float(np.ptp(points[:, 0]))
    span_y = float(np.ptp(points[:, 1]))
    scale = max(1.0, span_x, span_y)
    tolerance = cfg.period_abs_tol + cfg.period_rel_tol * scale

    for p in range(1, cfg.p_max + 1):
        comparisons = max(cfg.period_min_comparisons, 3 * p)
        if n < p + comparisons:
            continue

        current = points[-comparisons:]
        previous = points[-comparisons - p : -p]
        errors = np.linalg.norm(current - previous, axis=1)
        error = float(np.max(errors))

        if error <= tolerance:
            n_cycles = min(cfg.period_cycles_to_average, n // p)
            block = points[-n_cycles * p :].reshape(n_cycles, p, 2)
            orbit = np.mean(block, axis=0)

            # El orden lexicográfico elimina el desplazamiento cíclico.
            order = np.lexsort((orbit[:, 1], orbit[:, 0]))
            canonical = orbit[order]
            return p, error, canonical

    return 0, float("nan"), None


# ============================================================
# SIGNATURA PARA RESPUESTAS NO PERIÓDICAS
# ============================================================
def nonperiodic_statistics(points: np.ndarray) -> np.ndarray:
    """Estadísticos robustos de la sección de Poincaré."""
    x = points[:, 0]
    y = points[:, 1]
    quantiles = (0.10, 0.25, 0.50, 0.75, 0.90)

    values = [
        float(np.mean(x)),
        float(np.mean(y)),
        float(np.std(x)),
        float(np.std(y)),
        float(np.min(x)),
        float(np.max(x)),
        float(np.min(y)),
        float(np.max(y)),
    ]

    for q in quantiles:
        values.extend((float(np.quantile(x, q)), float(np.quantile(y, q))))

    return np.asarray(values, dtype=float)


def nonperiodic_histogram(points: np.ndarray, cfg: BasinConfig) -> np.ndarray:
    """Histograma normalizado de la sección de Poincaré."""
    x = np.clip(points[:, 0], cfg.hist_x_min, cfg.hist_x_max)
    y = np.clip(points[:, 1], cfg.hist_y_min, cfg.hist_y_max)

    hist, _x_edges, _y_edges = np.histogram2d(
        x,
        y,
        bins=(cfg.hist_bins_x, cfg.hist_bins_y),
        range=(
            (cfg.hist_x_min, cfg.hist_x_max),
            (cfg.hist_y_min, cfg.hist_y_max),
        ),
    )

    total = float(np.sum(hist))
    if total > 0.0:
        hist /= total

    return hist.ravel().astype(float)


def build_nonperiodic_feature(points: np.ndarray, cfg: BasinConfig) -> np.ndarray:
    stats = nonperiodic_statistics(points)
    hist = nonperiodic_histogram(points, cfg)
    return np.concatenate((stats, hist))


def nonperiodic_feature_dimension(cfg: BasinConfig) -> int:
    # 8 estadísticos básicos + 5 cuantiles de x e y + histograma.
    return 18 + cfg.hist_bins_x * cfg.hist_bins_y


# ============================================================
# CÁLCULO POR FILA: FUNCIÓN EJECUTADA EN CADA PROCESO
# ============================================================
def compute_row(
    ix: int,
    x0: float,
    y_values: np.ndarray,
    cfg: BasinConfig,
) -> Dict[str, np.ndarray]:
    ny = len(y_values)
    feature_dim = nonperiodic_feature_dimension(cfg)

    status = np.full(ny, STATUS_INTEGRATION_FAILURE, dtype=np.int8)
    period = np.zeros(ny, dtype=np.int16)
    period_error = np.full(ny, np.nan, dtype=np.float64)
    periodic_signature = np.full(
        (ny, cfg.p_max, 2), np.nan, dtype=np.float32
    )
    nonperiodic_feature = np.full(
        (ny, feature_dim), np.nan, dtype=np.float32
    )
    final_state = np.full((ny, 3), np.nan, dtype=np.float64)

    for iy, y0 in enumerate(y_values):
        initial_state = np.array([x0, float(y0), cfg.theta0], dtype=float)
        cell_status, points, u_end = integrate_poincare(initial_state, cfg)
        status[iy] = cell_status

        if cell_status != STATUS_OK or points is None or u_end is None:
            continue

        final_state[iy] = u_end
        p, error, orbit = detect_minimal_period(points, cfg)
        period[iy] = p
        period_error[iy] = error

        if p > 0 and orbit is not None:
            periodic_signature[iy, :p, :] = orbit.astype(np.float32)
        else:
            feature = build_nonperiodic_feature(points, cfg)
            nonperiodic_feature[iy] = feature.astype(np.float32)

    return {
        "ix": np.asarray([ix], dtype=np.int32),
        "status": status,
        "period": period,
        "period_error": period_error,
        "periodic_signature": periodic_signature,
        "nonperiodic_feature": nonperiodic_feature,
        "final_state": final_state,
    }


# ============================================================
# DISTANCIAS Y AGRUPAMIENTO DE ATRACTORES
# ============================================================
def hausdorff_distance(set_a: np.ndarray, set_b: np.ndarray) -> float:
    """Distancia de Hausdorff discreta entre dos conjuntos en R²."""
    differences = set_a[:, None, :] - set_b[None, :, :]
    distances = np.linalg.norm(differences, axis=2)
    return float(
        max(
            np.max(np.min(distances, axis=1)),
            np.max(np.min(distances, axis=0)),
        )
    )


def periodic_match(
    orbit: np.ndarray,
    prototype: np.ndarray,
    cfg: BasinConfig,
) -> Tuple[bool, float]:
    distance = hausdorff_distance(orbit, prototype)
    scale = max(
        1.0,
        float(np.ptp(orbit[:, 0])),
        float(np.ptp(orbit[:, 1])),
        float(np.ptp(prototype[:, 0])),
        float(np.ptp(prototype[:, 1])),
    )
    tolerance = (
        cfg.periodic_cluster_abs_tol
        + cfg.periodic_cluster_rel_tol * scale
    )
    return distance <= tolerance, distance


def nonperiodic_match(
    feature: np.ndarray,
    prototype: np.ndarray,
    cfg: BasinConfig,
) -> Tuple[bool, float, float]:
    """
    Compara dos signaturas no periódicas mediante:

    - estadísticos normalizados;
    - distancia de variación total de histogramas.
    """
    stats = feature[:18]
    proto_stats = prototype[:18]
    hist = feature[18:]
    proto_hist = prototype[18:]

    # Escalas de comparación para los 18 estadísticos.
    scales = np.asarray(
        [
            0.35,
            1.50,
            0.35,
            1.50,
            0.50,
            0.50,
            2.00,
            2.00,
            0.50,
            2.00,
            0.50,
            2.00,
            0.50,
            2.00,
            0.50,
            2.00,
            0.50,
            2.00,
        ],
        dtype=float,
    )

    stats_distance = float(
        np.max(np.abs(stats - proto_stats) / scales)
    )
    hist_distance = float(0.5 * np.sum(np.abs(hist - proto_hist)))

    matched = (
        stats_distance <= cfg.nonperiodic_stats_tol
        and hist_distance <= cfg.nonperiodic_hist_tol
    )
    return matched, stats_distance, hist_distance


@dataclass
class AttractorPrototype:
    label: int
    period: int
    representative_ix: int
    representative_iy: int
    representative_x0: float
    representative_y0: float
    representative_state: np.ndarray
    signature: np.ndarray
    count: int = 1
    dynamic_type: int = TYPE_UNCLASSIFIED
    spectrum: Optional[np.ndarray] = None
    e_div: float = float("nan")
    e_zero: float = float("nan")
    e_conv: float = float("nan")
    accepted: bool = False
    classification_basis: str = ""


def cluster_attractors(
    status_map: np.ndarray,
    period_map: np.ndarray,
    periodic_signatures: np.ndarray,
    nonperiodic_features: np.ndarray,
    final_states: np.ndarray,
    x_values: np.ndarray,
    y_values: np.ndarray,
    cfg: BasinConfig,
) -> Tuple[np.ndarray, List[AttractorPrototype]]:
    """Agrupamiento determinista por líderes en orden de la malla."""
    ny, nx = status_map.shape
    labels = np.zeros((ny, nx), dtype=np.int32)
    prototypes: List[AttractorPrototype] = []
    next_label = 1

    periodic_by_period: Dict[int, List[AttractorPrototype]] = {}
    nonperiodic_prototypes: List[AttractorPrototype] = []

    for iy in range(ny):
        for ix in range(nx):
            status = int(status_map[iy, ix])

            if status == STATUS_ESCAPE:
                labels[iy, ix] = TYPE_ESCAPE
                continue
            if status != STATUS_OK:
                labels[iy, ix] = TYPE_FAILURE
                continue

            p = int(period_map[iy, ix])
            state = final_states[iy, ix].copy()

            if p > 0:
                orbit = periodic_signatures[iy, ix, :p, :].astype(float)
                group = periodic_by_period.setdefault(p, [])
                chosen: Optional[AttractorPrototype] = None

                for proto in group:
                    matched, _distance = periodic_match(
                        orbit, proto.signature, cfg
                    )
                    if matched:
                        chosen = proto
                        break

                if chosen is None:
                    chosen = AttractorPrototype(
                        label=next_label,
                        period=p,
                        representative_ix=ix,
                        representative_iy=iy,
                        representative_x0=float(x_values[ix]),
                        representative_y0=float(y_values[iy]),
                        representative_state=state,
                        signature=orbit,
                        dynamic_type=TYPE_PERIODIC,
                    )
                    group.append(chosen)
                    prototypes.append(chosen)
                    next_label += 1
                else:
                    chosen.count += 1

                labels[iy, ix] = chosen.label
                continue

            feature = nonperiodic_features[iy, ix].astype(float)
            chosen = None
            best_score = float("inf")

            for proto in nonperiodic_prototypes:
                matched, stats_distance, hist_distance = nonperiodic_match(
                    feature, proto.signature, cfg
                )
                score = max(stats_distance, hist_distance)
                if matched and score < best_score:
                    chosen = proto
                    best_score = score

            if chosen is None:
                chosen = AttractorPrototype(
                    label=next_label,
                    period=0,
                    representative_ix=ix,
                    representative_iy=iy,
                    representative_x0=float(x_values[ix]),
                    representative_y0=float(y_values[iy]),
                    representative_state=state,
                    signature=feature,
                )
                nonperiodic_prototypes.append(chosen)
                prototypes.append(chosen)
                next_label += 1
            else:
                # Centroide incremental: el prototipo representa la distribución
                # media del grupo y no solamente la primera trayectoria encontrada.
                old_count = chosen.count
                chosen.signature = (
                    old_count * chosen.signature + feature
                ) / float(old_count + 1)
                chosen.count += 1

            labels[iy, ix] = chosen.label

    return labels, prototypes


# ============================================================
# ESPECTRO DE LYAPUNOV POR BENETTIN-QR
# ============================================================
def sort_spectrum_desc(lambdas: np.ndarray) -> np.ndarray:
    return np.sort(np.asarray(lambdas, dtype=float))[::-1]


def lyapunov_qr(
    u_start: np.ndarray,
    t_obs: float,
    cfg: BasinConfig,
) -> Tuple[bool, np.ndarray, np.ndarray]:
    if t_obs <= 0.0 or cfg.qr.dt_qr <= 0.0:
        return False, np.full(3, np.nan), np.full(3, np.nan)

    n_blocks = int(math.floor(t_obs / cfg.qr.dt_qr))
    if n_blocks < 1:
        return False, np.full(3, np.nan), np.full(3, np.nan)

    z = np.concatenate(
        (
            np.asarray(u_start, dtype=float),
            np.eye(3, dtype=float).ravel(),
        )
    )
    sums = np.zeros(3, dtype=float)
    identity = np.eye(3, dtype=float)
    t0 = 0.0

    for k in range(1, n_blocks + 1):
        t1 = t0 + cfg.qr.dt_qr

        try:
            sol = solve_ivp(
                fun=lambda t, zz: extended_system(
                    t, zz, cfg.A, cfg.omega, cfg.B
                ),
                t_span=(t0, t1),
                y0=z,
                method=cfg.integrator.method,
                rtol=cfg.integrator.rtol,
                atol=cfg.integrator.atol,
                max_step=cfg.integrator.max_step,
                dense_output=False,
            )
        except Exception:
            return False, np.full(3, np.nan), np.full(3, np.nan)

        if (not sol.success) or sol.y.shape[1] == 0:
            return False, np.full(3, np.nan), np.full(3, np.nan)

        z_end = sol.y[:, -1].astype(float)
        u_end = z_end[:3]
        u_end[2] = theta_mod(u_end[2])
        Q_end = z_end[3:].reshape(3, 3)

        Q_ortho, R = np.linalg.qr(Q_end)
        diagonal_sign = np.sign(np.diag(R))
        diagonal_sign[diagonal_sign == 0.0] = 1.0
        D = np.diag(diagonal_sign)
        Q_ortho = Q_ortho @ D
        R = D @ R

        ortho_error = np.linalg.norm(
            Q_ortho.T @ Q_ortho - identity, ord="fro"
        )
        if ortho_error > cfg.qr.ortho_tol:
            Q_ortho, R2 = np.linalg.qr(Q_ortho)
            signs2 = np.sign(np.diag(R2))
            signs2[signs2 == 0.0] = 1.0
            Q_ortho = Q_ortho @ np.diag(signs2)

        if cfg.qr.reqr_every and k % cfg.qr.reqr_every == 0:
            Q_ortho, R2 = np.linalg.qr(Q_ortho)
            signs2 = np.sign(np.diag(R2))
            signs2[signs2 == 0.0] = 1.0
            Q_ortho = Q_ortho @ np.diag(signs2)

        diag_R = np.maximum(np.abs(np.diag(R)), cfg.qr.eps)
        sums += np.log(diag_R)

        z = np.concatenate((u_end, Q_ortho.ravel()))
        t0 = t1

        if not np.all(np.isfinite(z)):
            return False, np.full(3, np.nan), np.full(3, np.nan)

    spectrum = sort_spectrum_desc(sums / (n_blocks * cfg.qr.dt_qr))
    return True, spectrum, u_end


def convergence_error(history: Sequence[np.ndarray]) -> float:
    if len(history) < 2:
        return float("nan")

    error = 0.0
    previous = np.asarray(history[0], dtype=float)
    for current in history[1:]:
        current = np.asarray(current, dtype=float)
        error = max(
            error,
            float(np.linalg.norm(current - previous, ord=np.inf)),
        )
        previous = current
    return error


def validated_spectrum(
    u_start: np.ndarray,
    cfg: BasinConfig,
) -> Tuple[bool, np.ndarray, float, float, float, List[np.ndarray]]:
    windows = tuple(
        sorted(
            set(
                int(value)
                for value in cfg.validation.windows
                if int(value) >= 1
            )
        )
    )
    if 1 not in windows:
        windows = (1,) + windows

    history: List[np.ndarray] = []

    for multiplier in windows:
        ok, spectrum, _u_end = lyapunov_qr(
            u_start,
            cfg.t_obs_base * float(multiplier),
            cfg,
        )
        if not ok:
            return (
                False,
                np.full(3, np.nan),
                float("nan"),
                float("nan"),
                float("nan"),
                history,
            )
        history.append(spectrum)

    chosen = history[-1]
    e_div = float(abs(np.sum(chosen) + cfg.A))
    e_zero = float(np.min(np.abs(chosen)))
    e_conv = convergence_error(history)

    accepted = (
        np.all(np.isfinite(chosen))
        and e_div <= cfg.validation.divergence_tol
        and e_zero <= cfg.validation.zero_tol
        and e_conv <= cfg.validation.convergence_tol
    )

    return accepted, chosen, e_div, e_zero, e_conv, history


def classify_prototype(proto: AttractorPrototype, cfg: BasinConfig) -> None:
    accepted, spectrum, e_div, e_zero, e_conv, history = validated_spectrum(
        proto.representative_state, cfg
    )

    proto.spectrum = spectrum
    proto.e_div = e_div
    proto.e_zero = e_zero
    proto.e_conv = e_conv
    proto.accepted = accepted

    if proto.period > 0:
        proto.dynamic_type = TYPE_PERIODIC
        proto.classification_basis = "recurrencia_estroboscopica"
        return

    structural_ok = (
        np.all(np.isfinite(spectrum))
        and e_div <= cfg.validation.divergence_tol
        and e_zero <= cfg.validation.zero_tol
    )

    # Para un atractor caótico, la estimación finita de lambda_1 puede
    # fluctuar entre ventanas largas sin satisfacer una tolerancia
    # absoluta extremadamente pequeña. La clasificación se acepta si
    # la positividad es robusta en TODAS las ventanas y, además, se
    # satisfacen las identidades estructurales de divergencia y del
    # exponente nulo. El catálogo conserva E_conv y accepted para que
    # la convergencia cuantitativa no se oculte.
    robust_positive = (
        structural_ok
        and len(history) >= 2
        and all(values[0] > cfg.chaos_tol for values in history)
    )

    lambda1, lambda2, lambda3 = spectrum

    if robust_positive:
        proto.dynamic_type = TYPE_CHAOTIC
        proto.classification_basis = "lambda1_positiva_en_todas_las_ventanas"
    elif (
        accepted
        and abs(lambda1) <= cfg.torus_zero_tol
        and abs(lambda2) <= cfg.torus_zero_tol
        and lambda3 < -cfg.torus_negative_tol
    ):
        proto.dynamic_type = TYPE_QUASIPERIODIC
        proto.classification_basis = "dos_exponentes_nulos_convergidos"
    else:
        proto.dynamic_type = TYPE_APERIODIC_UNRESOLVED
        proto.classification_basis = "clasificacion_no_concluyente"



# ============================================================
# CONSOLIDACIÓN DE CANDIDATOS NO PERIÓDICOS
# ============================================================
def nonperiodic_distances(
    feature: np.ndarray,
    prototype: np.ndarray,
) -> Tuple[float, float]:
    """Devuelve distancia normalizada de estadísticos y variación total."""
    stats = feature[:18]
    proto_stats = prototype[:18]
    hist = feature[18:]
    proto_hist = prototype[18:]

    scales = np.asarray(
        [
            0.35, 1.50, 0.35, 1.50, 0.50, 0.50, 2.00, 2.00,
            0.50, 2.00, 0.50, 2.00, 0.50, 2.00, 0.50, 2.00,
            0.50, 2.00,
        ],
        dtype=float,
    )
    stats_distance = float(np.max(np.abs(stats - proto_stats) / scales))
    hist_distance = float(0.5 * np.sum(np.abs(hist - proto_hist)))
    return stats_distance, hist_distance


def validated_nonperiodic_merge_match(
    first: AttractorPrototype,
    second: AttractorPrototype,
    cfg: BasinConfig,
) -> bool:
    """Criterio conservador para fusionar candidatos ya validados."""
    if first.period != 0 or second.period != 0:
        return False
    if first.dynamic_type != second.dynamic_type:
        return False
    if first.dynamic_type not in (
        TYPE_CHAOTIC,
        TYPE_QUASIPERIODIC,
        TYPE_APERIODIC_UNRESOLVED,
    ):
        return False

    stats_distance, hist_distance = nonperiodic_distances(
        first.signature,
        second.signature,
    )
    if stats_distance > cfg.nonperiodic_merge_stats_tol:
        return False
    if hist_distance > cfg.nonperiodic_merge_hist_tol:
        return False

    if first.spectrum is None or second.spectrum is None:
        return first.dynamic_type == TYPE_APERIODIC_UNRESOLVED

    if not (
        np.all(np.isfinite(first.spectrum))
        and np.all(np.isfinite(second.spectrum))
    ):
        return first.dynamic_type == TYPE_APERIODIC_UNRESOLVED

    if first.dynamic_type == TYPE_CHAOTIC:
        return bool(
            abs(float(first.spectrum[0] - second.spectrum[0]))
            <= cfg.chaotic_lambda_merge_tol
        )

    if first.dynamic_type == TYPE_QUASIPERIODIC:
        return bool(
            np.linalg.norm(first.spectrum - second.spectrum, ord=np.inf)
            <= cfg.quasiperiodic_lambda_merge_tol
        )

    return True


def consolidate_validated_prototypes(
    labels: np.ndarray,
    prototypes: Sequence[AttractorPrototype],
    cfg: BasinConfig,
) -> Tuple[np.ndarray, List[AttractorPrototype]]:
    """
    Fusiona candidatos no periódicos equivalentes después de validar sus
    signaturas de Lyapunov. Las órbitas periódicas nunca se fusionan aquí.
    """
    active = list(prototypes)
    label_map = labels.copy()
    changed = True

    while changed:
        changed = False
        for i in range(len(active)):
            if changed:
                break
            first = active[i]
            for j in range(i + 1, len(active)):
                second = active[j]
                if not validated_nonperiodic_merge_match(first, second, cfg):
                    continue

                total = first.count + second.count
                first.signature = (
                    first.count * first.signature
                    + second.count * second.signature
                ) / float(total)
                first.count = total

                # Conserva el representante con menor error estructural total.
                first_score = first.e_div + first.e_zero
                second_score = second.e_div + second.e_zero
                if second_score < first_score:
                    first.representative_ix = second.representative_ix
                    first.representative_iy = second.representative_iy
                    first.representative_x0 = second.representative_x0
                    first.representative_y0 = second.representative_y0
                    first.representative_state = second.representative_state
                    first.spectrum = second.spectrum
                    first.e_div = second.e_div
                    first.e_zero = second.e_zero
                    first.e_conv = second.e_conv
                    first.accepted = second.accepted
                    first.classification_basis = second.classification_basis

                label_map[label_map == second.label] = first.label
                del active[j]
                changed = True
                break

    # Renumeración compacta para producir mapas y catálogos estables.
    positive = [proto for proto in active if proto.label > 0]
    positive.sort(key=lambda proto: proto.label)
    remap = {proto.label: index + 1 for index, proto in enumerate(positive)}

    compact = label_map.copy()
    for old_label, new_label in remap.items():
        compact[label_map == old_label] = new_label

    for proto in positive:
        proto.label = remap[proto.label]

    return compact, positive


# ============================================================
# ARCHIVOS DE CONTROL Y ENSAMBLAJE
# ============================================================
def row_path(rows_dir: Path, ix: int) -> Path:
    return rows_dir / f"fila_{ix:05d}.npz"


def save_row(path: Path, result: Dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **result)


def load_row(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def assemble_rows(
    rows_dir: Path,
    x_values: np.ndarray,
    y_values: np.ndarray,
    cfg: BasinConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nx = len(x_values)
    ny = len(y_values)
    feature_dim = nonperiodic_feature_dimension(cfg)

    status_map = np.full(
        (ny, nx), STATUS_INTEGRATION_FAILURE, dtype=np.int8
    )
    period_map = np.zeros((ny, nx), dtype=np.int16)
    period_error_map = np.full((ny, nx), np.nan, dtype=np.float64)
    periodic_signatures = np.full(
        (ny, nx, cfg.p_max, 2), np.nan, dtype=np.float32
    )
    nonperiodic_features = np.full(
        (ny, nx, feature_dim), np.nan, dtype=np.float32
    )
    final_states = np.full((ny, nx, 3), np.nan, dtype=np.float64)

    for ix in range(nx):
        result = load_row(row_path(rows_dir, ix))
        status_map[:, ix] = result["status"]
        period_map[:, ix] = result["period"]
        period_error_map[:, ix] = result["period_error"]
        periodic_signatures[:, ix] = result["periodic_signature"]
        nonperiodic_features[:, ix] = result["nonperiodic_feature"]
        final_states[:, ix] = result["final_state"]

    return (
        status_map,
        period_map,
        period_error_map,
        periodic_signatures,
        nonperiodic_features,
        final_states,
    )


# ============================================================
# SALIDAS, CATÁLOGO Y FIGURAS
# ============================================================
def build_type_map(
    labels: np.ndarray,
    prototypes: Sequence[AttractorPrototype],
) -> np.ndarray:
    type_map = np.full(labels.shape, TYPE_UNCLASSIFIED, dtype=np.int16)
    type_map[labels == TYPE_ESCAPE] = TYPE_ESCAPE
    type_map[labels == TYPE_FAILURE] = TYPE_FAILURE

    by_label = {proto.label: proto.dynamic_type for proto in prototypes}
    for label, dynamic_type in by_label.items():
        type_map[labels == label] = dynamic_type

    return type_map


def save_catalog(
    path: Path,
    prototypes: Sequence[AttractorPrototype],
) -> None:
    fieldnames = [
        "label",
        "tipo",
        "periodo",
        "numero_de_celdas",
        "x0_representante",
        "y0_representante",
        "lambda1",
        "lambda2",
        "lambda3",
        "E_div",
        "E_zero",
        "E_conv",
        "espectro_aceptado",
        "criterio_clasificacion",
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for proto in prototypes:
            spectrum = (
                proto.spectrum
                if proto.spectrum is not None
                else np.full(3, np.nan)
            )
            writer.writerow(
                {
                    "label": proto.label,
                    "tipo": TYPE_NAMES[proto.dynamic_type],
                    "periodo": proto.period,
                    "numero_de_celdas": proto.count,
                    "x0_representante": proto.representative_x0,
                    "y0_representante": proto.representative_y0,
                    "lambda1": spectrum[0],
                    "lambda2": spectrum[1],
                    "lambda3": spectrum[2],
                    "E_div": proto.e_div,
                    "E_zero": proto.e_zero,
                    "E_conv": proto.e_conv,
                    "espectro_aceptado": int(proto.accepted),
                    "criterio_clasificacion": proto.classification_basis,
                }
            )


def save_metadata(
    path: Path,
    cfg: BasinConfig,
    script_path: Path,
    elapsed: float,
    n_attractors: int,
) -> None:
    try:
        script_hash = hashlib.sha256(script_path.read_bytes()).hexdigest()
    except OSError:
        script_hash = "no_disponible"

    metadata = {
        "script": script_path.name,
        "script_sha256": script_hash,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "elapsed_seconds": elapsed,
        "number_of_attractors": n_attractors,
        "config": asdict(cfg),
    }

    path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "CMU Serif",
                "Computer Modern Roman",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "cm",
            "font.size": 13,
            "axes.labelsize": 20,
            "axes.titlesize": 18,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
        }
    )


def attractor_colormap(number_of_attractors: int) -> ListedColormap:
    base = plt.get_cmap("tab20")
    colors = [(0.45, 0.45, 0.45, 1.0), (0.05, 0.05, 0.05, 1.0)]
    colors.extend(
        base(index % base.N)
        for index in range(max(1, number_of_attractors))
    )
    return ListedColormap(colors)


def plot_attractor_basin(
    labels: np.ndarray,
    prototypes: Sequence[AttractorPrototype],
    x_values: np.ndarray,
    y_values: np.ndarray,
    output: Path,
    cfg: BasinConfig,
) -> None:
    configure_plot_style()

    # Para la figura se recodifican escape/fallo como 0/1 y los
    # atractores como 2,3,...
    display = np.zeros_like(labels, dtype=int)
    display[labels == TYPE_FAILURE] = 0
    display[labels == TYPE_ESCAPE] = 1
    display[labels > 0] = labels[labels > 0] + 1

    n_attractors = len(prototypes)
    cmap = attractor_colormap(n_attractors)
    boundaries = np.arange(-0.5, n_attractors + 2.5, 1.0)
    norm = BoundaryNorm(boundaries, cmap.N)

    fig, ax = plt.subplots(figsize=(7.0, 6.2), dpi=300)
    ax.imshow(
        display,
        origin="lower",
        extent=(cfg.x_min, cfg.x_max, cfg.y_min, cfg.y_max),
        interpolation="nearest",
        aspect="equal",
        cmap=cmap,
        norm=norm,
    )
    ax.set_xlabel(r"$x_0$")
    ax.set_ylabel(r"$y_0$")
    ax.set_title(
        rf"$A={cfg.A:g},\ B={cfg.B:g},\ \omega={cfg.omega:g},\ "
        rf"\theta_0={cfg.theta0:g}$"
    )
    ax.set_xlim(cfg.x_min, cfg.x_max)
    ax.set_ylim(cfg.y_min, cfg.y_max)
    ax.tick_params(direction="out", length=4, width=0.9)

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_period_map(
    period_map: np.ndarray,
    status_map: np.ndarray,
    x_values: np.ndarray,
    y_values: np.ndarray,
    output: Path,
    cfg: BasinConfig,
) -> None:
    configure_plot_style()
    data = period_map.astype(float)
    data[status_map != STATUS_OK] = np.nan

    fig, ax = plt.subplots(figsize=(7.0, 6.2), dpi=300)
    finite_periods = data[np.isfinite(data)]
    period_vmax = (
        max(1, int(np.max(finite_periods)))
        if finite_periods.size
        else 1
    )

    image = ax.imshow(
        data,
        origin="lower",
        extent=(cfg.x_min, cfg.x_max, cfg.y_min, cfg.y_max),
        interpolation="nearest",
        aspect="equal",
        cmap="viridis",
        vmin=0,
        vmax=period_vmax,
    )
    ax.set_xlabel(r"$x_0$")
    ax.set_ylabel(r"$y_0$")
    ax.set_title("Periodo mínimo detectado; 0 = no periódico")
    fig.colorbar(image, ax=ax, label=r"$p$")
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_type_map(
    type_map: np.ndarray,
    output: Path,
    cfg: BasinConfig,
) -> None:
    configure_plot_style()

    codes = [
        TYPE_FAILURE,
        TYPE_ESCAPE,
        TYPE_UNCLASSIFIED,
        TYPE_PERIODIC,
        TYPE_QUASIPERIODIC,
        TYPE_CHAOTIC,
        TYPE_APERIODIC_UNRESOLVED,
    ]
    colors = [
        "black",
        "dimgray",
        "lightgray",
        "royalblue",
        "darkorange",
        "crimson",
        "gold",
    ]
    mapping = {code: index for index, code in enumerate(codes)}
    display = np.vectorize(mapping.get)(type_map)

    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, len(colors) + 0.5), cmap.N)

    fig, ax = plt.subplots(figsize=(7.0, 6.2), dpi=300)
    ax.imshow(
        display,
        origin="lower",
        extent=(cfg.x_min, cfg.x_max, cfg.y_min, cfg.y_max),
        interpolation="nearest",
        aspect="equal",
        cmap=cmap,
        norm=norm,
    )
    ax.set_xlabel(r"$x_0$")
    ax.set_ylabel(r"$y_0$")
    ax.set_title("Tipo dinámico del atractor")
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================
def config_fingerprint(cfg: BasinConfig) -> str:
    """
    Huella de los datos integrados. Excluye umbrales de agrupamiento y
    validación para que estos puedan modificarse sin repetir las trayectorias.
    """
    payload_dict = {
        "A": cfg.A,
        "B": cfg.B,
        "omega": cfg.omega,
        "theta0": cfg.theta0,
        "x_min": cfg.x_min,
        "x_max": cfg.x_max,
        "y_min": cfg.y_min,
        "y_max": cfg.y_max,
        "nx": cfg.nx,
        "ny": cfg.ny,
        "transient_periods": cfg.transient_periods,
        "poincare_points": cfg.poincare_points,
        "p_max": cfg.p_max,
        "period_abs_tol": cfg.period_abs_tol,
        "period_rel_tol": cfg.period_rel_tol,
        "period_min_comparisons": cfg.period_min_comparisons,
        "period_cycles_to_average": cfg.period_cycles_to_average,
        "hist_bins_x": cfg.hist_bins_x,
        "hist_bins_y": cfg.hist_bins_y,
        "hist_x_min": cfg.hist_x_min,
        "hist_x_max": cfg.hist_x_max,
        "hist_y_min": cfg.hist_y_min,
        "hist_y_max": cfg.hist_y_max,
        "integrator": asdict(cfg.integrator),
        "escape_radius": cfg.escape_radius,
    }
    payload = json.dumps(
        payload_dict, sort_keys=True, ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Cuenca de atracción del Duffing forzado con detección "
            "automática de periodos y coexistencia de atractores."
        )
    )
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILES.keys()),
        default="publication",
        help="smoke, diagnostic, publication o publication1001 (predeterminado: publication).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Número de procesos; por omisión se calcula automáticamente.",
    )
    parser.add_argument("--nx", type=int, default=None, help="Número de puntos en x0.")
    parser.add_argument("--ny", type=int, default=None, help="Número de puntos en y0.")
    parser.add_argument("--A", type=float, default=None, help="Amortiguamiento A.")
    parser.add_argument("--B", type=float, default=None, help="Forzamiento B.")
    parser.add_argument("--omega", type=float, default=None, help="Frecuencia omega.")
    parser.add_argument(
        "--output-dir", type=str, default=None, help="Directorio de salida."
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Ignora las filas existentes y vuelve a calcularlas.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    cfg = make_config(args.profile, args.workers)

    overrides: Dict[str, object] = {}
    if args.nx is not None:
        overrides["nx"] = max(2, int(args.nx))
    if args.ny is not None:
        overrides["ny"] = max(2, int(args.ny))
    if args.A is not None:
        overrides["A"] = float(args.A)
    if args.B is not None:
        overrides["B"] = float(args.B)
    if args.omega is not None:
        if args.omega == 0.0:
            raise ValueError("omega debe ser distinto de cero.")
        overrides["omega"] = float(args.omega)
    if args.output_dir is not None:
        overrides["output_dir"] = str(args.output_dir)
    if overrides:
        cfg = replace(cfg, **overrides)

    if args.restart:
        cfg = replace(cfg, resume=False)

    script_path = Path(__file__).resolve()
    output_dir = script_path.parent / cfg.output_dir
    fingerprint = config_fingerprint(cfg)
    rows_dir = output_dir / "filas" / fingerprint
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_dir.mkdir(parents=True, exist_ok=True)

    x_values = np.linspace(cfg.x_min, cfg.x_max, cfg.nx, dtype=float)
    y_values = np.linspace(cfg.y_min, cfg.y_max, cfg.ny, dtype=float)

    print("=" * 72)
    print("CUENCA DE ATRACCIÓN PUBLICABLE DEL OSCILADOR DE DUFFING")
    print("=" * 72)
    print(f"profile={cfg.profile}")
    print(f"A={cfg.A} | B={cfg.B} | omega={cfg.omega} | theta0={cfg.theta0}")
    print(
        f"x0=[{cfg.x_min},{cfg.x_max}] nx={cfg.nx} | "
        f"y0=[{cfg.y_min},{cfg.y_max}] ny={cfg.ny}"
    )
    print(
        f"transient_periods={cfg.transient_periods} | "
        f"poincare_points={cfg.poincare_points} | p_max={cfg.p_max}"
    )
    print(
        f"integrador={cfg.integrator.method} "
        f"rtol={cfg.integrator.rtol} atol={cfg.integrator.atol} "
        f"max_step={cfg.integrator.max_step}"
    )
    print(f"workers={cfg.n_workers} | resume={cfg.resume}")
    print(f"salida={output_dir}")
    print(f"config_fingerprint={fingerprint}")
    period = TWO_PI / abs(cfg.omega)
    orbit_time = (cfg.transient_periods + cfg.poincare_points) * period
    print(
        f"tiempo integrado por CI≈{orbit_time:.3f} "
        f"({cfg.transient_periods + cfg.poincare_points} periodos)"
    )
    print(
        "estimación inicial: ~18–28 h con 12 procesos; "
        "el ETA se recalculará con el rendimiento real."
    )
    print("=" * 72)

    start_time = time.perf_counter()
    missing: List[Tuple[int, float]] = []

    for ix, x0 in enumerate(x_values):
        path = row_path(rows_dir, ix)
        if cfg.resume and path.exists():
            continue
        missing.append((ix, float(x0)))

    if missing:
        with ProcessPoolExecutor(max_workers=cfg.n_workers) as executor:
            future_map = {
                executor.submit(compute_row, ix, x0, y_values, cfg): ix
                for ix, x0 in missing
            }

            completed = cfg.nx - len(missing)
            for future in as_completed(future_map):
                ix = future_map[future]
                try:
                    result = future.result()
                except Exception as exc:
                    for pending in future_map:
                        pending.cancel()
                    raise RuntimeError(
                        f"Falló la fila ix={ix}: {exc}"
                    ) from exc

                save_row(row_path(rows_dir, ix), result)
                completed += 1
                elapsed = time.perf_counter() - start_time
                newly_completed = completed - (cfg.nx - len(missing))
                rate = newly_completed / elapsed if elapsed > 0.0 else 0.0
                remaining = max(0, cfg.nx - completed)
                eta_seconds = remaining / rate if rate > 0.0 else float("inf")
                percent = 100.0 * completed / cfg.nx

                if math.isfinite(eta_seconds):
                    eta_clock = time.strftime(
                        "%Y-%m-%d %H:%M:%S",
                        time.localtime(time.time() + eta_seconds),
                    )
                    eta_text = (
                        f"ETA={eta_seconds / 3600.0:.2f} h "
                        f"({eta_clock})"
                    )
                else:
                    eta_text = "ETA=calculando"

                print(
                    f"[PROGRESO] fila {ix + 1:4d}/{cfg.nx} guardada | "
                    f"avance={completed}/{cfg.nx} ({percent:6.2f} %) | "
                    f"ritmo={rate * 3600.0:7.2f} filas/h | "
                    f"transcurrido={elapsed / 3600.0:6.2f} h | "
                    f"{eta_text}",
                    flush=True,
                )
    else:
        print("Todas las filas ya existen; se continúa con el ensamblaje.")

    print("Ensamblando la malla completa...")
    (
        status_map,
        period_map,
        period_error_map,
        periodic_signatures,
        nonperiodic_features,
        final_states,
    ) = assemble_rows(rows_dir, x_values, y_values, cfg)

    print("Agrupando atractores sin imponer un periodo predeterminado...")
    labels, prototypes = cluster_attractors(
        status_map,
        period_map,
        periodic_signatures,
        nonperiodic_features,
        final_states,
        x_values,
        y_values,
        cfg,
    )

    print(f"Atractores candidatos descubiertos: {len(prototypes)}")
    for index, proto in enumerate(prototypes, start=1):
        print(
            f"Validando atractor {index}/{len(prototypes)} | "
            f"label={proto.label} | periodo={proto.period} | "
            f"CI=({proto.representative_x0:.6g},"
            f"{proto.representative_y0:.6g},0)"
        )
        classify_prototype(proto, cfg)

    print("Consolidando candidatos no periódicos equivalentes...")
    labels_candidates = labels.copy()
    labels, prototypes = consolidate_validated_prototypes(
        labels,
        prototypes,
        cfg,
    )
    print(f"Atractores consolidados: {len(prototypes)}")

    type_map = build_type_map(labels, prototypes)

    np.save(output_dir / "malla_x0.npy", x_values)
    np.save(output_dir / "malla_y0.npy", y_values)
    np.save(output_dir / "cuenca_labels_candidatos.npy", labels_candidates)
    np.save(output_dir / "cuenca_labels.npy", labels)
    np.save(output_dir / "cuenca_tipos.npy", type_map)
    np.save(output_dir / "cuenca_periodos.npy", period_map)
    np.save(output_dir / "errores_periodicidad.npy", period_error_map)
    np.save(output_dir / "estado_integracion.npy", status_map)

    save_catalog(output_dir / "catalogo_atractores.csv", prototypes)

    plot_attractor_basin(
        labels,
        prototypes,
        x_values,
        y_values,
        output_dir / "cuenca_atractores_omega2.png",
        cfg,
    )
    plot_period_map(
        period_map,
        status_map,
        x_values,
        y_values,
        output_dir / "mapa_periodos_omega2.png",
        cfg,
    )
    plot_type_map(
        type_map,
        output_dir / "mapa_tipos_omega2.png",
        cfg,
    )

    elapsed = time.perf_counter() - start_time
    save_metadata(
        output_dir / "metadata.json",
        cfg,
        script_path,
        elapsed,
        len(prototypes),
    )
    (output_dir / "tiempo_total.txt").write_text(
        f"{elapsed:.12f}\n", encoding="utf-8"
    )

    print("=" * 72)
    print("RESUMEN")
    print("=" * 72)
    print(f"Celdas totales: {cfg.nx * cfg.ny}")
    print(f"Atractores consolidados: {len(prototypes)}")
    print(
        f"Periódicos: {sum(p.dynamic_type == TYPE_PERIODIC for p in prototypes)}"
    )
    print(
        "Cuasiperiódicos: "
        f"{sum(p.dynamic_type == TYPE_QUASIPERIODIC for p in prototypes)}"
    )
    print(f"Caóticos: {sum(p.dynamic_type == TYPE_CHAOTIC for p in prototypes)}")
    print(
        "No concluyentes: "
        f"{sum(p.dynamic_type == TYPE_APERIODIC_UNRESOLVED for p in prototypes)}"
    )
    print(f"Tiempo total: {elapsed:.1f} s")
    print(f"Resultados: {output_dir}")
    print("=" * 72)


if __name__ == "__main__":
    mp.freeze_support()
    main()
