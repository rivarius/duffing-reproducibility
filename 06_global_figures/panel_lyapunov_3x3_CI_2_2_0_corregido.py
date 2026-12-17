#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rc
from matplotlib.colors import Normalize

# ============================================================
# CONFIGURACION GENERAL
# ============================================================
# Panel 3x3 construido exclusivamente con las matrices de:
#
#     CI = (2, 2, 0)
#
# Filas:
#     omega = 0.5, 1, 2
#
# Columnas:
#     tres ventanas de ampliacion particulares.
#
# IMPORTANTE:
# Las ventanas de omega=0.5 son diferentes de las empleadas para
# omega=1 y omega=2. Esta distincion es necesaria para reproducir
# la figura de referencia.

BASE_DIR = Path(__file__).resolve().parent
OUT_PNG = BASE_DIR / "panel_lyapunov_3x3_CI_2_2_0_corregido.png"
DPI = 300

# ------------------------------------------------------------
# Estilo
# ------------------------------------------------------------
rc("text", usetex=True)
rc("font", family="serif", size=11)

CMAP_NAME = "Paired"
N_COLORES = 12
INTERPOLATION = "bilinear"

FIGSIZE = (12.0, 13.0)

TITLE_FONTSIZE = 18
LABEL_FONTSIZE = 15
TICK_FONTSIZE = 11
CBAR_LABEL_FONTSIZE = 25
CBAR_TICK_FONTSIZE = 11

BOX_ASPECT = 1.0

# Separacion horizontal y vertical de los nueve paneles.
WSPACE = 0.34
HSPACE = 0.16

# ------------------------------------------------------------
# Matrices: solo CI=(2,2,0)
# ------------------------------------------------------------
DATASETS = [
    {
        "omega": 0.5,
        "filename": "MatrizMaxLyapunov_omega0p5_CI_2_2_0_AxB.csv",
    },
    {
        "omega": 1.0,
        "filename": "MatrizMaxLyapunov_omega1_CI_2_2_0_AxB.csv",
    },
    {
        "omega": 2.0,
        "filename": "MatrizMaxLyapunov_omega2_CI_2_2_0_AxB.csv",
    },
]

# ------------------------------------------------------------
# Ventanas particulares por frecuencia
# ------------------------------------------------------------
# Estas ventanas reproducen la organizacion observada en la
# figura de referencia.
WINDOWS_BY_OMEGA = {
    0.5: [
        {
            "name": "omega0p5_B6_7",
            "A_ZOOM": (0.09, 0.25),
            "B_ZOOM": (6.0, 7.0),
            "a_ticks": np.linspace(0.09, 0.25, 6),
            "b_ticks": np.array([6.0, 7.0]),
            "a_fmt": "{:.2f}",
            "b_fmt": "{:.0f}",
        },
        {
            "name": "omega0p5_B25_40",
            "A_ZOOM": (0.00, 0.27),
            "B_ZOOM": (25.0, 40.0),
            "a_ticks": np.linspace(0.00, 0.27, 6),
            "b_ticks": np.arange(25.0, 40.1, 5.0),
            "a_fmt": "{:.2f}",
            "b_fmt": "{:.0f}",
        },
        {
            "name": "omega0p5_B30_34",
            "A_ZOOM": (0.13, 0.25),
            "B_ZOOM": (30.0, 34.0),
            "a_ticks": np.linspace(0.13, 0.25, 5),
            "b_ticks": np.arange(30.0, 34.1, 1.0),
            "a_fmt": "{:.2f}",
            "b_fmt": "{:.0f}",
        },
    ],
    1.0: [
        {
            "name": "omega1_B18_20",
            "A_ZOOM": (0.04, 0.12),
            "B_ZOOM": (18.0, 20.0),
            "a_ticks": np.arange(0.04, 0.1201, 0.01),
            "b_ticks": np.arange(18.0, 20.01, 0.5),
            "a_fmt": "{:.2f}",
            "b_fmt": "{:.1f}",
        },
        {
            "name": "omega1_B48_50",
            "A_ZOOM": (0.28, 0.34),
            "B_ZOOM": (48.0, 50.0),
            "a_ticks": np.arange(0.28, 0.3401, 0.01),
            "b_ticks": np.arange(48.0, 50.01, 0.5),
            "a_fmt": "{:.2f}",
            "b_fmt": "{:.1f}",
        },
        {
            "name": "omega1_B49p4_49p8",
            "A_ZOOM": (0.31, 0.33),
            "B_ZOOM": (49.4, 49.8),
            "a_ticks": np.arange(0.31, 0.3301, 0.005),
            "b_ticks": np.arange(49.4, 49.8001, 0.2),
            "a_fmt": "{:.3f}",
            "b_fmt": "{:.1f}",
        },
    ],
    2.0: [
        {
            "name": "omega2_B18_20",
            "A_ZOOM": (0.04, 0.12),
            "B_ZOOM": (18.0, 20.0),
            "a_ticks": np.arange(0.04, 0.1201, 0.01),
            "b_ticks": np.arange(18.0, 20.01, 0.5),
            "a_fmt": "{:.2f}",
            "b_fmt": "{:.1f}",
        },
        {
            "name": "omega2_B48_50",
            "A_ZOOM": (0.28, 0.34),
            "B_ZOOM": (48.0, 50.0),
            "a_ticks": np.arange(0.28, 0.3401, 0.01),
            "b_ticks": np.arange(48.0, 50.01, 0.5),
            "a_fmt": "{:.2f}",
            "b_fmt": "{:.1f}",
        },
        {
            "name": "omega2_B49p4_49p8",
            "A_ZOOM": (0.31, 0.33),
            "B_ZOOM": (49.4, 49.8),
            "a_ticks": np.arange(0.31, 0.3301, 0.005),
            "b_ticks": np.arange(49.4, 49.8001, 0.2),
            "a_fmt": "{:.3f}",
            "b_fmt": "{:.1f}",
        },
    ],
}

# ------------------------------------------------------------
# Escala cromatica compartida
# ------------------------------------------------------------
# "panel": usa solamente los valores contenidos en las nueve
# ventanas visibles.
#
# "all_data": usa las tres matrices globales completas.
COLOR_SCALE_MODE = "panel"

# Separacion entre etiquetas numericas de la barra cromatica.
CBAR_TICK_STEP = 0.025


# ============================================================
# UTILIDADES
# ============================================================
def localizar_csv(filename: str) -> Path:
    candidatos = [
        BASE_DIR / filename,
        BASE_DIR / "matrices_duffing_2cuencas" / filename,
    ]

    for ruta in candidatos:
        if ruta.is_file():
            return ruta

    revisadas = "\n".join(f"  {ruta}" for ruta in candidatos)
    raise FileNotFoundError(
        "No se encontro la matriz requerida.\n"
        f"Archivo: {filename}\n"
        f"Rutas revisadas:\n{revisadas}"
    )


def cargar_matriz_csv(ruta_csv: Path):
    df = pd.read_csv(ruta_csv, index_col=0)

    if df.empty:
        raise ValueError(f"La matriz esta vacia: {ruta_csv}")

    A_vals = df.index.to_numpy(dtype=float)
    B_vals = np.asarray([float(col) for col in df.columns], dtype=float)
    M = df.to_numpy(dtype=float)

    if M.shape != (A_vals.size, B_vals.size):
        raise ValueError(
            f"Dimensiones incompatibles en {ruta_csv.name}: "
            f"M={M.shape}, A={A_vals.size}, B={B_vals.size}."
        )

    if np.any(np.diff(A_vals) <= 0.0):
        raise ValueError(
            f"Los valores de A no son estrictamente crecientes: {ruta_csv}"
        )

    if np.any(np.diff(B_vals) <= 0.0):
        raise ValueError(
            f"Los valores de B no son estrictamente crecientes: {ruta_csv}"
        )

    if not np.all(np.isfinite(M)):
        raise ValueError(
            f"La matriz contiene valores no finitos: {ruta_csv}"
        )

    return A_vals, B_vals, M


def centers_to_edges(vals):
    vals = np.asarray(vals, dtype=float)

    if vals.size < 2:
        raise ValueError("Se requieren al menos dos puntos para construir bordes.")

    diferencias = np.diff(vals)

    if np.any(diferencias <= 0.0):
        raise ValueError("La malla debe ser estrictamente creciente.")

    edges = np.empty(vals.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (vals[:-1] + vals[1:])
    edges[0] = vals[0] - 0.5 * diferencias[0]
    edges[-1] = vals[-1] + 0.5 * diferencias[-1]

    return edges


def recortar_matriz(A_vals, B_vals, M, A_zoom, B_zoom):
    A_edges = centers_to_edges(A_vals)
    B_edges = centers_to_edges(B_vals)

    A0, A1 = map(float, A_zoom)
    B0, B1 = map(float, B_zoom)

    a_idx = np.where(
        (A_edges[:-1] < A1) & (A_edges[1:] > A0)
    )[0]

    b_idx = np.where(
        (B_edges[:-1] < B1) & (B_edges[1:] > B0)
    )[0]

    if a_idx.size == 0 or b_idx.size == 0:
        raise ValueError(
            f"El recorte quedo vacio: "
            f"A en [{A0},{A1}], B en [{B0},{B1}]."
        )

    Z_sub = M[np.ix_(a_idx, b_idx)]
    A_sub_edges = A_edges[a_idx[0]: a_idx[-1] + 2]
    B_sub_edges = B_edges[b_idx[0]: b_idx[-1] + 2]

    return {
        "Z": Z_sub,
        "A_edges": A_sub_edges,
        "B_edges": B_sub_edges,
        "A0": A0,
        "A1": A1,
        "B0": B0,
        "B1": B1,
    }


def verificar_malla_comun(mallas_A, mallas_B):
    A_ref = mallas_A[0]
    B_ref = mallas_B[0]

    for indice, A_vals in enumerate(mallas_A[1:], start=2):
        if (
            A_vals.size != A_ref.size
            or not np.allclose(A_vals, A_ref, atol=1e-12, rtol=0.0)
        ):
            raise ValueError(
                f"La malla de A de la matriz numero {indice} "
                "no coincide con la referencia."
            )

    for indice, B_vals in enumerate(mallas_B[1:], start=2):
        if (
            B_vals.size != B_ref.size
            or not np.allclose(B_vals, B_ref, atol=1e-12, rtol=0.0)
        ):
            raise ValueError(
                f"La malla de B de la matriz numero {indice} "
                "no coincide con la referencia."
            )


def recolectar_datos_panel():
    panel_data = []
    visibles = []
    completos = []
    mallas_A = []
    mallas_B = []

    for dataset in DATASETS:
        omega = float(dataset["omega"])
        ruta_csv = localizar_csv(dataset["filename"])
        A_vals, B_vals, M = cargar_matriz_csv(ruta_csv)

        mallas_A.append(A_vals)
        mallas_B.append(B_vals)
        completos.append(M.ravel())

        ventanas = []

        for cfg in WINDOWS_BY_OMEGA[omega]:
            recorte = recortar_matriz(
                A_vals,
                B_vals,
                M,
                A_zoom=cfg["A_ZOOM"],
                B_zoom=cfg["B_ZOOM"],
            )

            recorte["cfg"] = cfg
            ventanas.append(recorte)
            visibles.append(recorte["Z"].ravel())

        panel_data.append(
            {
                "omega": omega,
                "label": rf"$\omega = {omega:g}$",
                "ruta": ruta_csv,
                "M": M,
                "windows": ventanas,
            }
        )

        print(f"Leyendo matriz: {ruta_csv}")
        print(f"  omega = {omega:g}")
        print("  CI = (2,2,0)")
        print(f"  forma = {M.shape}")

    verificar_malla_comun(mallas_A, mallas_B)

    visibles = np.concatenate(visibles)
    completos = np.concatenate(completos)

    if COLOR_SCALE_MODE == "all_data":
        fuente = completos
    elif COLOR_SCALE_MODE == "panel":
        fuente = visibles
    else:
        raise ValueError(
            "COLOR_SCALE_MODE debe ser 'panel' o 'all_data'."
        )

    fuente = fuente[np.isfinite(fuente)]

    if fuente.size == 0:
        raise ValueError(
            "No existen valores finitos para construir la escala cromatica."
        )

    vmin = float(np.min(fuente))
    vmax = float(np.max(fuente))

    # Los exponentes maximos de estas matrices son no negativos.
    # Se fija el origen cromatico en cero para conservar una
    # interpretacion comun en todos los paneles.
    vmin = min(0.0, vmin)

    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-12

    return panel_data, vmin, vmax


def construir_ticks_colorbar(vmin, vmax, step):
    inicio = np.ceil((vmin - 1e-12) / step) * step
    fin = np.floor((vmax + 1e-12) / step) * step

    ticks = np.arange(inicio, fin + 0.5 * step, step)

    if ticks.size == 0:
        ticks = np.array([vmin, vmax], dtype=float)

    # Evita que el cero se muestre como -0.000 por redondeo
    # de punto flotante.
    ticks[np.isclose(ticks, 0.0, atol=1e-14, rtol=0.0)] = 0.0

    return ticks


# ============================================================
# GRAFICACION
# ============================================================
def graficar_panel(panel_data, vmin, vmax, out_png):
    fig = plt.figure(figsize=FIGSIZE)

    # Fila 0: barra cromatica horizontal.
    # Filas 1-3: panel 3x3.
    gs = fig.add_gridspec(
        nrows=4,
        ncols=3,
        height_ratios=[0.08, 1.0, 1.0, 1.0],
        hspace=0.34,
        wspace=WSPACE,
    )

    cax = fig.add_subplot(gs[0, :])

    axes = [
        [fig.add_subplot(gs[i + 1, j]) for j in range(3)]
        for i in range(3)
    ]

    cmap = plt.get_cmap(CMAP_NAME, N_COLORES)
    norm = Normalize(vmin=vmin, vmax=vmax)

    mappable = None

    for i, fila in enumerate(panel_data):
        for j, ventana in enumerate(fila["windows"]):
            ax = axes[i][j]
            cfg = ventana["cfg"]

            im = ax.imshow(
                ventana["Z"],
                origin="lower",
                aspect="auto",
                extent=[
                    ventana["B_edges"][0],
                    ventana["B_edges"][-1],
                    ventana["A_edges"][0],
                    ventana["A_edges"][-1],
                ],
                cmap=cmap,
                norm=norm,
                interpolation=INTERPOLATION,
            )

            mappable = im

            ax.set_xlim(ventana["B0"], ventana["B1"])
            ax.set_ylim(ventana["A0"], ventana["A1"])
            ax.set_box_aspect(BOX_ASPECT)

            ax.set_xlabel(r"$B$", fontsize=LABEL_FONTSIZE)
            ax.set_ylabel(r"$A$", fontsize=LABEL_FONTSIZE)
            ax.set_title(
                fila["label"],
                fontsize=TITLE_FONTSIZE,
                pad=6,
            )

            ax.set_xticks(cfg["b_ticks"])
            ax.set_yticks(cfg["a_ticks"])

            ax.set_xticklabels(
                [
                    rf"${cfg['b_fmt'].format(valor)}$"
                    for valor in cfg["b_ticks"]
                ],
                fontsize=TICK_FONTSIZE,
            )

            ax.set_yticklabels(
                [
                    rf"${cfg['a_fmt'].format(valor)}$"
                    for valor in cfg["a_ticks"]
                ],
                fontsize=TICK_FONTSIZE,
            )

    if mappable is None:
        raise RuntimeError(
            "No fue posible construir el objeto de la barra cromatica."
        )

    cbar_ticks = construir_ticks_colorbar(
        vmin,
        vmax,
        CBAR_TICK_STEP,
    )

    cbar = fig.colorbar(
        mappable,
        cax=cax,
        orientation="horizontal",
        ticks=cbar_ticks,
    )

    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")

    cbar.set_label(
        r"$\lambda_{\max}$",
        fontsize=CBAR_LABEL_FONTSIZE,
        labelpad=8,
    )

    cbar.ax.tick_params(
        axis="x",
        top=True,
        bottom=False,
        labeltop=True,
        labelbottom=False,
        labelsize=CBAR_TICK_FONTSIZE,
        pad=3,
    )

    cbar.ax.set_xticklabels(
        [rf"${valor:.3f}$" for valor in cbar_ticks]
    )

    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.055,
        top=0.955,
    )

    fig.savefig(
        out_png,
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================
def main():
    panel_data, vmin, vmax = recolectar_datos_panel()

    print(
        "Escala cromatica compartida: "
        f"vmin={vmin:.12g}, vmax={vmax:.12g}"
    )
    print(f"Guardando panel en: {OUT_PNG}")

    graficar_panel(
        panel_data,
        vmin,
        vmax,
        OUT_PNG,
    )

    print("Listo.")


if __name__ == "__main__":
    main()
