import os
import re
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.colors import Normalize

# ============================================================
# CONFIGURACION GENERAL
# ============================================================
# El script asume que esta colocado en el directorio padre que contiene:
#   omega0cinco/
#   omega1/
#   omega2/
#
# Dentro de cada carpeta pueden existir directamente los .dat o subcarpetas
# con ellos. La salida se guarda como PNG en el mismo directorio padre.

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PNG = os.path.join(BASE_DIR, "panel_lyapunov_3x3.png")
DPI = 300

# ------------------------------------------------------------
# Estilo de texto
# ------------------------------------------------------------
rc("text", usetex=True)
rc("font", family="serif", size=11)

# ------------------------------------------------------------
# Parametros graficos
# ------------------------------------------------------------
CMAP = "Paired"
INTERPOLATION = "bilinear"

# Figura vertical tipo articulo, pensada para ocupar toda la hoja al insertarla
FIGSIZE = (12, 13)

TITLE_FONTSIZE = 18
LABEL_FONTSIZE = 15
TICK_FONTSIZE = 11
CBAR_LABEL_FONTSIZE = 25

# Espaciado entre paneles
WSPACE = 0.54
HSPACE = -0.35

# Relacion de aspecto del recuadro del panel
BOX_ASPECT = 1.0

# ------------------------------------------------------------
# Filas del panel
# ------------------------------------------------------------
# expected_omega blinda la asignacion carpeta -> valor de omega.
# Si por error una carpeta contiene archivos de otro omega, el script se detiene.
DATASETS = [
    {
        "expected_omega": 0.5,
        "dir": os.path.join(BASE_DIR, "omega0cinco"),
    },
    {
        "expected_omega": 1.0,
        "dir": os.path.join(BASE_DIR, "omega1"),
    },
    {
        "expected_omega": 2.0,
        "dir": os.path.join(BASE_DIR, "omega2"),
    },
]

# ------------------------------------------------------------
# Columnas del panel: ordenadas de menor a mayor en B
# ------------------------------------------------------------
WINDOWS = [
    {
        "name": "zoom_B18_20",
        "A_ZOOM": (0.04, 0.12),
        "B_ZOOM": (18.0, 20.0),
        "a_tick_step": 0.01,
        "b_tick_step": 0.5,
        "a_fmt": "{:.2f}",
        "b_fmt": "{:.1f}",
    },
    {
        "name": "zoom_B48_50",
        "A_ZOOM": (0.28, 0.34),
        "B_ZOOM": (48.0, 50.0),
        "a_tick_step": 0.01,
        "b_tick_step": 0.5,
        "a_fmt": "{:.2f}",
        "b_fmt": "{:.1f}",
    },
    {
        "name": "zoom_B49p4_49p8",
        "A_ZOOM": (0.31, 0.33),
        "B_ZOOM": (49.4, 49.8),
        "a_tick_step": 0.005,
        "b_tick_step": 0.2,
        "a_fmt": "{:.3f}",
        "b_fmt": "{:.1f}",
    },
]

# ------------------------------------------------------------
# Escala de color compartida
# ------------------------------------------------------------
# "panel"   -> usa solo los datos visibles dentro de las 9 subfiguras
# "all_data"-> usa la totalidad de las matrices M(A,B)
COLOR_SCALE_MODE = "panel"


# ============================================================
# UTILIDADES
# ============================================================
def token_a_float(token: str) -> float:
    return float(token.replace("menos", "-").replace("punto", "."))


# Acepta tanto archivos del formato nuevo:
#   EspectroLEduffing5_A_..._omega_....dat
# como del formato previo:
#   EspectroLEduffing_A_..._omega_....dat
PATTERN_DAT = re.compile(r"EspectroLEduffing(?:5)?_A_([A-Za-z0-9]+)_omega_([A-Za-z0-9]+)\.dat$")


def extraer_parametros(nombre_archivo: str):
    base = os.path.basename(nombre_archivo)
    m = PATTERN_DAT.search(base)
    if m is None:
        raise ValueError(f"No se pudieron extraer parametros de: {nombre_archivo}")
    A_token = m.group(1)
    omega_token = m.group(2)
    A_val = token_a_float(A_token)
    omega_val = token_a_float(omega_token)
    return A_val, omega_val, A_token, omega_token



def listar_archivos_dat(directorio: str):
    archivos = glob.glob(os.path.join(directorio, "**", "*.dat"), recursive=True)
    archivos = [f for f in archivos if "_TRACE_" not in os.path.basename(f)]
    archivos = [f for f in archivos if PATTERN_DAT.search(os.path.basename(f))]
    archivos = sorted(archivos, key=lambda f: extraer_parametros(f)[0])

    if not archivos:
        raise FileNotFoundError(f"No se encontraron archivos .dat validos en {directorio}")

    return archivos



def construir_matriz_maxima(directorio: str):
    archivos = listar_archivos_dat(directorio)

    A_vals = []
    B_ref = None
    M = []
    omega_ref = None

    for archivo in archivos:
        A_val, omega_val, _, _ = extraer_parametros(archivo)

        if omega_ref is None:
            omega_ref = omega_val
        elif not np.isclose(omega_val, omega_ref, atol=1e-14, rtol=0.0):
            raise ValueError(
                f"Se detectaron archivos con distintos valores de omega en {directorio}"
            )

        datos = np.loadtxt(archivo, comments="#")
        if datos.ndim == 1:
            datos = datos.reshape(1, -1)

        # En ambos formatos, las columnas de interes son:
        # col 0 = B, cols 1:4 = lambda1, lambda2, lambda3
        if datos.shape[1] < 4:
            raise ValueError(
                f"El archivo {archivo} no tiene suficientes columnas para leer las lambdas."
            )

        B = datos[:, 0]
        lambdas = datos[:, 1:4]
        lambda_max = np.nanmax(lambdas, axis=1)

        if B_ref is None:
            B_ref = B.copy()
        else:
            if len(B) != len(B_ref) or not np.allclose(B, B_ref, atol=1e-12, rtol=0.0):
                raise ValueError(f"La malla de B no coincide en el archivo {archivo}")

        A_vals.append(A_val)
        M.append(lambda_max)

    A_vals = np.array(A_vals, dtype=float)
    B_vals = np.array(B_ref, dtype=float)
    M = np.array(M, dtype=float)

    return A_vals, B_vals, M, float(omega_ref)



def centers_to_edges(vals):
    vals = np.asarray(vals, dtype=float)
    if vals.size < 2:
        raise ValueError("Se requieren al menos dos puntos para construir bordes.")
    dif = np.diff(vals)
    edges = np.empty(vals.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (vals[:-1] + vals[1:])
    edges[0] = vals[0] - 0.5 * dif[0]
    edges[-1] = vals[-1] + 0.5 * dif[-1]
    return edges



def construir_ticks(v0, v1, step):
    start = np.floor(v0 / step) * step
    ticks = np.arange(start, v1 + 1e-12, step)
    ticks = ticks[(ticks >= v0 - 1e-12) & (ticks <= v1 + 1e-12)]
    return ticks



def recortar_matriz(A_vals, B_vals, M, A_zoom=None, B_zoom=None):
    A_edges = centers_to_edges(A_vals)
    B_edges = centers_to_edges(B_vals)

    if A_zoom is None:
        A0, A1 = float(A_edges[0]), float(A_edges[-1])
    else:
        A0, A1 = A_zoom

    if B_zoom is None:
        B0, B1 = float(B_edges[0]), float(B_edges[-1])
    else:
        B0, B1 = B_zoom

    a_idx = np.where((A_edges[:-1] < A1) & (A_edges[1:] > A0))[0]
    b_idx = np.where((B_edges[:-1] < B1) & (B_edges[1:] > B0))[0]

    if a_idx.size == 0 or b_idx.size == 0:
        raise ValueError(
            f"El zoom quedo vacio. Revisa A∈[{A0},{A1}] y B∈[{B0},{B1}]."
        )

    Z_sub = M[np.ix_(a_idx, b_idx)]
    A_sub_edges = A_edges[a_idx[0]: a_idx[-1] + 2]
    B_sub_edges = B_edges[b_idx[0]: b_idx[-1] + 2]

    return Z_sub, A_sub_edges, B_sub_edges, A0, A1, B0, B1



def recolectar_datos_panel():
    panel_data = []
    visibles = []
    all_full = []

    for ds in DATASETS:
        A_vals, B_vals, M, omega_ref = construir_matriz_maxima(ds["dir"])

        # Blindaje: valida que la carpeta correcta contenga el omega correcto.
        if not np.isclose(omega_ref, ds["expected_omega"], atol=1e-12, rtol=0.0):
            raise ValueError(
                f"En {ds['dir']} se esperaba omega={ds['expected_omega']}, "
                f"pero los archivos contienen omega={omega_ref}."
            )

        print(f"Leyendo carpeta: {ds['dir']}")
        print(f"  omega detectado = {omega_ref:g}")
        print(f"  forma de la matriz M = {M.shape}")

        all_full.append(M.ravel())
        fila = {
            "label": rf"$\omega = {omega_ref:g}$",
            "omega": omega_ref,
            "A_vals": A_vals,
            "B_vals": B_vals,
            "M": M,
            "windows": [],
        }

        for win in WINDOWS:
            Z_sub, A_edges_sub, B_edges_sub, A0, A1, B0, B1 = recortar_matriz(
                A_vals, B_vals, M,
                A_zoom=win["A_ZOOM"],
                B_zoom=win["B_ZOOM"],
            )
            visibles.append(Z_sub.ravel())
            fila["windows"].append({
                "cfg": win,
                "Z": Z_sub,
                "A_edges": A_edges_sub,
                "B_edges": B_edges_sub,
                "A0": A0,
                "A1": A1,
                "B0": B0,
                "B1": B1,
            })

        panel_data.append(fila)

    visibles = np.concatenate(visibles) if visibles else np.array([0.0])
    all_full = np.concatenate(all_full) if all_full else np.array([0.0])

    fuente = all_full if COLOR_SCALE_MODE == "all_data" else visibles
    fuente = fuente[np.isfinite(fuente)]

    if fuente.size == 0:
        raise ValueError("No hay datos finitos para construir la escala de color.")

    vmin = float(np.nanmin(fuente))
    vmax = float(np.nanmax(fuente))
    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-12

    return panel_data, vmin, vmax


# ============================================================
# GRAFICACION
# ============================================================
def graficar_panel(panel_data, vmin, vmax, out_png):
    fig = plt.figure(figsize=FIGSIZE)
    gs = fig.add_gridspec(
        3,
        4,
        width_ratios=[1.0, 1.0, 1.0, 0.10],
        wspace=WSPACE,
        hspace=HSPACE,
    )

    axes = [[fig.add_subplot(gs[i, j]) for j in range(3)] for i in range(3)]
    cax = fig.add_subplot(gs[:, 3])

    norm = Normalize(vmin=vmin, vmax=vmax)
    mappable = None

    for i, fila in enumerate(panel_data):
        for j, w in enumerate(fila["windows"]):
            ax = axes[i][j]

            im = ax.imshow(
                w["Z"],
                origin="lower",
                aspect="auto",
                extent=[
                    w["B_edges"][0],
                    w["B_edges"][-1],
                    w["A_edges"][0],
                    w["A_edges"][-1],
                ],
                cmap=CMAP,
                norm=norm,
                interpolation=INTERPOLATION,
            )
            mappable = im

            ax.set_xlim(w["B0"], w["B1"])
            ax.set_ylim(w["A0"], w["A1"])
            ax.set_box_aspect(BOX_ASPECT)

            ax.set_xlabel(r"$B$", fontsize=LABEL_FONTSIZE)
            ax.set_ylabel(r"$A$", fontsize=LABEL_FONTSIZE)
            ax.set_title(fila["label"], fontsize=TITLE_FONTSIZE, pad=6)

            b_ticks = construir_ticks(w["B0"], w["B1"], w["cfg"]["b_tick_step"])
            a_ticks = construir_ticks(w["A0"], w["A1"], w["cfg"]["a_tick_step"])

            ax.set_xticks(b_ticks)
            ax.set_yticks(a_ticks)
            ax.set_xticklabels(
                [rf"${w['cfg']['b_fmt'].format(x)}$" for x in b_ticks],
                fontsize=TICK_FONTSIZE,
            )
            ax.set_yticklabels(
                [rf"${w['cfg']['a_fmt'].format(x)}$" for x in a_ticks],
                fontsize=TICK_FONTSIZE,
            )

    if mappable is None:
        raise RuntimeError("No se pudo construir el mappable para la colorbar.")

    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label(r"$\lambda_{\max}$", fontsize=CBAR_LABEL_FONTSIZE)
    cbar.ax.tick_params(labelsize=TICK_FONTSIZE)

    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================
def main():
    panel_data, vmin, vmax = recolectar_datos_panel()

    print(f"Escala de color compartida: vmin={vmin:.12g}, vmax={vmax:.12g}")
    print(f"Guardando panel en: {OUT_PNG}")

    graficar_panel(panel_data, vmin, vmax, OUT_PNG)

    print("Listo.")


if __name__ == "__main__":
    main()
