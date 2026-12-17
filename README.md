# Initial-condition-dependent Lyapunov maps and isospectral cycles in the forced Duffing oscillator

Source code accompanying the manuscript by Juan José Rivas-Ramírez and Joaquín Estévez Delgado.

The autonomous forced Duffing system is

```text
dx/dt = y
dy/dt = -A y - x^3 + B cos(theta)
dtheta/dt = omega
```

The global sweep uses 100 damping values, 1001 forcing amplitudes, three frequencies (0.5, 1, 2) and two initial states (2,2,0) and (-2,-2,0), giving 600,600 initial-value problems.

## Repository contents

This source-code deposit contains all 28 Python programs from the validated reproducibility package, including the six historical generators and the parameterized canonical implementation.

| Directory | Programs |
|---|---|
| 01_core | Duffing5 numerical generator |
| 02_legacy_provenance | Six archived production generators |
| 04_matrix_builder | Matrix reconstruction and verification |
| 06_global_figures | Global maps, overlays, and figure-generation scripts |
| 07_local_dynamics | Global statistics and transient audits |
| 08_basin_omega2 | Historical basin generator, local verification, and Figure 7 replay |
| 09_basin_P4P4 | P4/P4 basin generator and Figure 8 replay |
| 10_floquet_symmetry | Floquet and spatiotemporal symmetry verification |
| 11_reproducibility | Environment, verification and replay entry points |

## Running the code

Use Python 3.13 and install the dependencies:

```bash
python -m venv .venv
# Activate the virtual environment for your platform.
python -m pip install -r 11_reproducibility/requirements.txt
python 01_core/Duffing5_canonical.py --help
```

See [Full reproduction guide](11_reproducibility/FULL_REPRODUCTION.md) for the computational workflow. The canonical generator uses a common observation window of T=126; historical longer-window estimates are retained as validation diagnostics and are not substituted for base-window values.

## Data availability and scope

This revision publishes the programs and supporting technical documentation. The original ZIP archives, publication matrices, numerical basin arrays, archived figures, and corresponding full-package manifests have not yet been deposited here. Consequently, the dataset-dependent verification and quick-replay commands require the accompanying numerical package before they can run end to end. References to archived numerical inputs in the subdirectory guides describe the complete reproducibility package, not files already present in this source-code revision. No claim of complete archival reproducibility is made for this revision alone.

## Citation and licensing

See `CITATION.cff`. Source code is covered by the accompanying MIT license. Numerical data and derived figures have a separate CC BY 4.0 license. No DOI is assigned to this repository.
