# Full recomputation

For routine validation, use `python 11_reproducibility/verify_repository.py` followed by `python 11_reproducibility/quick_replay.py`. For the expensive independent regeneration:

- Global fields: `python 01_core/Duffing5_canonical.py --omega 1.0 --ci plus --profile publication --workers N`, using each of the three frequencies and both initial states. Use `--help` for the actual CLI and substitute a suitable worker count. The main output uses the 126-unit observation window.
- Figure 7: the original `08_basin_omega2/cuencaOmega2UnDia.py` and its configuration (inside the archived ZIP) are the historical route. Use `--help` for the available controls. The simplified canonical generator is not the historical classification algorithm.
- Figure 8: `09_basin_P4P4/generate_basin_P4P4_canonical.py` provides an independent full-grid route. The archived continued/reclassified arrays and their metadata are provided in `09_basin_P4P4/precomputed/`.
- Representative transient audits: `python 07_local_dynamics/transient_reaudit.py`.

Full recomputation can differ at finite-time basin boundaries owing to numerical sensitivity and the computational environment. Preserve the original archives as the reference production data.
