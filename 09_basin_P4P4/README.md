# Figure 8: isospectral P4/P4 coexistence at omega=1

Local coordinate:

```text
(A,B,omega) = (0.444444,43.45,1)
```

The expensive 501x501 basin was continued/reclassified after the initial stage. The final corrected classification is stored directly as

```text
precomputed/cuenca_corregida_codigos.npy
```

with codes `1` and `2` for the two period-four attractors. The final counts are 125,114 and 125,887, respectively, with no unresolved cells.

## Quick replay

`make_figure_8_quick.py` reads the corrected basin directly, uses the audited four-point stroboscopic cycles from `10_floquet_symmetry/historical_audit/`, and reintegrates only the two representative trajectories for the phase/time panels.

This closes the former provenance ambiguity in which the historical plotting script expected a manually renamed `cuenca_tipos.npy`: the canonical replay performs no rename and reads `cuenca_corregida_codigos.npy` explicitly.

## Full recomputation

`generate_basin_P4P4_canonical.py` supplies an expensive full-grid route using the audited P4 reference sets and a Hausdorff-distance classification after a discarded transient.

The original continuation outputs, distance fields, period counts, and metadata are retained in `precomputed/`.
