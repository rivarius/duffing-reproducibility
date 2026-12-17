# Floquet and symmetry verification for the P4/P4 pair

Run:

```bash
python verify_p4_isospectral_symmetry.py
```

The script independently verifies the period-four pair for `(A,B,omega)=(0.444444,43.45,1)`, including:

- stroboscopic Hausdorff separation;
- symmetry-map Hausdorff error;
- transverse Floquet multiplier moduli;
- the product constraint `mu1*mu2 = exp(-4*A*Tf)`;
- transverse Lyapunov/Floquet rates;
- spectral equality between the symmetry-related cycles.

The machine-readable output is `p4_isospectral_verification.json`.

`historical_audit/` preserves the earlier independent P4 audit, including the two four-point cycles, Floquet table, transient convergence audit, and symmetry-transformed orbit.
