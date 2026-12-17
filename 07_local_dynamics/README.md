# Local dynamics and prolonged-transient audits

This directory contains the independent reintegration audit used to distinguish long transients from persistent coexistence at the representative parameter coordinates.

Files:

- `transient_reaudit.py` — reintegrates the four representative cases after discarded transients of 10, 20, 40, 80, and 160 forcing periods and computes the Lyapunov spectrum with Benettin-QR.
- `representative_transient_audit.csv` — archived numerical output of that audit.
- `audit_global.py` — global-spectrum audit over the six stored data sets.
- `global_map_audit.csv` — global counts and discrepancy statistics.
- `global_map_signature_counts.json` — full sign-signature counts.

The expensive audits need not be rerun for quick replay; their source and numerical outputs are both retained.
