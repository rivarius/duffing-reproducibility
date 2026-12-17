# Historical Duffing5 provenance

The production campaign was developed over several months with members of one `Duffing5` code family. The normalized implementation recommended for reproduction is `../01_core/Duffing5_canonical.py`.

## Historical members identified

| omega | initial condition | historical member |
|---:|---|---|
| 0.5 | (2,2,0) | `Duffing5omega0cinco.py` |
| 1 | (2,2,0) | `Duffing5.py` |
| 2 | (2,2,0) | `Duffing5omega2.py` |
| 0.5 | (-2,-2,0) | `Duffing5omega0p5ITZIANA.py` |
| 1 | (-2,-2,0) | `Duffing5omega2ITZIANAomega1.py` |
| 2 | (-2,-2,0) | `Duffing5omega2ITZIANAomega2.py` |

`scripts_available/` contains the exact archived source bytes that were recoverable from the working archive for all six historical members, including the recovered omega=0.5, CI=(-2,-2,0) source. This does not affect reproduction because `Duffing5_canonical.py` parameterizes all six runs explicitly.

## Canonical normalization

The validation-enabled historical family could replace the base `Tobs=126` spectrum by a longer validation-window spectrum at selected validation nodes. `Duffing5_canonical.py` separates these roles: the principal `lambda1,lambda2,lambda3` columns always correspond to `Tobs=126`; longer windows are stored only as diagnostics.
