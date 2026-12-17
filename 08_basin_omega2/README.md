# Figure 7: period-3 / chaotic classifications at omega=2

The coordinate is (A,B,omega)=(0.29,49.5,2). The representative initial states are (-4,-4,0) and (-2.848,-4,0).

The original numerical archive `precomputed/salidas_cuencaOmega2_un_dia.zip` contains the coordinate arrays, type and label maps, periods, status and error data, attractor catalog, configuration and row checkpoints. Its metadata specifies 501 x 501 points on [-4,4]^2, 40 discarded forcing periods, and the numerical classification thresholds. The original generator `cuencaOmega2UnDia.py` has the exact SHA-256 recorded in that metadata.

The archive contains 134331 period-3 cells and 116670 cells classified as chaotic by the numerical criteria. All integration-status entries are zero. These are finite-time numerical classifications, not mathematical certification.

Run `python 08_basin_omega2/make_figure_7_quick.py` to rebuild the panel from the numerical basin and representative integrations. The older PNG is a reference only. The simplified canonical generator is an exploratory alternative, not a substitute for the exact historical classifier.
