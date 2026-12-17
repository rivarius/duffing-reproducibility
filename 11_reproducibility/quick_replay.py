#!/usr/bin/env python3
"""Quick replay of the computational results without repeating week-scale runs.

This command verifies the six raw Lyapunov archives, rebuilds Figures 1--6
from archived data, replays Figure 7 using lightweight trajectory/Poincare
integration plus the archived numerical basin, replays Figure 8 from the corrected
501x501 basin data, and reruns the P4/P4 Floquet/symmetry verification.
"""
from __future__ import annotations
from pathlib import Path
import argparse, json, os, subprocess, sys, time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'11_reproducibility'/'quick_replay_figures'
OUT.mkdir(parents=True,exist_ok=True)

def run(cmd,cwd=None):
    t=time.time(); print('+',' '.join(map(str,cmd)),flush=True)
    cp=subprocess.run([str(x) for x in cmd],cwd=cwd or ROOT,check=True,capture_output=True,text=True,env={**os.environ,'MPLBACKEND':'Agg'})
    if cp.stdout: print(cp.stdout.strip())
    if cp.stderr: print(cp.stderr.strip(),file=sys.stderr)
    return time.time()-t

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--verify-matrices',action='store_true',help='rerun the exact 6/6 raw-to-matrix audit before plotting'); a=ap.parse_args()
    py=sys.executable; timings={}
    if True:
        timings['matrix_6of6']=run([py,'verify_raw_to_matrices_6of6.py'],ROOT/'11_reproducibility')
    else:
        timings['matrix_6of6']='skipped; use --verify-matrices for the exact 600600-value audit'
    timings['figure_1']=run([py,'make_figure_1.py','--matrix-dir','../05_matrices','--output',OUT/'Figure_1_quick_replay.png'],ROOT/'06_global_figures')
    timings['figures_2_3']=run([py,'make_figures_2_3.py','--matrix-dir','../05_matrices','--out-dir',OUT],ROOT/'06_global_figures')
    timings['figures_4_6']=run([py,'make_figures_4_6.py','--raw-dir','../03_raw_lyapunov','--out-dir',OUT],ROOT/'06_global_figures')
    timings['figure_7']=run([py,ROOT/'08_basin_omega2/make_figure_7_quick.py','--output',OUT/'Figure_7_quick_replay.png'])
    timings['figure_8']=run([py,ROOT/'09_basin_P4P4/make_figure_8_quick.py','--output',OUT/'Figure_8_quick_replay.png'])
    timings['p4_symmetry']=run([py,'verify_p4_isospectral_symmetry.py'],ROOT/'10_floquet_symmetry')
    expected=[OUT/'Figure_1_quick_replay.png',OUT/'Figure_2_reproduced.png',OUT/'Figure_3_reproduced.png',OUT/'Figure_4_reproduced.png',OUT/'Figure_5_reproduced.png',OUT/'Figure_6_reproduced.png',OUT/'Figure_7_quick_replay.png',OUT/'Figure_8_quick_replay.png']
    report={'quick_replay_PASS':all(x.exists() and x.stat().st_size>0 for x in expected),'outputs':[str(x.relative_to(ROOT)) for x in expected],'timings_seconds':timings,'note':'Figure 7 uses the archived numerical basin array; full basin recomputation is intentionally not run here.'}
    (ROOT/'11_reproducibility/QUICK_REPLAY_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    if not report['quick_replay_PASS']: raise SystemExit(1)
if __name__=='__main__': main()
