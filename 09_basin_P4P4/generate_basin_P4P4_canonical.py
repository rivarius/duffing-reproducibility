#!/usr/bin/env python3
"""Canonical full recomputation of the P4/P4 basin.

The quick replay uses the archived, continued 501x501 classification. This
script provides a transparent full recomputation route: after a discarded
transient, the last four stroboscopic points are compared with the two audited
period-four reference sets using discrete Hausdorff distance. Unresolved cells
can be continued by increasing --discard-periods.
"""
from pathlib import Path
import argparse, math, os
import numpy as np, pandas as pd
from scipy.integrate import solve_ivp
from concurrent.futures import ProcessPoolExecutor
A=.444444; B=43.45; W=1.; TF=2*math.pi
REF_I=REF_II=None

def rhs(t,z):
 x,y,th=z; return (y,-A*y-x**3+B*math.cos(th),W)

def hd(a,b):
 d=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2); return max(np.min(d,axis=1).max(),np.min(d,axis=0).max())

def init_worker(refi,refii):
 global REF_I,REF_II; REF_I=refi; REF_II=refii

def classify(args):
 x0,y0,discard,npts=args; ts=np.arange(discard+1,discard+npts+1,dtype=float)*TF
 sol=solve_ivp(rhs,(0,float(ts[-1])),(x0,y0,0.),method='DOP853',t_eval=ts,rtol=1e-9,atol=1e-12,max_step=.08)
 if not sol.success or not np.all(np.isfinite(sol.y)): return 0
 q=sol.y[:2,-4:].T
 d1,d2=hd(q,REF_I),hd(q,REF_II)
 return 1 if d1<=d2 else 2

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=501); ap.add_argument('--discard-periods',type=int,default=160); ap.add_argument('--poincare-points',type=int,default=16); ap.add_argument('--workers',type=int,default=max(1,(os.cpu_count() or 2)-1)); ap.add_argument('--out-dir',type=Path,default=Path('full_basin_output')); a=ap.parse_args()
 root=Path(__file__).resolve().parents[1]; ri=pd.read_csv(root/'10_floquet_symmetry/historical_audit/orbit_P4_I.csv').to_numpy(float); rii=pd.read_csv(root/'10_floquet_symmetry/historical_audit/orbit_P4_II.csv').to_numpy(float)
 xs=np.linspace(-4,4,a.n); ys=np.linspace(-4,4,a.n); jobs=[(x,y,a.discard_periods,a.poincare_points) for y in ys for x in xs]
 with ProcessPoolExecutor(max_workers=a.workers,initializer=init_worker,initargs=(ri,rii)) as ex: vals=list(ex.map(classify,jobs,chunksize=max(1,a.n//4)))
 Z=np.asarray(vals,dtype=np.int8).reshape(a.n,a.n); a.out_dir.mkdir(parents=True,exist_ok=True); np.save(a.out_dir/'malla_x0.npy',xs); np.save(a.out_dir/'malla_y0.npy',ys); np.save(a.out_dir/'cuenca_corregida_codigos.npy',Z); u,c=np.unique(Z,return_counts=True); print(dict(zip(u.tolist(),c.tolist())))
if __name__=='__main__': main()
