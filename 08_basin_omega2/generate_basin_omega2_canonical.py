#!/usr/bin/env python3
"""Canonical full recomputation path for the two-class omega=2 basin.

This is intentionally separate from quick replay because a 501x501 run is
computationally expensive. Classification is based on stroboscopic period-3
recurrence after a discarded transient; trajectories that do not satisfy the
period-3 test are assigned to the chaotic class at the published coordinate.
Use longer transients for validation if desired.
"""
from pathlib import Path
import argparse, math, os
import numpy as np
from scipy.integrate import solve_ivp
from concurrent.futures import ProcessPoolExecutor
A=.29; B=49.5; W=2.; TF=2*math.pi/W

def rhs(t,z):
 x,y,th=z; return (y,-A*y-x**3+B*math.cos(th),W)

def classify(args):
 x0,y0,discard,npts,tol=args
 ts=np.arange(discard+1,discard+npts+1,dtype=float)*TF
 sol=solve_ivp(rhs,(0,float(ts[-1])),(x0,y0,0.),method='DOP853',t_eval=ts,rtol=1e-9,atol=1e-12,max_step=.08)
 if not sol.success or not np.all(np.isfinite(sol.y)): return 0
 xy=sol.y[:2].T
 if len(xy)>12:
  e=np.max(np.linalg.norm(xy[3:]-xy[:-3],axis=1))
  if e<tol: return 1
 return 3

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=501); ap.add_argument('--discard-periods',type=int,default=160); ap.add_argument('--poincare-points',type=int,default=48); ap.add_argument('--tol',type=float,default=1e-5); ap.add_argument('--workers',type=int,default=max(1,(os.cpu_count() or 2)-1)); ap.add_argument('--out-dir',type=Path,default=Path('full_basin_output')); a=ap.parse_args()
 xs=np.linspace(-4,4,a.n); ys=np.linspace(-4,4,a.n); jobs=[(x,y,a.discard_periods,a.poincare_points,a.tol) for y in ys for x in xs]
 with ProcessPoolExecutor(max_workers=a.workers) as ex: vals=list(ex.map(classify,jobs,chunksize=max(1,a.n//4)))
 Z=np.asarray(vals,dtype=np.int8).reshape(a.n,a.n); a.out_dir.mkdir(parents=True,exist_ok=True); np.save(a.out_dir/'malla_x0.npy',xs); np.save(a.out_dir/'malla_y0.npy',ys); np.save(a.out_dir/'cuenca_tipos.npy',Z)
 unique,counts=np.unique(Z,return_counts=True); print(dict(zip(unique.tolist(),counts.tolist())))
if __name__=='__main__': main()
