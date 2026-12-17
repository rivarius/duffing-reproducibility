#!/usr/bin/env python3
"""Reproduce manuscript Figures 4-6 directly from the six spectrum ZIP archives."""
from pathlib import Path
import argparse,io,re,zipfile,numpy as np,matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CONFIG={
 .5:dict(plus='omega0cinco.zip',minus='omega0cincocuenca3.zip',As=[.060606,.116162,.287879],ylim=(-.3,.2)),
 1.:dict(plus='omega1.zip',minus='omega1cuenca2.zip',As=[.010101,.085859,.444444],ylim=(-.5,.25)),
 2.:dict(plus='omega2.zip',minus='omega2cuenca2.zip',As=[.005051,.080808,.409091],ylim=(-.45,.25))}
ARE=re.compile(r'_A_([A-Za-z0-9]+)_omega_([A-Za-z0-9]+)\.dat$',re.I)
def tf(s):return float(s.replace('menos','-').replace('punto','.'))
def read_zip(path):
 import sys
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'04_matrix_builder'))
 from reconstruct_base_window import build
 A,B,L,*_=build(path.name)
 return [(a,B,L[i]) for i,a in enumerate(A)]
def nearest(rec,a):return min(rec,key=lambda r:abs(r[0]-a))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--raw-dir',type=Path,default=Path('../03_raw_lyapunov'));ap.add_argument('--out-dir',type=Path,default=Path('.'));a=ap.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
 for w,c in CONFIG.items():
  rp=read_zip(a.raw_dir/c['plus']);rm=read_zip(a.raw_dir/c['minus']);fig,axs=plt.subplots(3,1,figsize=(6.8,8.8));
  for ax,A0 in zip(axs,c['As']):
   ap1=nearest(rp,A0);am1=nearest(rm,A0)
   for k,col in enumerate(['red','green','blue']):ax.plot(ap1[1],ap1[2][:,k],color=col,lw=1)
   for k,col in enumerate(['darkorange','olivedrab','c']):ax.plot(am1[1],am1[2][:,k],color=col,lw=1)
   ax.set_xlim(0,50);ax.set_ylim(*c['ylim']);ax.set_ylabel(r'$\lambda$');ax.set_title(rf'$A\simeq {ap1[0]:.6f}$')
  axs[-1].set_xlabel('$B$');handles=[Line2D([0],[0],color=x,lw=1.5,label=l) for x,l in zip(['red','green','blue','darkorange','olivedrab','c'],[r'$\lambda_1^{(+)}$',r'$\lambda_2^{(+)}$',r'$\lambda_3^{(+)}$',r'$\lambda_1^{(-)}$',r'$\lambda_2^{(-)}$',r'$\lambda_3^{(-)}$'])];axs[0].legend(handles=handles,ncol=2,frameon=False,fontsize=8)
  num={.5:4,1.:5,2.:6}[w];out=a.out_dir/f'Figure_{num}_reproduced.png';fig.savefig(out,dpi=300,bbox_inches='tight');plt.close(fig);print(out)
if __name__=='__main__':main()
