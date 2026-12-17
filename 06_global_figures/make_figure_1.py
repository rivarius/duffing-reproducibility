#!/usr/bin/env python3
"""Reproduce manuscript Figure 1 from the six lambda_max matrices."""
from pathlib import Path
import math, argparse
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm

FILES={
 ((2,2,0),0.5):'MatrizMaxLyapunov_omega0p5_CI_2_2_0_AxB.csv',
 ((2,2,0),1.0):'MatrizMaxLyapunov_omega1_CI_2_2_0_AxB.csv',
 ((2,2,0),2.0):'MatrizMaxLyapunov_omega2_CI_2_2_0_AxB.csv',
 ((-2,-2,0),0.5):'MatrizMaxLyapunov_omega0p5_CI_m2_m2_0_AxB.csv',
 ((-2,-2,0),1.0):'MatrizMaxLyapunov_omega1_CI_m2_m2_0_AxB.csv',
 ((-2,-2,0),2.0):'MatrizMaxLyapunov_omega2_CI_m2_m2_0_AxB.csv'}
REGIONS={0.5:(0.25,22.0),1.0:(0.444,33.0),2.0:(0.36,35.0)}

def edges(v):
 d=np.diff(v); e=np.empty(len(v)+1); e[1:-1]=(v[:-1]+v[1:])/2;e[0]=v[0]-d[0]/2;e[-1]=v[-1]+d[-1]/2;return e

def load(p):
 d=pd.read_csv(p,index_col=0);return d.index.to_numpy(float),np.array([float(c) for c in d.columns]),d.to_numpy(float)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--matrix-dir',type=Path,default=Path('../05_matrices'));ap.add_argument('--output',type=Path,default=Path('Figure_1_reproduced.png'));a=ap.parse_args()
 data={}; vmax0=0
 for k,n in FILES.items():
  A,B,M=load(a.matrix_dir/n);data[k]=(A,B,M);vmax0=max(vmax0,float(np.nanmax(M)))
 vmax=max(.30,.05*math.ceil(vmax0/.05));bounds=np.linspace(0,vmax,13);cmap=plt.get_cmap('Paired',12);norm=BoundaryNorm(bounds,cmap.N,clip=True)
 fig,axs=plt.subplots(3,2,figsize=(10,12.8));labels=list('abcdef');q=0
 for i,w in enumerate([.5,1,2]):
  for j,ci in enumerate([(2,2,0),(-2,-2,0)]):
   A,B,M=data[(ci,w)];ax=axs[i,j];ax.pcolormesh(edges(B),edges(A),M,cmap=cmap,norm=norm,shading='auto');ax.set(xlim=(0,50),ylim=(0,.5),xlabel='$B$',ylabel='$A$');
   ac,bc=REGIONS[w];ax.hlines(ac,0,50,color='white',lw=1.6);ax.vlines(bc,0,ac,color='white',lw=1.6);ax.text(.03,.97,f'{labels[q]})',transform=ax.transAxes,ha='left',va='top',color='white',bbox=dict(facecolor='black',edgecolor='black',pad=3));q+=1
   if i==0: ax.set_title(f'CI={ci}')
   ax.text(-.20,.5,rf'$\omega={w:g}$',transform=ax.transAxes,rotation=90,ha='center',va='center')
 sm=plt.cm.ScalarMappable(norm=norm,cmap=cmap);sm.set_array([]);fig.colorbar(sm,ax=axs.ravel().tolist(),orientation='horizontal',location='top',fraction=.04,pad=.05,label=r'$\lambda_{\max}$')
 fig.savefig(a.output,dpi=300,bbox_inches='tight');print(a.output)
if __name__=='__main__':main()
