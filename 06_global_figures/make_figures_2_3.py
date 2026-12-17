#!/usr/bin/env python3
"""Reproduce the 3x3 enlargement panels (manuscript Figures 2 and 3)."""
from pathlib import Path
import argparse, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import Normalize

FILES_PLUS={.5:'MatrizMaxLyapunov_omega0p5_CI_2_2_0_AxB.csv',1.:'MatrizMaxLyapunov_omega1_CI_2_2_0_AxB.csv',2.:'MatrizMaxLyapunov_omega2_CI_2_2_0_AxB.csv'}
FILES_MINUS={.5:'MatrizMaxLyapunov_omega0p5_CI_m2_m2_0_AxB.csv',1.:'MatrizMaxLyapunov_omega1_CI_m2_m2_0_AxB.csv',2.:'MatrizMaxLyapunov_omega2_CI_m2_m2_0_AxB.csv'}
# Windows used in the historical 3x3 panels. The first row has omega-specific low-B/far-B structure;
# rows omega=1,2 use the common high-B enlargements visible in the manuscript panels.
WINDOWS={
 .5:[((.09,.25),(6.,7.)),((0.,.27),(25.,40.)),((.13,.25),(30.,34.))],
 1.:[((.04,.12),(18.,20.)),((.28,.34),(48.,50.)),((.310,.330),(49.4,49.8))],
 2.:[((.04,.12),(18.,20.)),((.28,.34),(48.,50.)),((.310,.330),(49.4,49.8))]}

def load(p):
 d=pd.read_csv(p,index_col=0);return d.index.to_numpy(float),np.array([float(c) for c in d.columns]),d.to_numpy(float)

def make(matrix_dir,files,ci_label,out):
 loaded={w:load(matrix_dir/n) for w,n in files.items()}; vis=[]
 for w in [.5,1.,2.]:
  A,B,M=loaded[w]
  for ar,br in WINDOWS[w]:vis.append(M[np.ix_((A>=ar[0])&(A<=ar[1]),(B>=br[0])&(B<=br[1]))])
 vmax=max(float(np.nanmax(z)) for z in vis);norm=Normalize(0,vmax)
 fig,axs=plt.subplots(3,3,figsize=(12,13));labels=list('abcdefghi');q=0
 for i,w in enumerate([.5,1.,2.]):
  A,B,M=loaded[w]
  for j,(ar,br) in enumerate(WINDOWS[w]):
   ax=axs[i,j];maskA=(A>=ar[0])&(A<=ar[1]);maskB=(B>=br[0])&(B<=br[1]);Z=M[np.ix_(maskA,maskB)]
   im=ax.imshow(Z,origin='lower',extent=[B[maskB][0],B[maskB][-1],A[maskA][0],A[maskA][-1]],aspect='auto',cmap='Paired',norm=norm,interpolation='bilinear')
   ax.set(xlabel='$B$',ylabel='$A$');ax.text(.03,.95,f'{labels[q]})',transform=ax.transAxes,ha='left',va='top',color='white',bbox=dict(facecolor='black',edgecolor='black',pad=3));q+=1
   if j==0:ax.text(-.25,.5,rf'$\omega={w:g}$',transform=ax.transAxes,rotation=90,ha='center',va='center')
 fig.suptitle(ci_label);fig.colorbar(im,ax=axs.ravel().tolist(),orientation='horizontal',location='top',fraction=.025,pad=.04,label=r'$\lambda_{\max}$');fig.savefig(out,dpi=300,bbox_inches='tight');plt.close(fig)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--matrix-dir',type=Path,default=Path('../05_matrices'));ap.add_argument('--out-dir',type=Path,default=Path('.'));a=ap.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
 make(a.matrix_dir,FILES_PLUS,r'$z_0^{(+)}=(2,2,0)^T$',a.out_dir/'Figure_2_reproduced.png');make(a.matrix_dir,FILES_MINUS,r'$z_0^{(-)}=(-2,-2,0)^T$',a.out_dir/'Figure_3_reproduced.png')
 print(a.out_dir/'Figure_2_reproduced.png');print(a.out_dir/'Figure_3_reproduced.png')
if __name__=='__main__':main()
