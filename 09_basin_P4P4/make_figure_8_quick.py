#!/usr/bin/env python3
"""Quick, data-driven replay of manuscript Figure 8.

Uses the continued/reclassified 501x501 basin `cuenca_corregida_codigos.npy`
and the audited period-four stroboscopic orbits. Only two representative
trajectories are reintegrated to draw phase/time panels; the expensive basin
calculation is not repeated.
"""
from pathlib import Path
import argparse, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
A=.444444; B=43.45; W=1.; TWO_PI=2*math.pi
CI_I=np.array([-2.,-2.,0.]); CI_II=np.array([2.,2.,0.])
RTOL=1e-10; ATOL=1e-12; MAX_STEP=.05

def rhs(t,z):
 x,y,th=z; return (y,-A*y-x**3+B*math.cos(th),W)

def integrate_cycle(xy,t_end=80.,n=16001):
 # The audited stroboscopic point already lies on the converged P4 cycle.
 # Integrating from theta=0 avoids repeating a long attraction transient.
 ci=np.array([float(xy[0]),float(xy[1]),0.0])
 tt=np.linspace(0,t_end,n)
 s=solve_ivp(rhs,(0,t_end),ci,method='DOP853',t_eval=tt,rtol=RTOL,atol=ATOL,max_step=MAX_STEP)
 if not s.success: raise RuntimeError(s.message)
 return 720.0+s.t,s.y.T

def tag(ax,s,lower=False):
 x,y,ha,va=(.95,.05,'right','bottom') if lower else (.04,.95,'left','top')
 ax.text(x,y,s,transform=ax.transAxes,ha=ha,va=va,color='white',fontsize=16,
         bbox=dict(boxstyle='round,pad=.25',facecolor='black',edgecolor='black'))

def style(ax):
 ax.tick_params(direction='in',top=True,right=True)
 for sp in ax.spines.values(): sp.set_linewidth(.9)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,default=Path('Figure_8_quick_replay.png')); a=ap.parse_args()
 root=Path(__file__).resolve().parents[1]
 basin=np.load(root/'09_basin_P4P4/precomputed/cuenca_corregida_codigos.npy')
 oi=pd.read_csv(root/'10_floquet_symmetry/historical_audit/orbit_P4_I.csv').to_numpy(float)
 oii=pd.read_csv(root/'10_floquet_symmetry/historical_audit/orbit_P4_II.csv').to_numpy(float)
 t,I=integrate_cycle(oi[0]); _,II=integrate_cycle(oii[0])
 mask=(t>=720)&(t<=800)
 fig=plt.figure(figsize=(7.3,9.0),dpi=220)
 gs=fig.add_gridspec(4,2,height_ratios=[1,1,.43,.43],hspace=.43,wspace=.30)
 aa=fig.add_subplot(gs[0,0]); ab=fig.add_subplot(gs[0,1]); ac=fig.add_subplot(gs[1,0]); ad=fig.add_subplot(gs[1,1]); ae=fig.add_subplot(gs[2,:]); af=fig.add_subplot(gs[3,:],sharex=ae)
 aa.plot(I[mask,0],I[mask,1],color='black',lw=.9); aa.set(xlabel='$x$',ylabel='$y$'); tag(aa,'a)'); style(aa)
 ab.plot(II[mask,0],II[mask,1],color='red',lw=.9); ab.set(xlabel='$x$',ylabel='$y$'); tag(ab,'b)'); style(ab)
 ac.scatter(oi[:,0],oi[:,1],s=22,color='black'); ac.scatter(oii[:,0],oii[:,1],s=22,color='red'); ac.set(xlabel='$x$',ylabel='$y$'); tag(ac,'c)'); style(ac)
 ac.legend(handles=[Line2D([0],[0],marker='o',ls='',color='black',label=r'$u_0=(-2,-2,0)$'),Line2D([0],[0],marker='o',ls='',color='red',label=r'$u_0=(2,2,0)$')],loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False,fontsize=9)
 cmap=ListedColormap(['black','red']); norm=BoundaryNorm([.5,1.5,2.5],2)
 ad.imshow(basin,origin='lower',extent=(-4,4,-4,4),cmap=cmap,norm=norm,interpolation='nearest',aspect='equal',rasterized=True); ad.set(xlabel='$x_0$',ylabel='$y_0$'); tag(ad,'d)',lower=True); style(ad)
 # compact two-color key above basin
 cax=ad.inset_axes([0,1.035,1,.09]); cax.imshow(np.array([[1,2]]),cmap=cmap,norm=norm,aspect='auto'); cax.set_xticks([0,1],[r'$\mathcal{A}_{I}$',r'$\mathcal{A}_{II}$']); cax.xaxis.tick_top(); cax.set_yticks([])
 for ax,idx,lab in [(ae,0,'$x(t)$'),(af,1,'$y(t)$')]:
  for k,l in enumerate(np.arange(720,800,2*math.pi)):
   if k%2==0: ax.axvspan(l,min(l+2*math.pi,800),color='0.94',zorder=-5)
  ax.plot(t[mask],I[mask,idx],color='black',lw=.75,label=r'$\mathcal{A}_I$'); ax.plot(t[mask],II[mask,idx],color='red',lw=.75,label=r'$\mathcal{A}_{II}$'); ax.set_xlim(720,800); ax.set_ylabel(lab); style(ax)
 ae.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,fontsize=9); tag(ae,'e)'); tag(af,'f)'); af.set_xlabel('$t$')
 a.output.parent.mkdir(parents=True,exist_ok=True); fig.savefig(a.output,dpi=300,bbox_inches='tight'); plt.close(fig); print(a.output)
if __name__=='__main__': main()
