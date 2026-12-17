#!/usr/bin/env python3
"""Replay Figure 7 from representative integrations and the archived numerical basin."""
from pathlib import Path
import argparse, math, io, zipfile
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap

A=0.29; B=49.5; OMEGA=2.0
CI_P3=np.array([-4.0,-4.0,0.0]); CI_C=np.array([-2.848,-4.0,0.0])
RTOL=1e-9; ATOL=1e-12; MAX_STEP=0.05
T_TRANS=63.0; T_OBS=126.0; TWO_PI=2*math.pi; TF=TWO_PI/OMEGA

def rhs(t,z):
    x,y,th=z
    return (y,-A*y-x**3+B*math.cos(th),OMEGA)

def trajectory(ci,n=30000):
    s=solve_ivp(rhs,(0,T_TRANS),ci,method='DOP853',rtol=RTOL,atol=ATOL,max_step=MAX_STEP)
    if not s.success: raise RuntimeError(s.message)
    z=s.y[:,-1]; z[2]=np.remainder(z[2],TWO_PI)
    tt=np.linspace(0,T_OBS,n)
    q=solve_ivp(rhs,(0,T_OBS),z,method='DOP853',t_eval=tt,rtol=RTOL,atol=ATOL,max_step=MAX_STEP)
    if not q.success: raise RuntimeError(q.message)
    return q.t,q.y.T

def poincare(ci,discard_periods=180,npts=1800):
    times=np.arange(discard_periods+1,discard_periods+npts+1,dtype=float)*TF
    q=solve_ivp(rhs,(0,float(times[-1])),ci,method='DOP853',t_eval=times,rtol=RTOL,atol=ATOL,max_step=MAX_STEP)
    if not q.success: raise RuntimeError(q.message)
    return np.column_stack((q.y[0],q.y[1]))

def style(ax):
    ax.tick_params(direction='in',top=True,right=True)
    for sp in ax.spines.values(): sp.set_linewidth(.9)

def tag(ax,s,lower_right=False):
    x,y,ha,va=(.95,.05,'right','bottom') if lower_right else (.04,.95,'left','top')
    ax.text(x,y,s,transform=ax.transAxes,ha=ha,va=va,color='white',fontsize=16,
            bbox=dict(boxstyle='round,pad=.25',facecolor='black',edgecolor='black'))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,default=Path('Figure_7_quick_replay.png')); a=ap.parse_args()
    base=Path(__file__).resolve().parent
    archived=base/'precomputed/salidas_cuencaOmega2_un_dia.zip'
    t,p3=trajectory(CI_P3); _,cha=trajectory(CI_C)
    pp3=poincare(CI_P3,npts=360); pc=poincare(CI_C,npts=1800)
    fig=plt.figure(figsize=(7.3,9.0),dpi=220)
    gs=fig.add_gridspec(4,2,height_ratios=[1,1,.43,.43],hspace=.43,wspace=.30)
    aa=fig.add_subplot(gs[0,0]); ab=fig.add_subplot(gs[0,1]); ac=fig.add_subplot(gs[1,0]); ad=fig.add_subplot(gs[1,1]); ae=fig.add_subplot(gs[2,:]); af=fig.add_subplot(gs[3,:],sharex=ae)
    aa.plot(p3[:,0],p3[:,1],lw=.9,color='black'); aa.set(xlabel='$x$',ylabel='$y$'); tag(aa,'a)'); style(aa)
    ab.plot(cha[:,0],cha[:,1],lw=.7,color='red'); ab.set(xlabel='$x$',ylabel='$y$'); tag(ab,'b)'); style(ab)
    ac.scatter(pc[:,0],pc[:,1],s=1.1,color='red',alpha=.5,rasterized=True); ac.scatter(pp3[:,0],pp3[:,1],s=18,color='black'); ac.set(xlabel='$x$',ylabel='$y$'); tag(ac,'c)'); style(ac)
    handles=[Line2D([0],[0],marker='o',ls='',color='red',label='Chaotic'),Line2D([0],[0],marker='o',ls='',color='black',label='Period-3')]
    ac.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,fontsize=9)
    with zipfile.ZipFile(archived) as z:
        def array(name): return np.load(io.BytesIO(z.read('salidas_cuencaOmega2_un_dia/'+name)),allow_pickle=False)
        x0=array('malla_x0.npy'); y0=array('malla_y0.npy'); types=array('cuenca_tipos.npy')
    if types.shape!=(501,501) or set(np.unique(types))!={1,3}: raise ValueError('Unexpected historical basin types')
    ad.imshow(types==3,origin='lower',extent=(x0[0],x0[-1],y0[0],y0[-1]),cmap=ListedColormap(['black','red']),interpolation='nearest',aspect='equal')
    ad.set(xlabel='$x_0$',ylabel='$y_0$'); tag(ad,'d)'); style(ad)
    mask=(t>=80)&(t<=100)
    for ax,idx,lab in [(ae,0,'$x(t)$'),(af,1,'$y(t)$')]:
        for k in range(7):
            l=80+k*TF; r=l+TF
            if k%2==0: ax.axvspan(l,r,color='0.94',zorder=-5)
        ax.plot(t[mask],p3[mask,idx],color='black',lw=.8,label='Period-3')
        ax.plot(t[mask],cha[mask,idx],color='red',lw=.8,alpha=.85,label='Chaotic')
        ax.set_ylabel(lab); ax.set_xlim(80,100); style(ax)
    ae.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,fontsize=9); tag(ae,'e)'); tag(af,'f)'); af.set_xlabel('$t$')
    a.output.parent.mkdir(parents=True,exist_ok=True); fig.savefig(a.output,dpi=300,bbox_inches='tight'); plt.close(fig); print(a.output)
if __name__=='__main__': main()
