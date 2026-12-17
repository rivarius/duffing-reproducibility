import numpy as np, math, time, csv
from pathlib import Path
from scipy.integrate import solve_ivp

RTOL=1e-9; ATOL=1e-12; HMAX=0.05; QR=0.1; TOBS=126.0

def rhs_state(t,z,A,B,w):
    x,y,th=z
    return [y,-A*y-x**3+B*math.cos(th),w]

def rhs_ext(t,u,A,B,w):
    x,y,th=u[:3]
    Y=u[3:].reshape(3,3)
    J=np.array([[0.,1.,0.],[-3*x*x,-A,-B*math.sin(th)],[0.,0.,0.]])
    dz=np.array([y,-A*y-x**3+B*math.cos(th),w])
    dY=J@Y
    return np.concatenate([dz,dY.ravel()])

def post_state(z0,A,B,w,nperiods):
    Tf=2*math.pi/w
    sol=solve_ivp(lambda t,z:rhs_state(t,z,A,B,w),(0,nperiods*Tf),z0,method='DOP853',rtol=RTOL,atol=ATOL,max_step=HMAX)
    if not sol.success: raise RuntimeError(sol.message)
    z=sol.y[:,-1].copy(); z[2]=math.remainder(z[2],2*math.pi)
    return z

def spectrum(z,A,B,w,T=TOBS):
    Q=np.eye(3); logs=np.zeros(3); t=0.0; state=z.copy()
    n=int(round(T/QR))
    for k in range(n):
        u0=np.concatenate([state,Q.ravel()])
        sol=solve_ivp(lambda tt,u:rhs_ext(tt,u,A,B,w),(t,t+QR),u0,method='DOP853',rtol=RTOL,atol=ATOL,max_step=HMAX)
        if not sol.success: raise RuntimeError(sol.message)
        uf=sol.y[:,-1]; state=uf[:3]; Y=uf[3:].reshape(3,3)
        Q,R=np.linalg.qr(Y)
        d=np.diag(R); s=np.where(d<0,-1.,1.)
        Q=Q*s
        R=(s[:,None])*R
        logs += np.log(np.abs(np.diag(R)))
        t += QR
    lam=np.sort(logs/T)[::-1]
    return lam

def poincare_error(z0,A,B,w,nperiods,pmax=8,npts=32):
    Tf=2*math.pi/w
    z=post_state(z0,A,B,w,nperiods)
    # integrate at exact strobes from current phase ~0
    ts=np.arange(npts+1)*Tf
    sol=solve_ivp(lambda t,z:rhs_state(t,z,A,B,w),(0,ts[-1]),z,method='DOP853',t_eval=ts,rtol=RTOL,atol=ATOL,max_step=HMAX)
    pts=sol.y[:2,:].T
    errs={}
    for p in range(1,min(pmax,npts//2)+1):
        errs[p]=float(np.max(np.linalg.norm(pts[-min(16,npts-p):]-pts[-min(16,npts-p)-p:-p],axis=1)))
    return errs

cases=[
(.5,.060606060606,19.30),
(1.,.085858585859,12.40),
(1.,.444444,43.45),
(2.,.29,49.50),
]
ics=[('plus',np.array([2.,2.,0.])),('minus',np.array([-2.,-2.,0.]))]
periods=[10,20,40,80,160]
rows=[]
start=time.time()
for w,A,B in cases:
  for name,z0 in ics:
    for npers in periods:
      t0=time.time(); z=post_state(z0,A,B,w,npers); lam=spectrum(z,A,B,w)
      rows.append(dict(omega=w,A=A,B=B,ic=name,discarded_periods=npers,lambda1=lam[0],lambda2=lam[1],lambda3=lam[2],sum_resid=lam.sum()+A,elapsed=time.time()-t0))
      print(w,A,B,name,npers,lam,'res',lam.sum()+A,'dt',time.time()-t0,flush=True)
with open(Path(__file__).resolve().with_name('representative_transient_audit_recomputed.csv'),'w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0].keys()); wr.writeheader(); wr.writerows(rows)
print('TOTAL',time.time()-start)
