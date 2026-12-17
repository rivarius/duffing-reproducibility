#!/usr/bin/env python3
"""Reproduce the isospectral period-four Duffing calculation used in the manuscript.

Case: A=0.444444, B=43.45, omega=1.
The script finds the two P4 cycles selected by (2,2,0) and (-2,-2,0), computes
2D transverse monodromy matrices over 4 forcing periods, their Floquet
multipliers/rates, the stroboscopic Hausdorff separation, and the error after the
spatiotemporal symmetry H = phi^(Tf/2) o S.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

A=0.444444
B=43.45
OMEGA=1.0
TF=2*math.pi/OMEGA
Q=4
RTOL=1e-11
ATOL=1e-13
MAX_STEP=0.02
OUT=Path(__file__).with_name("p4_isospectral_verification.json")


def rhs2(t,z,phase0=0.0):
    x,y=z
    return [y,-A*y-x**3+B*math.cos(phase0+OMEGA*t)]


def flow2(z,t,phase0=0.0):
    s=solve_ivp(lambda tt,u: rhs2(tt,u,phase0), (0.0,t), np.asarray(z,float),
                method="DOP853",rtol=RTOL,atol=ATOL,max_step=MAX_STEP)
    if not s.success: raise RuntimeError(s.message)
    return s.y[:,-1]


def strobe(z,n=1):
    return flow2(z,n*TF,0.0)


def settle(z0,nperiods=300):
    z=np.asarray(z0[:2],float)
    for _ in range(nperiods): z=strobe(z)
    return z


def p4_residual(z):
    return strobe(z,Q)-z


def refine_cycle(zguess):
    sol=root(p4_residual,zguess,method="hybr",tol=1e-11)
    if not sol.success and np.linalg.norm(p4_residual(sol.x))>1e-9:
        raise RuntimeError(f"P4 root refinement failed: {sol.message}; residual={np.linalg.norm(p4_residual(sol.x))}")
    return sol.x


def cycle_points(z):
    pts=[]; u=np.asarray(z,float)
    for _ in range(Q):
        pts.append(u.copy()); u=strobe(u)
    return np.asarray(pts)


def hausdorff(a,b):
    d=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
    return float(max(np.max(np.min(d,axis=1)),np.max(np.min(d,axis=0))))


def monodromy(z):
    # state (x,y) + flattened 2x2 tangent matrix
    u0=np.concatenate([np.asarray(z,float),np.eye(2).ravel()])
    def ext(t,u):
        x,y=u[:2]; Phi=u[2:].reshape(2,2)
        J=np.array([[0.0,1.0],[-3*x*x,-A]],float)
        du=np.array([y,-A*y-x**3+B*math.cos(OMEGA*t)],float)
        return np.concatenate([du,(J@Phi).ravel()])
    s=solve_ivp(ext,(0.0,Q*TF),u0,method="DOP853",rtol=RTOL,atol=ATOL,max_step=MAX_STEP)
    if not s.success: raise RuntimeError(s.message)
    return s.y[2:,-1].reshape(2,2)


def H_point(z):
    # S sends (x,y,theta=0) -> (-x,-y,pi); evolve Tf/2 back to theta=0 mod 2pi.
    return flow2(-np.asarray(z,float), TF/2, math.pi)


def cyclic_hausdorff_symmetry(C1,C2):
    HC=np.array([H_point(z) for z in C1])
    return hausdorff(HC,C2), HC


def one_cycle_report(z):
    M=monodromy(z)
    mu=np.linalg.eigvals(M)
    order=np.argsort(-np.abs(mu))
    mu=mu[order]
    rates=np.log(np.abs(mu))/(Q*TF)
    return M,mu,rates


def main():
    g1=settle((2,2,0)); g2=settle((-2,-2,0))
    z1=refine_cycle(g1); z2=refine_cycle(g2)
    C1=cycle_points(z1); C2=cycle_points(z2)
    dH=hausdorff(C1,C2)
    symerr,HC1=cyclic_hausdorff_symmetry(C1,C2)
    M1,mu1,r1=one_cycle_report(z1); M2,mu2,r2=one_cycle_report(z2)
    exact_det=math.exp(-A*Q*TF)
    report={
      "parameters":{"A":A,"B":B,"omega":OMEGA,"Tf":TF,"period":Q},
      "cycle_I_points":C1.tolist(),"cycle_II_points":C2.tolist(),
      "hausdorff_cycle_separation":dH,"hausdorff_symmetry_map_error":symerr,
      "monodromy_I":M1.tolist(),"monodromy_II":M2.tolist(),
      "floquet_multipliers_I":[[float(v.real),float(v.imag)] for v in mu1],
      "floquet_multipliers_II":[[float(v.real),float(v.imag)] for v in mu2],
      "floquet_moduli_I":np.abs(mu1).tolist(),"floquet_moduli_II":np.abs(mu2).tolist(),
      "transverse_rates_I":r1.tolist(),"transverse_rates_II":r2.tolist(),
      "multiplier_product_I":float(np.prod(mu1).real),
      "multiplier_product_II":float(np.prod(mu2).real),
      "exact_exp_minus_A_4Tf":exact_det,
      "max_modulus_spectrum_difference":float(np.max(np.abs(np.sort(np.abs(mu1))-np.sort(np.abs(mu2))))),
    }
    OUT.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
