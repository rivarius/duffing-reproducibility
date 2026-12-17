#!/usr/bin/env python3
"""Reconstruct T=126 spectra from immutable production archives and TRACE rows.

Only nodes whose historical principal row records T=504 are replaced.
TRACE diagnostics at T=252 and 504 remain in the historical ZIPs.
No differential equations are reintegrated here.
"""
from pathlib import Path
import argparse, io, json, re, zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    ("omega0cinco.zip", .5, "+", "omega0p5_CI_2_2_0"),
    ("omega1.zip", 1., "+", "omega1_CI_2_2_0"),
    ("omega2.zip", 2., "+", "omega2_CI_2_2_0"),
    ("omega0cincocuenca3.zip", .5, "-", "omega0p5_CI_m2_m2_0"),
    ("omega1cuenca2.zip", 1., "-", "omega1_CI_m2_m2_0"),
    ("omega2cuenca2.zip", 2., "-", "omega2_CI_m2_m2_0"),
]
EPS=1e-4

def token(s):
    return float(s.replace("menos","-").replace("punto","."))

def header(text, key):
    return re.search(r"^#\s*"+key+r"\s*=\s*(.+)$",text,re.M).group(1).strip()

def build(filename):
    records=[]; corrected=0; changed=0; rows180=[]
    with zipfile.ZipFile(ROOT/"03_raw_lyapunov"/filename) as z:
        traces={}
        for n in z.namelist():
            if "TRACE" not in Path(n).name or not n.endswith(".dat"): continue
            m=re.search(r"_A_(.+?)_B_(.+?)_omega_",n)
            a,b=map(token,m.groups())
            traces[a,b]=n
        for n in z.namelist():
            if not n.endswith(".dat") or "TRACE" in Path(n).name: continue
            txt=z.read(n).decode("utf-8")
            a=float(header(txt,"A"))
            v=np.loadtxt(io.StringIO(txt))
            assert v.shape[0]==1001 and np.isfinite(v[:,:4]).all()
            b=v[:,0]; spec=v[:,1:4].copy()
            old_max=spec.max(axis=1).copy()
            if v.shape[1]==13:
                assert np.isin(v[:,11],[126,504]).all()
                for j in np.flatnonzero(v[:,11]!=126):
                    key=(round(a,6),round(float(b[j]),6))
                    trace=np.loadtxt(io.BytesIO(z.read(traces[key])))
                    row=trace[np.isclose(trace[:,1],126,atol=1e-9,rtol=0)]
                    assert row.shape==(1,5), (filename,key,row.shape)
                    spec[j]=row[0,2:5]
                    rows180.append([filename,a,float(b[j]),*spec[j],*v[j,1:4]])
                    corrected+=1
            else:
                assert v.shape[1]==6 and float(header(txt,"t_obs"))==126
            changed+=int(np.count_nonzero(old_max!=spec.max(axis=1)))
            records.append((a,b,np.sort(spec,axis=1)[:,::-1]))
    records.sort(key=lambda x:x[0])
    A=np.array([r[0] for r in records]); B=records[0][1]
    assert len(A)==100 and np.all(np.diff(A)>0)
    assert all(np.array_equal(B,r[1]) for r in records)
    L=np.stack([r[2] for r in records]); assert L.shape==(100,1001,3)
    return A,B,L,corrected,changed,rows180

def main():
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true",help="regenerate matrices and reports");a=p.parse_args()
    data={}; audits=[]; corrected_rows=[]
    for filename,w,sign,stem in RUNS:
        A,B,L,count,changed,rows=build(filename); corrected_rows.extend(rows)
        assert count==(0 if filename=="omega1.zip" else 36)
        M=L[:,:,0]
        f=ROOT/"05_matrices"/f"MatrizMaxLyapunov_{stem}_AxB.csv"
        if a.write:
            pd.DataFrame(M,index=A,columns=B).rename_axis("A\\B").to_csv(f,float_format="%.17g")
        df=pd.read_csv(f,index_col=0,float_precision="round_trip")
        assert np.array_equal(M,df.to_numpy(float)), f
        assert np.allclose(A,df.index.to_numpy(float),rtol=0,atol=1e-12)
        assert np.allclose(B,np.array(df.columns,dtype=float),rtol=0,atol=1e-12)
        resid=float(np.max(np.abs(L.sum(axis=2)+A[:,None])))
        assert resid<1e-6
        audits.append(dict(archive=filename,omega=w,initial_condition=sign,grid=list(M.shape),restored_T126_rows=count,changed_maxima=changed,max_liouville_residual=resid,exact_matrix_match=True))
        data[w,sign]=L
    stats=[]
    for w in [.5,1.,2.]:
        Lp,Lm=data[w,"+"],data[w,"-"]
        pp=Lp[:,:,0]>EPS; pm=Lm[:,:,0]>EPS
        U=pp|pm; I=pp&pm; X=pp^pm
        stats.append(dict(omega=w,N=pp.size,positive_plus=int(pp.sum()),positive_minus=int(pm.sum()),positive_union=int(U.sum()),positive_xor=int(X.sum()),pct_plus=100*float(pp.mean()),pct_minus=100*float(pm.mean()),pct_union=100*float(U.mean()),pct_xor=100*float(X.mean()),jaccard=float(I.sum()/U.sum())))
    assert [s["positive_xor"] for s in stats]==[7980,9102,6999],stats
    report=dict(total_nodes=600600,restored_rows=sum(x["restored_T126_rows"] for x in audits),runs=audits,global_statistics=stats)
    if a.write:
        out=ROOT/"11_reproducibility"
        (out/"base_window_verification.json").write_text(json.dumps(report,indent=2)+"\n")
        pd.DataFrame(stats).to_csv(out/"base_window_statistics.csv",index=False)
        pd.DataFrame(corrected_rows,columns=["source_archive","A","B","lambda1_T126","lambda2_T126","lambda3_T126","historical_lambda1_T504","historical_lambda2_T504","historical_lambda3_T504"]).to_csv(out/"restored_trace_nodes.csv",index=False)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
