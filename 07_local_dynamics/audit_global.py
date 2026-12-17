from pathlib import Path
import re, json
import numpy as np
import pandas as pd

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'04_matrix_builder'))
from reconstruct_base_window import build, RUNS
CASES={(str(w).removesuffix('.0'),sign):filename for filename,w,sign,_ in RUNS}
EPS=1e-4

def read_case(filename):
    A,B,L,*_=build(filename)
    return A,B,L,float(np.max(np.abs(L.sum(axis=2)+A[:,None])))
def sign_codes(L):
    # -1,0,+1
    C=np.zeros_like(L,dtype=np.int8)
    C[L>EPS]=1; C[L<-EPS]=-1
    return C

all_data={}
for k,folder in CASES.items():
    all_data[k]=read_case(folder)

records=[]
raw={}
for w in ['0.5','1','2']:
    A1,B1,Lp,rp=all_data[(w,'+')]
    A2,B2,Lm,rm=all_data[(w,'-')]
    # A arrays should be close but older datasets have rounded text; use data separately.
    Cp=sign_codes(Lp); Cm=sign_codes(Lm)
    sp=[tuple(x) for x in Cp.reshape(-1,3)]
    sm=[tuple(x) for x in Cm.reshape(-1,3)]
    from collections import Counter
    countp=Counter(sp); countm=Counter(sm)
    discrep=np.any(Cp!=Cm,axis=2)
    posp=Lp[:,:,0]>EPS; posm=Lm[:,:,0]>EPS
    union=posp|posm; inter=posp&posm; xor=posp^posm
    corr=np.corrcoef(Lp[:,:,0].ravel(), Lm[:,:,0].ravel())[0,1]
    n=Lp.shape[0]*Lp.shape[1]
    rec={
        'omega':float(w),'N':n,
        'positive_CI_plus':int(posp.sum()),'positive_pct_CI_plus':100*posp.mean(),
        'positive_CI_minus':int(posm.sum()),'positive_pct_CI_minus':100*posm.mean(),
        'positive_union':int(union.sum()),'positive_union_pct':100*union.mean(),
        'positive_xor':int(xor.sum()),'positive_xor_pct':100*xor.mean(),
        'positive_jaccard':float(inter.sum()/union.sum()),
        'map_pearson':float(corr),
        'signature_discrepancy':int(discrep.sum()),'signature_discrepancy_pct':100*discrep.mean(),
        'max_liouville_residual_plus':rp,'max_liouville_residual_minus':rm,
    }
    records.append(rec)
    raw[w]={'signatures_plus':{str(k):v for k,v in countp.items()},'signatures_minus':{str(k):v for k,v in countm.items()}}

out=Path(__file__).resolve().parent
pd.DataFrame(records).to_csv(out/'global_map_audit.csv',index=False)
with open(out/'global_map_signature_counts.json','w') as f: json.dump(raw,f,indent=2)
print(pd.DataFrame(records).to_string(index=False))
print(json.dumps(raw,indent=2))
