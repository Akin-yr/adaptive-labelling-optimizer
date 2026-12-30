import sys,json,numpy as np; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.common import *
from sklearn.metrics import normalized_mutual_info_score
from src.calibrator import apply_per_branch_temperature_scaling as pb
o={}
for ds in ["trec","semeval"]:
    L=load(ds)["train"]["L"]; cls=[set(c[c>=0]) for c in L.T]
    N=np.zeros((L.shape[1],L.shape[1]))  # raw sklearn NMI, as before the constant-pair fix
    for a in range(L.shape[1]):
        for b in range(a+1,L.shape[1]):
            both=(L[:,a]>=0)&(L[:,b]>=0)
            if both.sum()>=2: N[a,b]=normalized_mutual_info_score(L[both,a],L[both,b])
    i,j=np.triu_indices(L.shape[1],1); one=N[i,j]>0.999999
    o[ds]={"unipolar_lfs":sum(len(c)==1 for c in cls),"M":L.shape[1],"pairs_nmi_1":int(one.sum()),"of_which_different_classes":sum(cls[a].isdisjoint(cls[b]) for a,b in zip(i[one],j[one]))}
p=np.array([[.33,.31,.36]]); q=pb(p,0.1,1.0,np.array([0,1]),np.array([2,]))
o["per_branch_argmax_flip"]={"before":p.tolist(),"after":q.round(3).tolist()}
(ROOT/"results/audit_checks.json").write_text(json.dumps(o,indent=1,default=int)); print(json.dumps(o,default=int))
