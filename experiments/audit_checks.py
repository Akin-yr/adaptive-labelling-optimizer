import sys,json,numpy as np; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.common import *
from src.profiler import compute_nmi_matrix
from src.calibrator import apply_per_branch_temperature_scaling as pb
o={}
for ds in ["trec","semeval"]:
    L=load(ds)["train"]["L"]; cls=[set(c[c>=0]) for c in L.T]; N=compute_nmi_matrix(L)
    i,j=np.triu_indices(L.shape[1],1); one=N[i,j]>0.999999
    o[ds]={"unipolar_lfs":sum(len(c)==1 for c in cls),"M":L.shape[1],"pairs_nmi_1":int(one.sum()),"of_which_different_classes":sum(cls[a].isdisjoint(cls[b]) for a,b in zip(i[one],j[one]))}
p=np.array([[.33,.31,.36]]); q=pb(p,0.1,1.0,np.array([0,1]),np.array([2,]))
o["per_branch_argmax_flip"]={"before":p.tolist(),"after":q.round(3).tolist()}
(ROOT/"results/audit_checks.json").write_text(json.dumps(o,indent=1,default=int)); print(json.dumps(o,default=int))
