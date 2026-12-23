"""Stratified paired analysis of fixed-report acoustic interventions."""
import json,sys
from pathlib import Path
import numpy as np

def load(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf8").splitlines() if x]

def audit(rows, pairs):
    lookup = {(r["id"],r["name"]):r for r in pairs if r["group"]=="dev"}
    assert len(lookup)==len(rows)==len({(r["id"],r["concept"]) for r in rows})
    rng=np.random.default_rng(20261216)
    for r in rows:
        r["truth"]=lookup[r["id"],r["concept"]]["truth"]
    output={}
    for split in ("balanced","all"):
        for concept in ("both","high_band_energy","quiet_gap"):
            for truth in (None,0,1):
                sub=[r for r in rows if (split=="all" or r["is_balanced"]) and
                     (concept=="both" or r["concept"]==concept) and (truth is None or r["truth"]==truth)]
                ids,ix=np.unique([r["id"] for r in sub],return_inverse=True)
                delta=np.array([r["correct_fact"]-r["wrong_fact"] for r in sub])
                hit=np.array([r["margin"]>0 for r in sub],float)
                sums=np.stack([np.bincount(ix,weights=x) for x in (delta,hit,np.ones(len(ix)))],1)
                boot=sums[rng.integers(len(ids),size=(10000,len(ids)))].sum(1)
                ci=np.quantile(boot[:,:2]/boot[:,2:], [.025,.975],axis=0)
                key=f"{split}/{concept}/{truth}"
                output[key]=dict(n=len(sub),audio=len(ids),delta=float(delta.mean()),ci=ci[:,0].tolist(),
                      accuracy=float(hit.mean()),acc_ci=ci[:,1].tolist(),wins=int((delta>0).sum()),ties=int((delta==0).sum()))
    return output

if __name__=="__main__":
    print(json.dumps(audit(load(sys.argv[1]),load(sys.argv[2])),indent=2))
