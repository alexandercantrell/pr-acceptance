import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import load,auc_ci,rarely_accepts

PAIRS = [("lightgbm","graphsage"),("lightgbm","llm"),("graphsage","llm"),("lightgbm","baseline"),
         ("graphsage_spike","graphsage"),("llm_prefix","llm"),("graphsage_told","graphsage"),("llm_told","llm")]

def load_scores(out):
    d = load(out)
    d["baseline"] = d.repo_out_merge_rate
    names = sorted(p.stem[len("preds_"):] for p in out.glob("preds_*.parquet") if "smoke" not in p.name)
    for n in names:
        d = d.merge(pd.read_parquet(out/f"preds_{n}.parquet").rename(columns={"score":n}),on="pr_id",how="left")
    return d,names

def model_table(d,names,rng):
    r = d[d.in_random]
    train,val,test = (r[r.split == s] for s in ("train","val","test"))
    new_repo = ~test.repo_id.isin(pd.concat([train,val]).repo_id)
    rarely = rarely_accepts(test)
    rows = []
    for m in ["baseline"]+names:
        t,v = test[test[m].notna()],val[val[m].notna()]
        auc,lo,hi = auc_ci(t.y,t[m],rng)
        keep = ~rarely[t.index]
        w,wlo,whi = auc_ci(t.y[keep],t[m][keep],rng)
        rows.append({"model":m,"n":len(t),"test_auc":auc,"lo":lo,"hi":hi,"without_rarely":w,"without_lo":wlo,"without_hi":whi,
                     "val_auc":roc_auc_score(v.y,v[m]) if len(v) else np.nan,"new_repo_auc":roc_auc_score(t.y[new_repo[t.index]],t[m][new_repo[t.index]])})
        print(f"Result Check: {m} test={auc:.4f} [{lo:.4f}, {hi:.4f}], without rarely={w:.4f}, new repos={rows[-1]['new_repo_auc']:.4f}")
    return rows

def ai_table(d,names):
    t = d[d.split == "test"]
    rows = []
    for m in names:
        for who,x in (("ai",t[t.agent2]),("other",t[t.in_random & ~t.agent2])):
            x = x[x[m].notna()]
            p = x[m] if m.startswith("lightgbm") else 1/(1+np.exp(-x[m]))
            rows.append({"model":m,"who":who,"n":len(x),"accepted":x.y.mean(),"expected":p.mean()})
        print(f"AI Check: {m} accepted={rows[-2]['accepted']:.1%}, expected={rows[-2]['expected']:.1%}")
    return rows

def paired(d,seed):
    #both models scored on the same resampled prs, so the ci of the difference is fair
    t = d[d.in_random & (d.split == "test")]
    y = t.y.values
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0,len(t),len(t)) for _ in range(1000)]
    rows = []
    for a,b in PAIRS:
        sa,sb = t[a].values,t[b].values
        boot = np.array([roc_auc_score(y[i],sa[i])-roc_auc_score(y[i],sb[i]) for i in idx])
        lo,hi = np.percentile(boot,[2.5,97.5])
        rows.append({"a":a,"b":b,"diff":roc_auc_score(y,sa)-roc_auc_score(y,sb),"lo":lo,"hi":hi})
        print(f"Paired Check: {a} - {b} = {rows[-1]['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    return rows

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=root/"out")
    ap.add_argument("--seed",type=int,default=42)
    args = ap.parse_args()
    d,names = load_scores(args.out)
    pd.DataFrame(model_table(d,names,np.random.default_rng(args.seed))).to_csv(args.out/"results.csv",index=False,float_format="%.4f")
    pd.DataFrame(ai_table(d,names)).to_csv(args.out/"ai_expected.csv",index=False,float_format="%.4f")
    pd.DataFrame(paired(d,args.seed)).to_csv(args.out/"paired.csv",index=False,float_format="%.4f")

if __name__ == "__main__":
    main()
