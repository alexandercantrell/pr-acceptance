import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import FEATS,PR_F,AUTHOR_F,REPO_F,load,save_preds,add_rates,fit,auc_ci,rarely_accepts

FIXES = [("old rules",False,"y_other"),("self-merged kept",True,"y_other"),("label any merge",True,"y_any"),("label fixed",True,"y_fixed")]

def parts(x,extra=None):
    r = x[x.in_random]
    train = r[r.split == "train"]
    if extra is not None:
        train = pd.concat([train,extra])
    return train,r[r.split == "val"],r[r.split == "test"]

def with_label(d,col):
    return add_rates(d.assign(y=d[col]))

def fixes(d,rng,seed):
    own = d.merged_by_author.fillna(False).astype(bool)
    rows = []
    for name,keep_own,col in FIXES:
        train,val,test = parts(with_label(d if keep_own else d[~own],col))
        model = fit(train,val,FEATS,seed)
        auc,lo,hi = auc_ci(test.y,model.predict_proba(test[FEATS])[:,1],rng)
        rows.append({"setting":name,"train":len(train),"test":len(test),"accepted":test.y.mean(),"auc":auc,"lo":lo,"hi":hi,
                     "val_auc":roc_auc_score(val.y,model.predict_proba(val[FEATS])[:,1]),"baseline":roc_auc_score(test.y,test.repo_out_merge_rate)})
        print(f"Fix Check: {name} auc={auc:.4f} [{lo:.4f}, {hi:.4f}]")
    return rows

def gap(rows,col,rng):
    y,p = rows.y.values,rows[col].values
    boots = []
    for _ in range(1000):
        i = rng.integers(0,len(y),len(y))
        boots.append(y[i].mean()-p[i].mean())
    return y.mean(),p.mean(),*np.percentile(boots,[2.5,97.5])

def ai_gap(x,rng,seed):
    #blind model vs a model told which prs are ai-marked
    x["flag"] = x.agent2.astype(int)
    train,val,_ = parts(x,x[(x.split == "train") & x.agent2 & ~x.in_random])
    x["p_told"] = fit(train,val,FEATS+["flag"],seed).predict_proba(x[FEATS+["flag"]])[:,1]
    test = x[x.split == "test"]
    rows = []
    for who,t in [("ai",test[test.agent2]),("other",test[test.in_random & ~test.agent2])]:
        actual,blind,lo,hi = gap(t,"p",rng)
        _,told,lo2,hi2 = gap(t,"p_told",rng)
        rows.append({"who":who,"n":len(t),"actual":actual,"blind":blind,"blind_lo":lo,"blind_hi":hi,"told":told,"told_lo":lo2,"told_hi":hi2})
        print(f"AI Check: {who} n={len(t)}, actual={actual:.1%}, blind={blind:.1%} (gap {lo:+.1%} to {hi:+.1%}), told={told:.1%}")
    return rows

def rarely(t):
    m = rarely_accepts(t)
    print(f"Rarely Check: share={m.mean():.1%}, accepted={t.y[m].mean():.1%}, auc={roc_auc_score(t.y[m],t.p[m]):.4f}")

def shap(model,t):
    s = np.abs(model.booster_.predict(t[FEATS],pred_contrib=True)[:,:-1]).mean(0)
    s = pd.Series(s/s.sum(),index=FEATS)
    print(f"SHAP Check: repo={s[REPO_F].sum():.1%}, author={s[AUTHOR_F].sum():.1%}, pr={s[PR_F].sum():.1%}")
    return s.sort_values(ascending=False).rename("share").to_frame()

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=root/"out")
    ap.add_argument("--seed",type=int,default=42)
    args = ap.parse_args()
    d = load(args.out)
    rng = np.random.default_rng(args.seed)
    pd.DataFrame(fixes(d,rng,args.seed)).to_csv(args.out/"lgbm_fixes.csv",index=False,float_format="%.4f")
    x = with_label(d,"y_fixed")
    train,val,_ = parts(x)
    model = fit(train,val,FEATS,args.seed)
    print(f"Model Check: trees={model.best_iteration_}")
    x["p"] = model.predict_proba(x[FEATS])[:,1]
    model.booster_.save_model(str(args.out/"model_lightgbm.txt"))
    save_preds(args.out/"preds_lightgbm.parquet",x.pr_id,x.p)
    pd.DataFrame(ai_gap(x,rng,args.seed)).to_csv(args.out/"lgbm_ai.csv",index=False,float_format="%.4f")
    t = x[(x.split == "test") & x.in_random]
    rarely(t)
    shap(model,t).to_csv(args.out/"lgbm_shap.csv",float_format="%.4f")

if __name__ == "__main__":
    main()
