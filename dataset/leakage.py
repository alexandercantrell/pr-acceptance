import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import SPLITS,FEATS,MODELS,connect,fit
from dataset.features import COUNTS,api_labels,build,add_text

def asof_test(con,lab,full):
    #rebuild pretending no data exists after T: every pr opened before T must get the same counts
    cols = [c[0] for c in COUNTS]
    for T in ["2024-12-01","2025-03-01","2025-08-01"]:
        both = build(con,lab,t_max=T).merge(full,on="pr_id",suffixes=("_cut","_full"))
        bad = sum(int((both[c+"_cut"] != both[c+"_full"]).sum()) for c in cols)
        print(f"As-Of Check: T={T}, values={len(both)*len(cols)}, mismatches={bad}")

def maturity_test(train,val,test,label_days):
    last = pd.concat([train,val]).api_created_at.max()+pd.Timedelta(days=label_days)
    ok = last <= pd.Timestamp(SPLITS["test"][0]) and train.ts.max() < val.ts.min() < test.ts.min()
    print(f"Maturity Check: last_label_final={last}, first_test_pr={test.ts.min()}, ok={ok}")

def shuffled_test(train,test,seed):
    rng = np.random.default_rng(seed)
    aucs = []
    for i in range(5):
        model = MODELS["shuffled"](i).fit(train[FEATS],rng.permutation(train.y.values))
        aucs.append(roc_auc_score(test.y,model.predict_proba(test[FEATS])[:,1]))
    print(f"Shuffled Check: auc={np.mean(aucs):.4f}, min={min(aucs):.4f}, max={max(aucs):.4f}")

def canary_test(lab,train,val,test,clean,seed):
    #two columns from the future on purpose: the auc should jump
    future = lab[["pr_id","reviews_total","comments_total"]]
    train,val,test = (x.merge(future,on="pr_id") for x in (train,val,test))
    cols = FEATS+["reviews_total","comments_total"]
    leaky = roc_auc_score(test.y,fit(train,val,cols,seed).predict_proba(test[cols])[:,1])
    print(f"Canary Check: clean={clean:.4f}, leaky={leaky:.4f}")

def within_repo_auc(test,p):
    #each pr is only ranked against prs of the same repository, so the repository's overall rate can't help
    t = test.assign(p=p)
    t = t[t.groupby("repo_id").y.transform("nunique") == 2]
    good = pairs = 0
    for _,g in t.groupby("repo_id"):
        s1,s0 = g.p[g.y == 1].values,g.p[g.y == 0].values
        good += (s1[:,None] > s0).sum()+0.5*(s1[:,None] == s0).sum()
        pairs += len(s1)*len(s0)
    return good/pairs,t.repo_id.nunique(),len(t)/len(test)

def unseen_test(train,val,test,p):
    new_repo = ~test.repo_id.isin(train.repo_id) & ~test.repo_id.isin(val.repo_id)
    new_author = ~test.author.isin(train.author) & ~test.author.isin(val.author)
    for name,m in [("new repo",new_repo.values),("new author",new_author.values),("both new",(new_repo & new_author).values)]:
        print(f"Unseen Check: {name} share={m.mean():.1%}, auc={roc_auc_score(test.y[m],p[m]):.4f}")
    seen,b = ~new_repo.values,test.repo_out_merge_rate.values
    print(f"Unseen Check: seen repo auc={roc_auc_score(test.y[seen],p[seen]):.4f}, baseline seen={roc_auc_score(test.y[seen],b[seen]):.4f}, baseline new={roc_auc_score(test.y[~seen],b[~seen]):.4f}")
    auc,n,share = within_repo_auc(test,p)
    print(f"Within-Repo Check: repos={n}, share={share:.1%}, auc={auc:.4f}, baseline={within_repo_auc(test,b)[0]:.4f}")

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--db",type=Path,default=root/"outputs"/"gh.duckdb")
    ap.add_argument("--api",type=Path,default=root/"outputs")
    ap.add_argument("--out",type=Path,default=root/"out")
    ap.add_argument("--label-days",type=int,default=30)
    ap.add_argument("--seed",type=int,default=42)
    args = ap.parse_args()
    con = connect(args)
    lab = api_labels(args.api)
    full = build(con,lab)
    asof_test(con,lab,full)
    r = add_text(full,args.api)
    r = r[r.in_random]
    train,val,test = (r[r.split == s] for s in SPLITS)
    maturity_test(train,val,test,args.label_days)
    p = fit(train,val,FEATS,args.seed).predict_proba(test[FEATS])[:,1]
    shuffled_test(train,test,args.seed)
    canary_test(lab,train,val,test,roc_auc_score(test.y,p),args.seed)
    unseen_test(train,val,test,p)

if __name__ == "__main__":
    main()
