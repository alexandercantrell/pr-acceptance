import argparse
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from common import FEATS,load

TEXT = {
    "repo_out_merge_rate":"how often this repository merged outside pull requests","repo_merge_rate":"how often this repository merged any pull request",
    "pair_merged":"your merged pull requests in this repository","pair_prs":"your earlier pull requests in this repository",
    "author_merge_rate":"your merge rate across GitHub","author_merged":"your merged pull requests elsewhere","author_prs":"your pull requests elsewhere",
    "author_rejected":"your pull requests closed without merge",
    "repo_out_prs":"outside pull requests this repository receives","repo_prs":"pull requests this repository receives",
    "repo_merged":"pull requests this repository merged","repo_closed":"pull requests this repository closed",
    "first_timer":"being a first-time contributor here","additions":"lines added","deletions":"lines deleted","changed_files":"files changed",
    "commits":"number of commits","body_len":"description length","title_len":"title length","draft":"opened as a draft",
}

MISSING = {"None":0,"Zero":1,"NaN":2}

def add(t,node):
    #one tree node into flat arrays so the page can run the same model in the browser
    i = len(t["f"])
    for k in t:
        t[k].append(0)
    if "leaf_value" in node:
        t["f"][i],t["v"][i] = -1,node["leaf_value"]
        return i
    t["f"][i],t["th"][i] = node["split_feature"],node["threshold"]
    t["dl"][i],t["mt"][i] = int(node["default_left"]),MISSING[node["missing_type"]]
    t["l"][i] = add(t,node["left_child"])
    t["r"][i] = add(t,node["right_child"])
    return i

def flatten(model):
    trees = []
    for info in model.dump_model()["tree_info"]:
        t = {k:[] for k in ["f","th","l","r","v","dl","mt"]}
        add(t,info["tree_structure"])
        trees.append(t)
    return trees

def raw_score(trees,x):
    s = 0.0
    for t in trees:
        i = 0
        while t["f"][i] >= 0:
            v = x[t["f"][i]]
            if (t["mt"][i] == 2 and np.isnan(v)) or (t["mt"][i] == 1 and (np.isnan(v) or v == 0)):
                left = t["dl"][i]
            else:
                left = (0 if np.isnan(v) else v) <= t["th"][i]
            i = t["l"][i] if left else t["r"][i]
        s += t["v"][i]
    return s

def sigmoid(x):
    return 1/(1+np.exp(-x))

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=root/"out")
    ap.add_argument("--what-if",nargs="+",choices=FEATS,default=["first_timer","pair_prs","pair_merged","author_merge_rate","repo_out_merge_rate","additions","body_len"])
    args = ap.parse_args()
    d = load(args.out)
    t = d[d.split == "test"].reset_index(drop=True)
    for n in ["graphsage","llm"]:
        t = t.merge(pd.read_parquet(args.out/f"preds_{n}.parquet").rename(columns={"score":n}),on="pr_id",how="left")
    model = lgb.Booster(model_file=str(args.out/"model_lightgbm.txt"))
    x = t[FEATS].astype(float).values
    t["lightgbm"] = model.predict(x)
    contrib = model.predict(x,pred_contrib=True)[:,:-1]
    trees = flatten(model)
    check = np.abs([raw_score(trees,x[i]) for i in range(200)]-model.predict(x[:200],raw_score=True)).max()
    print(f"Tree Check: rows=200, max_diff={check:.2e}")
    top = np.argsort(-np.abs(contrib),axis=1)[:,:5]
    rows = [[r.repo_name,int(r.number),f"{r.ts:%Y-%m-%d}",r.title[:110],int(r.agent2),int(r.y),round(r.lightgbm,4),round(sigmoid(r.graphsage),4),
             round(sigmoid(r.llm),4),[v if v%1 else int(v) for v in x[i]],[[int(j),int(contrib[i,j] > 0)] for j in top[i]]] for i,r in enumerate(t.itertuples())]
    data = {"feats":FEATS,"text":[TEXT.get(f,f) for f in FEATS],"what_if":[FEATS.index(f) for f in args.what_if],"trees":trees,"rows":rows}
    page = (root/"report"/"demo_template.html").read_text().replace("__DATA__",json.dumps(data,separators=(",",":")).replace("</","<\\/"))
    (args.out/"demo.html").write_text(page)
    print(f"Page Check: prs={len(rows)}, ai={int(t.agent2.sum())}, size={len(page)/1e6:.1f} MB")

if __name__ == "__main__":
    main()
