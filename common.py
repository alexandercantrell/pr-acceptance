import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SPLITS = {"train":("2024-07-01","2025-05-01"),"val":("2025-05-01","2025-06-01"),"test":("2025-07-01","2025-10-01")}
LOOKBACK_DAYS = 180
POPULATION = "author_type = 'User' AND from_fork AND author_association IN ('CONTRIBUTOR', 'NONE')"
OUTSIDE = POPULATION.replace("author_type","o.author_type").replace("from_fork","o.from_fork").replace("author_association","o.author_association")
OTHER = "c.merged_ts IS NOT NULL AND c.merged_by IS DISTINCT FROM c.author"
SELF = "c.merged_ts IS NOT NULL AND c.merged_by IS NOT DISTINCT FROM c.author"
AGENT_BRANCHES = ("claude","codex","cursor","copilot","devin","jules")
AGENT_SIGNATURE = (r"generated with \[?claude code|claude\.ai/code|noreply@anthropic\.com|co-authored-by:\s*(claude|cursor|copilot)"
                   r"|cursoragent@cursor\.com|chatgpt\.com/codex|devin\.ai|jules\.google|copilot-swe-agent")

PR_F = ["first_timer","title_len","body_len","body_empty","body_headers","body_checkboxes","body_links","body_code_blocks",
        "mentions_issue","title_conventional","additions","deletions","changed_files","commits","draft"]
AUTHOR_F = ["author_prs","author_merged","author_rejected","author_reviews","author_issues","author_repos","author_merge_rate",
            "pair_prs","pair_merged"]
REPO_F = ["repo_prs","repo_merged","repo_closed","repo_out_prs","repo_out_merged","repo_out_closed","repo_reviews",
          "repo_comments","repo_issues","repo_merge_rate","repo_out_merge_rate"]
FEATS = PR_F+AUTHOR_F+REPO_F

MODELS = {
    "lightgbm": lambda seed: lgb.LGBMClassifier(n_estimators=2000,learning_rate=0.03,num_leaves=31,min_child_samples=40,subsample=0.8,
                                                subsample_freq=1,colsample_bytree=0.8,random_state=seed,n_jobs=4,verbose=-1),
    "shuffled": lambda seed: lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=31,min_child_samples=40,random_state=seed,n_jobs=4,verbose=-1),
}

def months(first="2024-01",last="2025-09"):
    year,month = map(int,first.split("-"))
    out = []
    while f"{year}-{month:02d}" <= last:
        out.append(f"{year}-{month:02d}")
        year,month = (year+1,1) if month == 12 else (year,month+1)
    return out

def split_of(col):
    cases = " ".join(f"WHEN {col} >= '{a}' AND {col} < '{b}' THEN '{name}'" for name,(a,b) in SPLITS.items())
    return f"CASE {cases} END"

def connect(args,db=None):
    (args.out/"tmp").mkdir(parents=True,exist_ok=True)
    con = duckdb.connect(str(db) if db else ":memory:")
    con.execute(f"SET threads=3; SET memory_limit='6GB'; SET preserve_insertion_order=false; SET temp_directory='{args.out/'tmp'}'")
    if db is None:
        con.execute(f"ATTACH '{args.db}' AS m (READ_ONLY)")
        con.execute(f"ATTACH '{args.out/'extra.duckdb'}' AS x (READ_ONLY)")
    return con

def load(out,cols=None):
    return pd.read_parquet(out/"dataset.parquet",columns=cols)

def save_preds(path,ids,scores):
    pd.DataFrame({"pr_id":np.asarray(ids),"score":np.asarray(scores)}).to_parquet(path)

def count_at(con,table,name,events,time="cutoff"):
    #events with the same key in the 180 days before each row's time (asof joins on a running count)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE events AS
        SELECT k, ts, count(*) OVER (PARTITION BY k ORDER BY ts RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS n
        FROM ({events}) WHERE k IN (SELECT DISTINCT k FROM {table}) AND ts IS NOT NULL""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE {table} AS SELECT s.*, (coalesce(a.n, 0) - coalesce(b.n, 0))::INT AS {name}
        FROM {table} s ASOF LEFT JOIN events a ON s.k = a.k AND s.{time} > a.ts
        ASOF LEFT JOIN events b ON s.k = b.k AND s.{time} - INTERVAL {LOOKBACK_DAYS} DAY > b.ts""")

def add_rates(d):
    prior = d[(d.split == "train") & d.in_random].y.mean()
    d["repo_merge_rate"] = (d.repo_merged+prior*5)/(d.repo_closed+5)
    d["repo_out_merge_rate"] = (d.repo_out_merged+prior*5)/(d.repo_out_closed+5)
    d["author_merge_rate"] = (d.author_merged+prior*2)/(d.author_closed+2)
    return d

def fit(train,val,cols,seed):
    model = MODELS["lightgbm"](seed)
    return model.fit(train[cols],train.y,eval_set=[(val[cols],val.y)],eval_metric="auc",callbacks=[lgb.early_stopping(100,verbose=False)])

def auc_ci(y,s,rng,n=1000):
    y,s = np.asarray(y),np.asarray(s)
    boots = []
    for _ in range(n):
        i = rng.integers(0,len(y),len(y))
        if y[i].min() != y[i].max():
            boots.append(roc_auc_score(y[i],s[i]))
    return roc_auc_score(y,s),*np.percentile(boots,[2.5,97.5])

def rarely_accepts(t):
    #repositories that merged under 10% of at least 5 closed outside prs in the last 180 days
    return (t.repo_out_closed >= 5) & (t.repo_out_merged/t.repo_out_closed.clip(lower=1) < 0.10)
