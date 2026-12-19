import numpy as np
import pandas as pd
import torch as ch
from torch_geometric.data import HeteroData
import argparse
from pathlib import Path
from common import AGENT_BRANCHES,LOOKBACK_DAYS,OUTSIDE,OTHER,connect,load,split_of,count_at

OUTCOMES = ["out_merged_other","out_merged_self","out_rejected","out_open"]
PR_LOG = ["additions","deletions","changed_files","commits","title_len","body_len","age_days"]
PR_FLAG = ["draft","from_fork","first_timer","bot","insider","is_seed"]+OUTCOMES
DEV_LOG = ["opened","merged","closed","reviews"]
REPO_LOG = ["opened","merged","closed","out_opened","out_merged","reviews","issues"]
AGENT = "(o.signed OR o.head_prefix IN ({}))".format(", ".join(f"'{b}'" for b in AGENT_BRANCHES))
DEV_COUNTS = [("opened","SELECT author AS k, ts FROM m.prs_opened"),
              ("merged",f"SELECT c.author AS k, c.merged_ts AS ts FROM x.pr_closes c WHERE {OTHER}"),
              ("closed","SELECT author AS k, first_close AS ts FROM x.pr_closes"),
              ("reviews","SELECT reviewer AS k, ts FROM m.reviews")]
REPO_COUNTS = [("opened","SELECT repo_id AS k, ts FROM m.prs_opened"),
               ("merged",f"SELECT c.repo_id AS k, c.merged_ts AS ts FROM x.pr_closes c WHERE {OTHER}"),
               ("closed","SELECT repo_id AS k, first_close AS ts FROM x.pr_closes"),
               ("out_opened",f"SELECT o.repo_id AS k, o.ts FROM m.prs_opened o WHERE {OUTSIDE}"),
               ("out_merged",f"SELECT c.repo_id AS k, c.merged_ts AS ts FROM x.pr_closes c JOIN m.prs_opened o USING (pr_id) WHERE {OUTSIDE} AND {OTHER}"),
               ("reviews","SELECT repo_id AS k, ts FROM m.reviews"),
               ("issues","SELECT repo_id AS k, ts FROM m.issues")]

def last_k(con,key,k):
    con.execute(f"""CREATE OR REPLACE TEMP TABLE ranked AS
        SELECT {key} AS k, pr_id, ts, row_number() OVER (PARTITION BY {key} ORDER BY ts, pr_id) AS rn
        FROM m.prs_opened WHERE {key} IN (SELECT DISTINCT {key} FROM seeds)""")
    return f"""SELECT p.cutoff, h.pr_id
        FROM (SELECT s.cutoff, s.k, r.rn AS n_before FROM (SELECT DISTINCT cutoff, {key} AS k FROM seeds) s
              ASOF JOIN ranked r ON s.k = r.k AND s.cutoff > r.ts) p
        CROSS JOIN range({k}) i(i) JOIN ranked h ON h.k = p.k AND h.rn = p.n_before - i.i
        WHERE h.ts >= p.cutoff - INTERVAL {LOOKBACK_DAYS} DAY"""

def pr_nodes(con,k_repo,k_author):
    #history outcome is read as of the cutoff, seeds get no outcome
    con.execute(f"CREATE TEMP TABLE hist_r AS {last_k(con,'repo_id',k_repo)}")
    con.execute(f"CREATE TEMP TABLE hist_a AS {last_k(con,'author',k_author)}")
    con.execute("CREATE TEMP TABLE hist AS SELECT DISTINCT cutoff, pr_id FROM (SELECT * FROM hist_r UNION ALL SELECT * FROM hist_a)")
    pr = con.sql(f"""
        WITH nodes AS (SELECT cutoff, pr_id, 1 AS is_seed, y, in_random, agent2::INT AS seed_agent FROM seeds
                       UNION ALL SELECT cutoff, pr_id, 0, NULL, NULL, NULL FROM hist)
        SELECT n.cutoff, n.pr_id, n.is_seed, n.y, n.in_random, {split_of('n.cutoff')} AS split, o.repo_id, o.author,
               o.additions, o.deletions, o.changed_files, o.commits, o.title_len, o.body_len, o.draft::INT AS draft, o.from_fork::INT AS from_fork,
               (o.author_association = 'NONE')::INT AS first_timer, (o.author_type = 'Bot')::INT AS bot,
               (o.author_association IN ('OWNER', 'MEMBER', 'COLLABORATOR'))::INT AS insider,
               coalesce(n.seed_agent, {AGENT}::INT) AS agent,
               CASE WHEN n.is_seed = 1 THEN 0 ELSE epoch(n.cutoff - o.ts) / 86400 END AS age_days,
               (n.is_seed = 0 AND c.merged_ts < n.cutoff AND c.merged_by IS DISTINCT FROM c.author)::INT AS out_merged_other,
               (n.is_seed = 0 AND c.merged_ts < n.cutoff AND c.merged_by IS NOT DISTINCT FROM c.author)::INT AS out_merged_self,
               (n.is_seed = 0 AND c.first_close < n.cutoff AND NOT coalesce(c.merged_ts < n.cutoff, false))::INT AS out_rejected,
               (n.is_seed = 0 AND NOT coalesce(c.first_close < n.cutoff, false))::INT AS out_open
        FROM nodes n JOIN m.prs_opened o USING (pr_id) LEFT JOIN x.pr_closes c USING (pr_id)
        ORDER BY n.cutoff, n.is_seed DESC, n.pr_id""").df()
    pr[OUTCOMES] = pr[OUTCOMES].fillna(0).astype(int)
    return pr

def review_edges(con):
    return con.sql("""SELECT DISTINCT p.cutoff, r.reviewer AS k, p.pr_id FROM pr p JOIN m.reviews r USING (pr_id)
                      WHERE p.is_seed = 0 AND r.ts < p.cutoff AND r.reviewer IS NOT NULL ORDER BY p.cutoff, k, p.pr_id""").df()

def dev_repo_nodes(con):
    con.execute("CREATE TEMP TABLE dev AS SELECT DISTINCT cutoff, author AS k FROM pr WHERE author IS NOT NULL UNION SELECT DISTINCT cutoff, k FROM rev")
    con.execute("CREATE TEMP TABLE repo AS SELECT DISTINCT cutoff, repo_id AS k FROM pr")
    for name,events in DEV_COUNTS:
        count_at(con,"dev",name,events)
    for name,events in REPO_COUNTS:
        count_at(con,"repo",name,events)
    dev = con.sql(f"SELECT *, {split_of('cutoff')} AS split FROM dev ORDER BY cutoff, k").df()
    repo = con.sql(f"SELECT *, {split_of('cutoff')} AS split FROM repo ORDER BY cutoff, k").df()
    return dev,repo

def node_x(df,log_cols,flag_cols=()):
    logs = np.log1p(df[list(log_cols)].fillna(0).clip(lower=0).values.astype(float))
    return ch.tensor(np.concatenate([logs,df[list(flag_cols)].fillna(0).values.astype(float)],axis=1),dtype=ch.float)

def edges(src,src_cols,dst,dst_cols,pairs):
    j = pairs.merge(src[src_cols].assign(src=np.arange(len(src))),on=src_cols)
    j = j.merge(dst[dst_cols].assign(dst=np.arange(len(dst))),on=dst_cols)
    return ch.tensor(np.stack([j.src.values,j.dst.values]),dtype=ch.long)

def to_hetero(pr,dev,repo,rev):
    g = HeteroData()
    g["pr"].x,g["dev"].x,g["repo"].x = node_x(pr,PR_LOG,PR_FLAG),node_x(dev,DEV_LOG),node_x(repo,REPO_LOG)
    g["pr"].y = ch.tensor(pr.y.fillna(-1).values,dtype=ch.float)
    g["pr"].is_seed = ch.tensor(pr.is_seed.values,dtype=ch.bool)
    g["pr"].in_random = ch.tensor(pr.in_random.fillna(False).values.astype(bool))
    g["pr"].pr_id = ch.tensor(pr.pr_id.values)
    g["pr"].agent = ch.tensor(pr.agent.fillna(0).values,dtype=ch.float)
    authored = pr[pr.author.notna()].rename(columns={"author":"k"})[["cutoff","k","pr_id"]]
    g["dev","authored","pr"].edge_index = edges(dev,["cutoff","k"],pr,["cutoff","pr_id"],authored)
    g["pr","in","repo"].edge_index = edges(pr,["cutoff","pr_id"],repo,["cutoff","k"],pr.rename(columns={"repo_id":"k"})[["cutoff","pr_id","k"]])
    g["dev","reviewed","pr"].edge_index = edges(dev,["cutoff","k"],pr,["cutoff","pr_id"],rev)
    for s,r,t in list(g.edge_types):
        g[t,"rev_"+r,s].edge_index = g[s,r,t].edge_index.flip(0)
    return g

def monthly_graphs(pr,dev,repo,rev):
    graphs,nodes = {},[]
    for part in ("train","val","test"):
        p,d,r = (t[t.split == part] for t in (pr,dev,repo))
        graphs[part] = []
        for i,month in enumerate(sorted(p.cutoff.dt.to_period("M").unique())):
            pm,dm,rm,vm = (t[t.cutoff.dt.to_period("M") == month].reset_index(drop=True) for t in (p,d,r,rev))
            graphs[part].append(to_hetero(pm,dm,rm,vm))
            for kind,frame in (("dev",dm),("repo",rm)):
                nodes.append(pd.DataFrame({"part":part,"graph":i,"type":kind,"row":np.arange(len(frame)),"cutoff":frame.cutoff,"k":frame.k.astype(str)}))
        print(f"Graph Check: {part} months={len(graphs[part])}, history={int((p.is_seed == 0).sum())}, devs={len(d)}, repos={len(r)}")
    return graphs,pd.concat(nodes,ignore_index=True)

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--db",type=Path,default=root/"outputs"/"gh.duckdb")
    ap.add_argument("--out",type=Path,default=root/"out")
    ap.add_argument("--k-repo",type=int,default=30)
    ap.add_argument("--k-author",type=int,default=20)
    args = ap.parse_args()
    con = connect(args)
    con.register("ds",load(args.out,["pr_id","y","in_random","agent2"]))
    con.execute("CREATE TEMP TABLE seeds AS SELECT ds.*, o.repo_id, o.author, date_trunc('day', o.ts) AS cutoff FROM ds JOIN m.prs_opened o USING (pr_id)")
    pr = pr_nodes(con,args.k_repo,args.k_author)
    con.register("pr",pr)
    rev = review_edges(con)
    con.register("rev",rev)
    dev,repo = dev_repo_nodes(con)
    h = pr[pr.is_seed == 0]
    assert (h.age_days > 0).all() and pr.loc[pr.is_seed == 1,OUTCOMES].values.sum() == 0 and (h[OUTCOMES].sum(axis=1) == 1).all()
    graphs,nodes = monthly_graphs(pr,dev,repo,rev)
    nodes.to_parquet(args.out/"nodes.parquet")
    ch.save(graphs,args.out/"graph.pt")

if __name__ == "__main__":
    main()
