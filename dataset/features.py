import argparse
from pathlib import Path
import pandas as pd
from common import SPLITS,LOOKBACK_DAYS,OUTSIDE,OTHER,SELF,connect,split_of,add_rates

CLOSES = "x.pr_closes c"
OUT_CLOSES = f"x.pr_closes c JOIN m.prs_opened o USING (pr_id) WHERE {OUTSIDE}"
COUNTS = [
    ("author_prs","author","SELECT author AS k, ts FROM m.prs_opened"),
    ("author_merged","author",f"SELECT c.author AS k, c.merged_ts AS ts FROM {CLOSES} WHERE {OTHER}"),
    ("author_merged_any","author",f"SELECT c.author AS k, c.merged_ts AS ts FROM {CLOSES} WHERE c.merged_ts IS NOT NULL"),
    ("author_closed","author",f"SELECT c.author AS k, c.first_close AS ts FROM {CLOSES}"),
    ("author_reviews","author","SELECT reviewer AS k, ts FROM m.reviews"),
    ("author_issues","author","SELECT author AS k, ts FROM m.issues"),
    ("author_repos","author","SELECT author AS k, min(ts) AS ts FROM m.prs_opened GROUP BY author, repo_id"),
    ("repo_prs","repo_id","SELECT repo_id AS k, ts FROM m.prs_opened"),
    ("repo_merged","repo_id",f"SELECT c.repo_id AS k, c.merged_ts AS ts FROM {CLOSES} WHERE {OTHER}"),
    ("repo_closed","repo_id",f"SELECT c.repo_id AS k, c.first_close AS ts FROM {CLOSES}"),
    ("repo_out_prs","repo_id",f"SELECT o.repo_id AS k, o.ts FROM m.prs_opened o WHERE {OUTSIDE}"),
    ("repo_out_merged","repo_id",f"SELECT c.repo_id AS k, c.merged_ts AS ts FROM {OUT_CLOSES} AND {OTHER}"),
    ("repo_out_closed","repo_id",f"SELECT c.repo_id AS k, c.first_close AS ts FROM {OUT_CLOSES}"),
    ("repo_reviews","repo_id","SELECT repo_id AS k, ts FROM m.reviews"),
    ("repo_comments","repo_id","SELECT repo_id AS k, ts FROM m.pr_comments"),
    ("repo_issues","repo_id","SELECT repo_id AS k, ts FROM m.issues"),
    ("pair_prs","pair","SELECT author || '|' || repo_id AS k, ts FROM m.prs_opened"),
    ("pair_merged","pair",f"SELECT c.author || '|' || c.repo_id AS k, c.merged_ts AS ts FROM {CLOSES} WHERE {OTHER}"),
    ("pair_selfmerged","pair",f"SELECT c.author || '|' || c.repo_id AS k, c.merged_ts AS ts FROM {CLOSES} WHERE {SELF}"),
    ("author_merges_here","pair",f"SELECT c.merged_by || '|' || c.repo_id AS k, c.merged_ts AS ts FROM {CLOSES} WHERE c.merged_ts IS NOT NULL"),
]
ALL_TIME = {"author_repos","pair_selfmerged"}

def read_months(folder):
    return pd.concat([pd.read_parquet(f) for f in sorted(folder.glob("*.parquet"))],ignore_index=True)

def api_labels(api):
    lab = read_months(api/"labels")
    com = read_months(api/"commits").merge(lab[["pr_id","api_created_at"]],on="pr_id")
    signed = com[com.signed & (com.committed_at <= com.api_created_at)]
    lab["agent_commit"] = lab.pr_id.isin(signed.pr_id)
    return lab

def count_before(con,name,key,events,all_time,t_max):
    limit = f"AND ts < TIMESTAMP '{t_max}'" if t_max else ""
    con.execute(f"""CREATE OR REPLACE TEMP TABLE events AS
        SELECT k, ts, count(*) OVER (PARTITION BY k ORDER BY ts RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS n
        FROM ({events}) WHERE k IN (SELECT DISTINCT {key} FROM seeds) AND ts IS NOT NULL {limit}""")
    older = "" if all_time else f"ASOF LEFT JOIN events b ON s.{key} = b.k AND s.ts - INTERVAL {LOOKBACK_DAYS} DAY > b.ts"
    minus = "0" if all_time else "coalesce(b.n, 0)"
    con.execute(f"""CREATE OR REPLACE TEMP TABLE seeds AS SELECT s.*, (coalesce(a.n, 0) - {minus})::INT AS {name}
        FROM seeds s ASOF LEFT JOIN events a ON s.{key} = a.k AND s.ts > a.ts {older}""")

def make_seeds(con,lab,t_max):
    con.register("lab",lab)
    until = f"AND o.ts < TIMESTAMP '{t_max}'" if t_max else ""
    con.execute(f"""CREATE OR REPLACE TEMP TABLE seeds AS
        SELECT o.pr_id, o.repo_id, o.repo_name, o.number, o.ts, o.author, o.author || '|' || o.repo_id AS pair,
               (o.author_association = 'NONE')::INT AS first_timer, o.title_len, o.body_len, o.additions, o.deletions,
               o.changed_files, o.commits, o.draft::INT AS draft, o.signed, o.head_prefix,
               l.in_random, l.agent, l.agent_commit, l.found, l.state, l.merged_by_author, l.closed_by_commit, l.landed_label,
               l.api_created_at, l.api_closed_at, l.api_merged_at, {split_of('o.ts')} AS split
        FROM lab l JOIN m.prs_opened o USING (pr_id) WHERE TRUE {until}""")

def add_labels(d,label,label_days):
    window = pd.Timedelta(days=label_days)
    merged = d.api_merged_at.notna() & (d.api_merged_at < d.api_created_at+window)
    other_way = (d.state == "CLOSED") & (d.api_closed_at < d.api_created_at+window) & (d.closed_by_commit.fillna(False) | d.landed_label.fillna(False))
    d["y_other"] = (merged & ~d.merged_by_author.fillna(False).astype(bool)).astype(int)
    d["y_any"] = merged.astype(int)
    d["y_fixed"] = (merged | other_way).astype(int)
    d["y"] = d["y_"+label]
    d["agent2"] = d.agent | d.agent_commit
    return d

def outside_only(d):
    #insiders judged from the past only: merged their own pr here before, or merged anyone's pr here before
    keep = d.found & (d.pair_selfmerged == 0) & (d.author_merges_here == 0) & d.split.notna()
    return d[keep].reset_index(drop=True)

def build(con,lab,t_max=None,label="fixed",label_days=30):
    make_seeds(con,lab,t_max)
    for name,key,events in COUNTS:
        count_before(con,name,key,events,name in ALL_TIME,t_max)
    d = con.sql("SELECT * FROM seeds ORDER BY ts, pr_id").df()
    con.unregister("lab")
    d["author_rejected"] = (d.author_closed-d.author_merged_any).clip(lower=0)
    return add_rates(outside_only(add_labels(d,label,label_days)))

def add_text(d,api):
    d = d.merge(read_months(api/"text"),on="pr_id",how="left")
    d["title"],d["body"] = d.title.fillna(""),d.body.fillna("")
    d["body_empty"] = (d.body.str.strip() == "").astype(int)
    d["body_headers"] = d.body.str.count(r"(?m)^\s*#{1,6}\s")
    d["body_checkboxes"] = d.body.str.count(r"- \[[ xX]\]")
    d["body_links"] = d.body.str.count(r"https?://")
    d["body_code_blocks"] = d.body.str.count("```")//2
    d["mentions_issue"] = d.body.str.contains(r"(?i)(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?) #\d+").astype(int)
    d["title_conventional"] = d.title.str.match(r"^\w+(\([^)]*\))?!?:\s").astype(int)
    return d

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--db",type=Path,default=root/"outputs"/"gh.duckdb")
    ap.add_argument("--api",type=Path,default=root/"outputs")
    ap.add_argument("--out",type=Path,default=root/"out")
    ap.add_argument("--label",choices=["other","any","fixed"],default="fixed")
    ap.add_argument("--label-days",type=int,default=30)
    args = ap.parse_args()
    d = add_text(build(connect(args),api_labels(args.api),label=args.label,label_days=args.label_days),args.api)
    d.to_parquet(args.out/"dataset.parquet")
    r = d[d.in_random]
    print(f"Dataset Check: rows={len(d)}, random={len(r)}, ai_marked={int(d.agent2.sum())}")
    for split in SPLITS:
        s = r[r.split == split]
        print(f"Split Check: {split} n={len(s)}, accepted={s.y.mean():.1%}")

if __name__ == "__main__":
    main()
