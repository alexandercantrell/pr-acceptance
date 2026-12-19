import argparse
from pathlib import Path
from tqdm import tqdm
from common import connect,months

OPEN_COLS = """pr_id, repo_id, repo_name, number, ts::TIMESTAMP AS ts, author, author_type, author_association, from_fork,
    length(title) AS title_len, length(body) AS body_len, additions, deletions, changed_files, commits,
    coalesce(draft, false) AS draft, head_prefix, signed"""

def month_sql(raw,month):
    src = lambda t: f"read_parquet('{raw}/{t}/{month}-*.parquet', union_by_name=true)"
    return {"raw_opened":f"""SELECT {OPEN_COLS} FROM {src('prs')} WHERE action = 'opened'
                QUALIFY row_number() OVER (PARTITION BY pr_id ORDER BY ts) = 1""",
            "reviews":f"SELECT DISTINCT ts::TIMESTAMP AS ts, repo_id, pr_id, reviewer, state FROM {src('reviews')} WHERE reviewer_type = 'User'",
            "pr_comments":f"SELECT DISTINCT ts::TIMESTAMP AS ts, repo_id, number, commenter FROM {src('pr_comments')} WHERE commenter_type = 'User'",
            "issues":f"SELECT DISTINCT ts::TIMESTAMP AS ts, repo_id, issue_id, author FROM {src('issues')} WHERE action = 'opened'"}

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw",type=Path,default=root/"data")
    ap.add_argument("--db",type=Path,default=root/"outputs"/"gh.duckdb")
    ap.add_argument("--out",type=Path,default=root/"out")
    ap.add_argument("--first",default="2024-01")
    ap.add_argument("--last",default="2025-09")
    args = ap.parse_args()
    con = connect(args,args.db)
    for month in tqdm(months(args.first,args.last)):
        for name,sql in month_sql(args.raw,month).items():
            con.execute(f"CREATE OR REPLACE TABLE {name} AS {sql}" if month == args.first else f"INSERT INTO {name} {sql}")
    #first opened event per pr across all months
    con.execute("CREATE OR REPLACE TABLE prs_opened AS SELECT * FROM raw_opened QUALIFY row_number() OVER (PARTITION BY pr_id ORDER BY ts) = 1")
    con.execute("DROP TABLE raw_opened")
    n = {t:con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ["prs_opened","reviews","pr_comments","issues"]}
    con.close()
    print(f"Tables Check: months={len(months(args.first,args.last))}, "+", ".join(f"{t}={v}" for t,v in n.items())+f", db_gb={args.db.stat().st_size/1e9:.1f}")

if __name__ == "__main__":
    main()
