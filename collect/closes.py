import argparse
from pathlib import Path
from tqdm import tqdm
from common import connect,months

def load_close_events(con,raw):
    con.execute("CREATE TABLE IF NOT EXISTS close_events (pr_id BIGINT, repo_id BIGINT, author VARCHAR, ts TIMESTAMP, merged BOOLEAN, merged_by VARCHAR, month VARCHAR)")
    done = {r[0] for r in con.execute("SELECT DISTINCT month FROM close_events").fetchall()}
    for m in tqdm([m for m in months() if m not in done]):
        con.execute(f"""INSERT INTO close_events
            SELECT pr_id, any_value(repo_id), any_value(author), ts::TIMESTAMP, coalesce(merged, false), any_value(merged_by), '{m}'
            FROM read_parquet('{raw}/prs/{m}-*.parquet', union_by_name=true)
            WHERE action = 'closed' GROUP BY pr_id, ts::TIMESTAMP, coalesce(merged, false)""")

def first_closes(con):
    #first close and merge time never change when later data arrives (the last close does)
    con.execute("""CREATE OR REPLACE TABLE pr_closes AS
        SELECT pr_id, any_value(repo_id) AS repo_id, any_value(author) AS author,
               min(ts) AS first_close, min(ts) FILTER (WHERE merged) AS merged_ts,
               arg_min(merged_by, ts) FILTER (WHERE merged) AS merged_by
        FROM close_events GROUP BY pr_id""")

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw",type=Path,default=root/"data")
    ap.add_argument("--out",type=Path,default=root/"out")
    args = ap.parse_args()
    con = connect(args,args.out/"extra.duckdb")
    load_close_events(con,args.raw)
    first_closes(con)
    n,merged = con.execute("SELECT count(*), count(merged_ts) FROM pr_closes").fetchone()
    print(f"Closes Check: prs={n}, merged={merged}")

if __name__ == "__main__":
    main()
