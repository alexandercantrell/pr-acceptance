import argparse
from pathlib import Path
from common import connect,POPULATION
from dataset.features import COUNTS,api_labels,make_seeds,count_before,add_labels

def archive(con):
    #what the population rule removes from every pr opened in the study months
    return con.sql(f"""SELECT count(*) AS opened, count_if(author_type IS DISTINCT FROM 'User') AS bots,
        count_if(author_type = 'User' AND NOT from_fork) AS same_repo,
        count_if(author_type = 'User' AND from_fork AND author_association NOT IN ('CONTRIBUTOR','NONE')) AS insiders,
        count_if({POPULATION}) AS population
        FROM m.prs_opened WHERE ts >= TIMESTAMP '2024-07-01' AND ts < TIMESTAMP '2025-10-01'""").df().iloc[0]

def sample(con,lab):
    #same steps as features.build, counted one at a time
    make_seeds(con,lab,None)
    for name,key,events in COUNTS:
        if name in ("pair_selfmerged","author_merges_here"):
            count_before(con,name,key,events,name == "pair_selfmerged",None)
    d = add_labels(con.sql("SELECT * FROM seeds").df(),"fixed",30)
    return d[d.in_random]

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--db",type=Path,default=root/"outputs"/"gh.duckdb")
    ap.add_argument("--api",type=Path,default=root/"outputs")
    ap.add_argument("--out",type=Path,default=root/"out")
    args = ap.parse_args()
    con = connect(args)
    print("Archive Check: "+", ".join(f"{k}={int(v)}" for k,v in archive(con).items()))
    lab = api_labels(args.api)
    d = sample(con,lab)
    per_month = d.ts.dt.strftime("%Y-%m").value_counts()
    print(f"Sample Check: sampled={len(d)}, months={len(per_month)}, per_month={per_month.min()}-{per_month.max()}")
    a = d[d.split.notna()]
    b = a[a.found]
    c = b[b.pair_selfmerged == 0]
    e = c[c.author_merges_here == 0]
    print(f"Funnel Check: in_months={len(a)}, found={len(b)}, no_selfmerge_before={len(c)}, no_merge_rights={len(e)}")
    print(f"Label Check: merged_30d={int(e.y_any.sum())}, other_way={int((e.y_fixed-e.y_any).sum())}, accepted={e.y_fixed.mean():.1%}")

if __name__ == "__main__":
    main()
