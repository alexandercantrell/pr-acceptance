import argparse
import base64
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from common import SPLITS,POPULATION,AGENT_BRANCHES,AGENT_SIGNATURE,connect,months

QUERY = """query($ids: [ID!]!) {
  rateLimit { remaining resetAt }
  nodes(ids: $ids) {
    ... on PullRequest {
      databaseId state createdAt closedAt mergedAt
      author { login }
      mergedBy { login }
      labels(first: 20) { nodes { name } }
      timelineItems(itemTypes: [CLOSED_EVENT], last: 1) { nodes { ... on ClosedEvent { closer { __typename } } } }
      commits(first: 10) { nodes { commit { committedDate message } } }
    }
  }
}"""
SIGNATURE = re.compile(AGENT_SIGNATURE,re.I)
LANDED = re.compile(r"\b(merged|integrated|landed)\b",re.I)

def token(root):
    #from the environment or the git-ignored .env, never printed
    env = root/".env"
    if "GITHUB_TOKEN" not in os.environ and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("GITHUB_TOKEN="):
                os.environ["GITHUB_TOKEN"] = line.split("=",1)[1].strip().strip("\"'")
    return os.environ["GITHUB_TOKEN"]

def sample_month(con,month,args):
    #a fixed random sample of outside prs, plus extra ai-marked ones
    branches = ", ".join(f"'{b}'" for b in AGENT_BRANCHES)
    return con.sql(f"""WITH p AS (SELECT pr_id, (signed OR head_prefix IN ({branches})) AS agent FROM m.prs_opened
                                  WHERE {POPULATION} AND strftime(ts, '%Y-%m') = '{month}'),
        r AS (SELECT pr_id FROM p ORDER BY hash(pr_id + {args.seed}) LIMIT {args.per_month}),
        a AS (SELECT pr_id FROM p WHERE agent ORDER BY hash(pr_id + {args.seed}) LIMIT {args.ai_per_month})
        SELECT pr_id, pr_id IN (SELECT pr_id FROM r) AS in_random, agent FROM p
        WHERE pr_id IN (SELECT pr_id FROM r) OR pr_id IN (SELECT pr_id FROM a) ORDER BY pr_id""").df()

def node_id(pr_id):
    return base64.b64encode(f"011:PullRequest{int(pr_id)}".encode()).decode()

def graphql(ids,key):
    body = json.dumps({"query":QUERY,"variables":{"ids":[node_id(i) for i in ids]}}).encode()
    for attempt in range(4):
        req = urllib.request.Request("https://api.github.com/graphql",data=body,headers={"Authorization":f"bearer {key}"})
        try:
            with urllib.request.urlopen(req,timeout=60) as r:
                data = json.load(r).get("data") or {}
        except Exception:
            data = {}
        if data.get("nodes") is not None:
            limit = data.get("rateLimit") or {}
            if limit.get("remaining",5000) < 200:
                time.sleep(max(0,pd.Timestamp(limit["resetAt"]).timestamp()-time.time())+5)
            return data["nodes"]
        time.sleep(5*(attempt+1))
    if len(ids) > 1:
        half = len(ids)//2
        return graphql(ids[:half],key)+graphql(ids[half:],key)
    return [None]

def to_time(v):
    return pd.Timestamp(v).tz_localize(None) if v else pd.NaT

def parse(pr_id,node):
    if not node or node.get("databaseId") != pr_id:
        return {"pr_id":pr_id,"found":False},[]
    author,merger = (node.get("author") or {}).get("login"),(node.get("mergedBy") or {}).get("login")
    close = (node["timelineItems"]["nodes"] or [None])[-1] or {}
    commits = [{"pr_id":pr_id,"committed_at":to_time(c["commit"]["committedDate"]),"signed":bool(SIGNATURE.search(c["commit"]["message"] or ""))}
               for c in node["commits"]["nodes"]]
    return {"pr_id":pr_id,"found":True,"state":node["state"],"api_created_at":to_time(node["createdAt"]),
            "api_closed_at":to_time(node["closedAt"]),"api_merged_at":to_time(node["mergedAt"]),
            "merged_by_author":bool(node["mergedAt"]) and merger is not None and merger == author,
            "closed_by_commit":(close.get("closer") or {}).get("__typename") == "Commit",
            "landed_label":any(LANDED.search(l["name"]) for l in node["labels"]["nodes"])},commits

def fetch(pr_ids,key,batch=50,threads=4):
    chunks = [pr_ids[i:i+batch] for i in range(0,len(pr_ids),batch)]
    outcomes,commits = [],[]
    with ThreadPoolExecutor(threads) as pool:
        for chunk,nodes in zip(chunks,pool.map(lambda c: graphql(c,key),chunks)):
            for pr_id,node in zip(chunk,nodes):
                o,c = parse(pr_id,node)
                outcomes.append(o)
                commits += c
    return pd.DataFrame(outcomes),pd.DataFrame(commits,columns=["pr_id","committed_at","signed"])

def fetch_text(con,raw,month,sample):
    con.register("sampled",sample[["pr_id"]])
    text = con.sql(f"""SELECT pr_id, any_value(title ORDER BY ts) AS title, any_value(body ORDER BY ts) AS body
        FROM read_parquet('{raw}/prs/{month}-*.parquet', union_by_name=true)
        WHERE action = 'opened' AND pr_id IN (SELECT pr_id FROM sampled) GROUP BY pr_id""").df()
    con.unregister("sampled")
    return text

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--db",type=Path,default=root/"outputs"/"gh.duckdb")
    ap.add_argument("--raw",type=Path,default=root/"data")
    ap.add_argument("--api",type=Path,default=root/"outputs")
    ap.add_argument("--out",type=Path,default=root/"out")
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--per-month",type=int,default=4000)
    ap.add_argument("--ai-per-month",type=int,default=3000)
    args = ap.parse_args()
    key = token(root)
    for name in ["labels","commits","text"]:
        (args.api/name).mkdir(parents=True,exist_ok=True)
    con = connect(args)
    for month in months(SPLITS["train"][0][:7]):
        if (args.api/"labels"/f"{month}.parquet").exists():
            continue
        sample = sample_month(con,month,args)
        outcomes,commits = fetch(sample.pr_id.tolist(),key)
        labels = sample.merge(outcomes,on="pr_id")
        commits.to_parquet(args.api/"commits"/f"{month}.parquet")
        fetch_text(con,args.raw,month,sample).to_parquet(args.api/"text"/f"{month}.parquet")
        labels.to_parquet(args.api/"labels"/f"{month}.parquet")
        print(f"Labels Check: month={month}, sampled={len(sample)}, random={int(sample.in_random.sum())}, ai={int(sample.agent.sum())}, "
              f"found={int(labels.found.sum())}, commits={len(commits)}",flush=True)
    n = sum(len(pd.read_parquet(f)) for f in (args.api/"commits").glob("*.parquet"))
    print(f"Labels Check: months={len(list((args.api/'labels').glob('*.parquet')))}, commits={n}")

if __name__ == "__main__":
    main()
