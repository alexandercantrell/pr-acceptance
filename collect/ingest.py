import argparse
import gzip
import json
import re
import shutil
import time
import urllib.request
from datetime import datetime,timedelta
from hashlib import blake2b
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from common import AGENT_SIGNATURE

TABLES = ["prs","reviews","pr_comments","issues"]
WANTED = (b'"PullRequestEvent"',b'"PullRequestReviewEvent"',b'"IssueCommentEvent"',b'"IssuesEvent"')
SIGNATURE = re.compile(AGENT_SIGNATURE,re.I)

def h(login):
    #same login -> same code, the login itself is never stored
    return blake2b(login.encode(),digest_size=8).hexdigest() if login else None

def user(u):
    u = u or {}
    return h(u.get("login")),u.get("type")

def pr_row(e,p):
    pr = p["pull_request"]
    author,author_type = user(pr.get("user"))
    head,base = pr.get("head") or {},pr.get("base") or {}
    ref = head.get("ref") or ""
    title,body = pr.get("title") or "",pr.get("body") or ""
    return {"ts":e["created_at"],"action":p["action"],"repo_id":e["repo"]["id"],"repo_name":e["repo"]["name"],
            "pr_id":pr.get("id"),"number":pr.get("number") or p.get("number"),"author":author,"author_type":author_type,
            "author_association":pr.get("author_association"),"merged":pr.get("merged"),"merged_by":user(pr.get("merged_by"))[0],
            "title":title,"body":body,"signed":bool(SIGNATURE.search(title+"\n"+body)),
            "additions":pr.get("additions"),"deletions":pr.get("deletions"),"changed_files":pr.get("changed_files"),
            "commits":pr.get("commits"),"draft":pr.get("draft"),"head_prefix":ref.split("/")[0].lower()[:30] if "/" in ref else "",
            "from_fork":(head.get("repo") or {}).get("id") != (base.get("repo") or {}).get("id")}

def add(out,e):
    t,p,ts,rid = e["type"],e["payload"],e["created_at"],e["repo"]["id"]
    if t == "PullRequestEvent" and p.get("action") in ("opened","closed","reopened"):
        out["prs"].append(pr_row(e,p))
    elif t == "PullRequestReviewEvent":
        r = p.get("review") or {}
        who,kind = user(r.get("user"))
        out["reviews"].append({"ts":ts,"repo_id":rid,"pr_id":(p.get("pull_request") or {}).get("id"),"reviewer":who,"reviewer_type":kind,"state":r.get("state")})
    elif t == "IssueCommentEvent" and (p.get("issue") or {}).get("pull_request"):
        c = p.get("comment") or {}
        who,kind = user(c.get("user"))
        out["pr_comments"].append({"ts":ts,"repo_id":rid,"number":p["issue"].get("number"),"commenter":who,"commenter_type":kind})
    elif t == "IssuesEvent" and p.get("action") in ("opened","closed"):
        out["issues"].append({"ts":ts,"repo_id":rid,"issue_id":(p.get("issue") or {}).get("id"),"action":p["action"],
                              "author":user((p.get("issue") or {}).get("user"))[0]})

def read_hour(hour):
    #streams one hour, the raw file is never written to disk
    out = {t:[] for t in TABLES}
    req = urllib.request.Request(f"https://data.gharchive.org/{hour}.json.gz",headers={"User-Agent":"research-ingest"})
    with urllib.request.urlopen(req,timeout=120) as resp,gzip.GzipFile(fileobj=resp) as f:
        size = int(resp.headers.get("Content-Length") or 0)
        for line in f:
            if any(w in line for w in WANTED):
                add(out,json.loads(line))
    return out,size

def process(job):
    hour,data = job
    for attempt in range(4):
        try:
            out,size = read_hour(hour)
            break
        except Exception:
            if attempt == 3:
                return hour,None,0
            time.sleep(10*(attempt+1))
    for t in TABLES:
        (data/t).mkdir(parents=True,exist_ok=True)
        pd.DataFrame(out[t]).to_parquet(data/t/f"{hour}.parquet")
    return hour,{t:len(v) for t,v in out.items()},size

def hours(start,end):
    d = datetime.fromisoformat(start)
    while d < datetime.fromisoformat(end):
        yield f"{d:%Y-%m-%d}-{d.hour}"
        d += timedelta(hours=1)

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--start",default="2024-01-01")
    ap.add_argument("--end",default="2025-10-01")
    ap.add_argument("--data",type=Path,default=root/"data")
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--min-free-gb",type=int,default=150)
    args = ap.parse_args()
    args.data.mkdir(parents=True,exist_ok=True)
    todo = [(x,args.data) for x in hours(args.start,args.end) if not (args.data/TABLES[-1]/f"{x}.parquet").exists()]
    n,done,failed,streamed = dict.fromkeys(TABLES,0),0,0,0
    with Pool(args.workers) as pool:
        for hour,counts,size in tqdm(pool.imap_unordered(process,todo),total=len(todo)):
            if counts is None:
                failed += 1
                continue
            done += 1
            streamed += size
            for t in TABLES:
                n[t] += counts[t]
            if shutil.disk_usage(args.data).free/1e9 < args.min_free_gb:
                pool.terminate()
                break
    print(f"Ingest Check: hours={done}, failed={failed}, streamed_gb={streamed/1e9:.1f}, "+", ".join(f"{t}={v}" for t,v in n.items()))

if __name__ == "__main__":
    main()
