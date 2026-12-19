import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch as ch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel,AutoModelForCausalLM,AutoTokenizer
from common import SPLITS,LOOKBACK_DAYS,OUTSIDE,OTHER,connect,load,months,count_at

#spike step 1: an llm writes a short profile of each author and repo every month, then it gets embedded (step 2 is models.gnn --spike)
#a profile for month M only uses prs opened before M and their outcome as known on the first day of M
KEYS = {"dev":("author","c.author"),"repo":("CAST(repo_id AS VARCHAR)","CAST(c.repo_id AS VARCHAR)")}

def keys(d,month):
    d = d[d.ts.dt.strftime("%Y-%m") == month]
    start = pd.Timestamp(month+"-01")
    dev = pd.DataFrame({"type":"dev","cutoff":start,"k":d.author.unique()})
    repo = d.drop_duplicates("repo_id")[["repo_id","repo_name"]].rename(columns={"repo_id":"k"}).assign(type="repo",cutoff=start)
    repo["k"] = repo.k.astype(str)
    return dev,repo

def profile_counts(kind):
    k,ck = KEYS[kind]
    counts = [("opened",f"SELECT {k} AS k, ts FROM m.prs_opened"),
              ("merged",f"SELECT {ck} AS k, c.merged_ts AS ts FROM x.pr_closes c WHERE c.merged_ts IS NOT NULL"),
              ("closed",f"SELECT {ck} AS k, c.first_close AS ts FROM x.pr_closes c")]
    if kind == "repo":
        counts += [("out_opened",f"SELECT CAST(o.repo_id AS VARCHAR) AS k, o.ts FROM m.prs_opened o WHERE {OUTSIDE}"),
                   ("out_merged",f"SELECT CAST(c.repo_id AS VARCHAR) AS k, c.merged_ts AS ts FROM x.pr_closes c JOIN m.prs_opened o USING (pr_id) WHERE {OUTSIDE} AND {OTHER}")]
    return counts

def history(con,frame,kind,n_titles):
    con.register("frame",frame[["cutoff","k"]])
    con.execute("CREATE OR REPLACE TEMP TABLE ents AS SELECT * FROM frame")
    for name,events in profile_counts(kind):
        count_at(con,"ents",name,events)
    counts = con.sql("SELECT * FROM ents").df()
    k = KEYS[kind][0]
    con.execute(f"""CREATE OR REPLACE TEMP TABLE ranked AS
        SELECT {k} AS k, pr_id, ts, row_number() OVER (PARTITION BY {k} ORDER BY ts, pr_id) AS rn
        FROM m.prs_opened WHERE {k} IN (SELECT k FROM ents)""")
    recent = con.sql(f"""
        SELECT p.cutoff, p.k, h.pr_id, h.ts, i.i AS age_rank,
               CASE WHEN c.merged_ts < p.cutoff THEN 'merged' WHEN c.first_close < p.cutoff THEN 'closed without merging' ELSE 'still open' END AS outcome
        FROM (SELECT e.cutoff, e.k, r.rn AS n_before FROM ents e ASOF JOIN ranked r ON e.k = r.k AND e.cutoff > r.ts) p
        CROSS JOIN range({n_titles}) i(i) JOIN ranked h ON h.k = p.k AND h.rn = p.n_before - i.i
        LEFT JOIN x.pr_closes c ON c.pr_id = h.pr_id
        WHERE h.ts >= p.cutoff - INTERVAL {LOOKBACK_DAYS} DAY""").df()
    return counts,recent

def titles(con,raw,pr_ids):
    con.register("want",pd.DataFrame({"pr_id":pr_ids}))
    return con.sql(f"""SELECT pr_id, any_value(title) AS title FROM read_parquet('{raw}/prs/*.parquet', union_by_name=true)
                       WHERE action = 'opened' AND pr_id IN (SELECT pr_id FROM want) GROUP BY pr_id""").df()

def prompt(kind,row,lines,words):
    listing = "\n".join(f"- {t[:120]} ({o})" for t,o in lines) or "- (none)"
    if kind == "dev":
        return (f"Here is a GitHub developer's pull request activity in the last 180 days: {row.opened} pull requests opened, "
                f"{row.merged} merged, {max(row.closed-row.merged,0)} closed without merging. Their most recent pull requests, newest first:\n{listing}\n\n"
                f"In at most {words} words, describe what kind of work this developer does and how their contributions have been received.")
    return (f"Here is a GitHub repository's pull request activity in the last 180 days. Repository: {row.repo_name}. {row.opened} pull requests opened, "
            f"{row.merged} merged, {row.closed} closed in total; from outside contributors, {row.out_opened} opened and {row.out_merged} merged. "
            f"Its most recent pull requests, newest first:\n{listing}\n\n"
            f"In at most {words} words, describe what this project is about and how it treats contributions from outside contributors.")

def month_prompts(con,raw,dev,repo,n_titles,words):
    parts = []
    for kind,frame in (("dev",dev),("repo",repo)):
        counts,recent = history(con,frame,kind,n_titles)
        recent = recent.merge(titles(con,raw,recent.pr_id.unique()),on="pr_id",how="left").fillna({"title":""}).sort_values("age_rank")
        lines = recent.groupby("k").apply(lambda g: list(zip(g.title,g.outcome)),include_groups=False)
        if kind == "repo":
            counts = counts.merge(frame.drop(columns=["cutoff"]),on="k")
        counts["type"] = kind
        counts["lines"] = counts.k.map(lines)
        counts["has_history"] = counts.lines.notna()
        counts["prompt"] = [prompt(kind,r,l if isinstance(l,list) else [],words) for r,l in zip(counts.itertuples(),counts.lines)]
        parts.append(counts)
    return pd.concat(parts,ignore_index=True)

@ch.no_grad()
def generate(prompts,model_name,device,batch=48):
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name,dtype=ch.bfloat16 if device == "cuda" else ch.float32).to(device).eval()
    order = np.argsort([len(p) for p in prompts])
    out = [None]*len(prompts)
    for i in tqdm(range(0,len(prompts),batch)):
        idx = order[i:i+batch]
        chats = [tok.apply_chat_template([{"role":"user","content":prompts[j]}],tokenize=False,add_generation_prompt=True)
                 if tok.chat_template else prompts[j] for j in idx]
        enc = tok(chats,return_tensors="pt",padding=True,truncation=True,max_length=1024).to(device)
        gen = model.generate(**enc,max_new_tokens=96,do_sample=False,pad_token_id=tok.pad_token_id)
        for j,g in zip(idx,gen[:,enc["input_ids"].shape[1]:]):
            out[j] = tok.decode(g,skip_special_tokens=True).strip()
    return out

@ch.no_grad()
def embed(texts,encoder,device,batch=256):
    tok = AutoTokenizer.from_pretrained(encoder)
    model = AutoModel.from_pretrained(encoder).to(device).eval()
    out = []
    for i in range(0,len(texts),batch):
        enc = tok(texts[i:i+batch],padding=True,truncation=True,max_length=128,return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        out.append(F.normalize((h*m).sum(1)/m.sum(1).clamp(min=1),dim=1).cpu())
    return ch.cat(out)

def node_table(prof,vec,nodes):
    #profile vector + a has-profile flag for every dev/repo node of every monthly graph
    row = {(t,m,k):i for i,(t,m,k) in enumerate(zip(prof.type,prof.month,prof.k))}
    nodes["month"] = nodes.cutoff.dt.strftime("%Y-%m")
    table = {}
    for (part,g),frame in nodes.groupby(["part","graph"]):
        table.setdefault(part,{})[g] = {}
        for kind in ("dev","repo"):
            f = frame[frame.type == kind].sort_values("row")
            idx = ch.tensor([row.get((kind,m,k),-1) for m,k in zip(f.month,f.k)])
            x = ch.zeros(len(f),vec.shape[1]+1)
            x[idx >= 0,:-1] = vec[idx[idx >= 0]]
            x[:,-1] = (idx >= 0).float()
            table[part][g][kind] = x
    return {p:[table[p][g] for g in sorted(table[p])] for p in table}

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--db",type=Path,default=root/"outputs"/"gh.duckdb")
    ap.add_argument("--raw",type=Path,default=root/"data")
    ap.add_argument("--out",type=Path,default=root/"out")
    ap.add_argument("--model",default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--encoder",default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--device",default="cuda" if ch.cuda.is_available() else "cpu")
    ap.add_argument("--titles",type=int,default=10)
    ap.add_argument("--words",type=int,default=60)
    ap.add_argument("--limit",type=int,default=0)
    args = ap.parse_args()
    (args.out/"profiles").mkdir(exist_ok=True)
    con = connect(args)
    con.execute("SET memory_limit='4GB'")
    d = load(args.out,["ts","author","repo_id","repo_name"])
    for month in months(SPLITS["train"][0][:7]):
        target = args.out/"profiles"/f"{month}{'_smoke' if args.limit else ''}.parquet"
        if target.exists():
            continue
        dev,repo = keys(d,month)
        if dev.empty:
            continue
        if args.limit:
            dev,repo = dev.head(args.limit//2),repo.head(args.limit//2)
        frame = month_prompts(con,args.raw,dev,repo,args.titles,args.words)
        todo = frame.has_history.values
        frame["profile"] = ""
        frame.loc[todo,"profile"] = generate(frame.prompt[todo].tolist(),args.model,args.device)
        frame.drop(columns=["lines"]).to_parquet(target)
        if args.limit:
            return
    prof = pd.concat([pd.read_parquet(p) for p in sorted((args.out/"profiles").glob("20??-??.parquet"))],ignore_index=True)
    prof = prof[prof.profile.str.len() > 0].reset_index(drop=True)
    prof["month"] = prof.cutoff.dt.strftime("%Y-%m")
    ch.save(node_table(prof,embed(prof.profile.tolist(),args.encoder,args.device),pd.read_parquet(args.out/"nodes.parquet")),args.out/"spike_text.pt")
    print(f"Profile Check: profiles={len(prof)}")

if __name__ == "__main__":
    main()
