import argparse
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch as ch
import torch.nn.functional as F
from torch import nn
from peft import LoraConfig,get_peft_model
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM,AutoTokenizer
from common import AGENT_SIGNATURE,load,save_preds

QUESTION = "\n\nWill a maintainer merge this pull request? Answer:"
SIGNATURE_LINE = re.compile(r"(?im)^.*("+AGENT_SIGNATURE+r").*$")
AGENT_NOTE = "This pull request is marked as written by an AI coding tool.\n"

def facts(r,told):
    who = "a first-time contributor to" if r.first_timer else "a returning contributor to"
    return ((AGENT_NOTE if told and r.agent2 else "")+
            f"Repository: {r.repo_out_prs:.0f} pull requests from outside contributors opened in the last 180 days; "
            f"{r.repo_out_merged:.0f} of {r.repo_out_closed:.0f} closed ones were merged. All pull requests: {r.repo_merged:.0f} of {r.repo_closed:.0f} closed ones merged.\n"
            f"Author: {who} this repository; {r.pair_prs:.0f} earlier pull requests here, {r.pair_merged:.0f} merged. Elsewhere in the last 180 days: "
            f"{r.author_prs:.0f} pull requests opened in {r.author_repos:.0f} repositories, {r.author_merged:.0f} merged, {r.author_rejected:.0f} closed unmerged.\n"
            f"Change: {r.additions:.0f} lines added, {r.deletions:.0f} deleted, {r.changed_files:.0f} files, {r.commits:.0f} commits.\n")

def load_llm(args):
    gpu = args.device == "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.model,dtype=ch.bfloat16 if gpu else ch.float32).to(args.device)
    model = get_peft_model(base,LoraConfig(r=args.rank,lora_alpha=2*args.rank,lora_dropout=0.05,task_type="CAUSAL_LM",target_modules=["q_proj","k_proj","v_proj","o_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    yes,no = (tok.encode(w,add_special_tokens=False)[0] for w in (" Yes"," No"))
    return {"tok":tok,"model":model,"llm":model.base_model.model,"params":params,"yes":yes,"no":no,"gpu":gpu,"device":args.device,
            "told":args.agent_flag,"body_tokens":args.body_tokens,"question":tok.encode(QUESTION,add_special_tokens=False),"proj":None}

def add_prefix(s,path,train_ids):
    #st-kglp: graphsage [pr, author, repo] vectors -> mlp -> 3 soft tokens in front of the prompt
    g = ch.load(path)
    s["row"] = pd.Series(np.arange(len(g["pr_id"])),index=g["pr_id"].numpy())
    train = g["emb"][s["row"].reindex(train_ids).dropna().astype(int).values]
    s["emb"] = ((g["emb"]-train.mean(0))/train.std(0).clamp(min=1e-6)).to(s["device"])
    hidden = s["llm"].config.hidden_size
    s["proj"] = nn.Sequential(nn.Linear(s["emb"].shape[2],1024),nn.GELU(),nn.Linear(1024,hidden)).to(s["device"])
    s["slot"] = nn.Parameter(ch.zeros(s["emb"].shape[1],hidden,device=s["device"]))
    s["params"] += list(s["proj"].parameters())+[s["slot"]]

def encode(s,rows):
    tok,ids = s["tok"],[]
    for r in rows.itertuples():
        #ai signatures are removed so the blind model is really blind
        head = tok.encode(facts(r,s["told"])+"Title: "+SIGNATURE_LINE.sub("",r.title)[:300]+"\nDescription: ",add_special_tokens=False)
        body = tok.encode(SIGNATURE_LINE.sub("",r.body)[:8000],add_special_tokens=False)[:s["body_tokens"]]
        ids.append(head+body+s["question"])
    w = max(map(len,ids))
    t = ch.full((len(ids),w),tok.pad_token_id)
    m = ch.zeros((len(ids),w),dtype=ch.long)
    for i,x in enumerate(ids):
        t[i,w-len(x):] = ch.tensor(x)
        m[i,w-len(x):] = 1
    return t.to(s["device"]),m.to(s["device"])

def logits(s,rows):
    t,m = encode(s,rows)
    llm = s["llm"]
    with ch.autocast("cuda",dtype=ch.bfloat16,enabled=s["gpu"]):
        if s["proj"] is None:
            last = llm.model(input_ids=t,attention_mask=m).last_hidden_state[:,-1]
        else:
            idx = ch.as_tensor(s["row"].reindex(rows.pr_id).fillna(-1).astype(int).values,device=s["device"])
            prefix = s["proj"](s["emb"][idx.clamp(min=0)]*(idx >= 0)[:,None,None])+s["slot"]
            e = llm.get_input_embeddings()(t)
            mask = ch.cat([ch.ones_like(m[:,:prefix.shape[1]]),m],1)
            last = llm.model(inputs_embeds=ch.cat([prefix.to(e.dtype),e],1),attention_mask=mask).last_hidden_state[:,-1]
        return (last@llm.lm_head.weight[[s["no"],s["yes"]]].T).float()

@ch.no_grad()
def score(s,df,batch=32):
    #logit(" Yes") - logit(" No")
    s["model"].eval()
    order = (df.title.str.len()+df.body.str.len().clip(upper=8000)).sort_values().index
    parts = []
    for i in range(0,len(df),batch):
        z = logits(s,df.loc[order[i:i+batch]])
        parts.append((z[:,1]-z[:,0]).cpu())
    return pd.Series(ch.cat(parts).numpy(),index=order).reindex(df.index).values

def train(s,train_rows,val,args):
    steps = max(1,args.epochs*-(-len(train_rows)//(args.batch*args.accumulate)))
    opt = ch.optim.AdamW(s["params"],lr=args.lr,weight_decay=0.0)
    sched = ch.optim.lr_scheduler.LambdaLR(opt,lambda i: min(1.0,(i+1)/args.warmup)*max(0.0,1-i/steps))
    rng = np.random.default_rng(args.seed)
    step,losses = 0,[]
    for _ in range(args.epochs):
        order = rng.permutation(len(train_rows))
        for n,i in enumerate(range(0,len(train_rows),args.batch),1):
            s["model"].train()
            rows = train_rows.iloc[order[i:i+args.batch]]
            loss = F.cross_entropy(logits(s,rows),ch.tensor(rows.y.values.astype(int),device=s["device"]))
            (loss/args.accumulate).backward()
            losses.append(loss.item())
            if n%args.accumulate and i+args.batch < len(train_rows):
                continue
            ch.nn.utils.clip_grad_norm_(s["params"],1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step%args.eval_every == 0 or step == steps:
                print(f"step {step}/{steps}: loss {np.mean(losses[-args.eval_every*args.accumulate:]):.4f}, val {roc_auc_score(val.y,score(s,val)):.4f}",flush=True)

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=root/"out")
    ap.add_argument("--model",default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--device",default="cuda" if ch.cuda.is_available() else "cpu")
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--epochs",type=int,default=2)
    ap.add_argument("--batch",type=int,default=4)
    ap.add_argument("--accumulate",type=int,default=4)
    ap.add_argument("--lr",type=float,default=1e-4)
    ap.add_argument("--warmup",type=int,default=100)
    ap.add_argument("--rank",type=int,default=16)
    ap.add_argument("--body-tokens",type=int,default=256)
    ap.add_argument("--eval-every",type=int,default=400)
    ap.add_argument("--limit",type=int,default=0)
    ap.add_argument("--agent-flag",action="store_true")
    ap.add_argument("--graph-prefix",default=None)
    args = ap.parse_args()
    ch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ch.set_num_threads(4)
    d = load(args.out)
    #the told model also trains on the extra ai-marked prs
    train_rows = d[(d.split == "train") & (d.in_random | (d.agent2 if args.agent_flag else False))]
    val = d[(d.split == "val") & d.in_random]
    val = val.sample(min(2000,len(val)),random_state=args.seed)
    test = d[d.split != "train"]
    if args.limit:
        train_rows,val,test = train_rows.sample(args.limit,random_state=args.seed),val.head(args.limit),test.sample(args.limit,random_state=args.seed)
    s = load_llm(args)
    if args.graph_prefix:
        add_prefix(s,args.out/args.graph_prefix,train_rows.pr_id.values)
    start = time.time()
    train(s,train_rows,val,args)
    minutes = (time.time()-start)/60
    name = "llm"+("_told" if args.agent_flag else "")+("_prefix" if args.graph_prefix else "")+("_smoke" if args.limit else "")
    s["model"].save_pretrained(str(args.out/f"lora_{name}"))
    save_preds(args.out/f"preds_{name}.parquet",test.pr_id.values,score(s,test))
    peak = ch.cuda.max_memory_allocated()/1e9 if args.device == "cuda" else 0.0
    print(f"LLM Check: {name} train_minutes={minutes:.0f}, peak_gb={peak:.1f}")

if __name__ == "__main__":
    main()
