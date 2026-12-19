import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch as ch
import torch.nn.functional as F
from torch import nn
from sklearn.metrics import roc_auc_score
from torch_geometric.nn import HeteroConv,SAGEConv
from common import save_preds

class HeteroSAGE(nn.Module):
    def __init__(self,g,args):
        super().__init__()
        self.spike,self.rho,self.coef,self.dropout = "text" in g["dev"],args.rho,args.align_coef,args.dropout
        if self.spike:
            dim = g["dev"].text.shape[1]-1
            self.text_proj = nn.ModuleDict({t:nn.Sequential(nn.Linear(dim,dim),nn.ReLU(),nn.Dropout(0.1),nn.Linear(dim,args.hidden)) for t in ("dev","repo")})
        self.types = g.node_types
        self.inputs = nn.ModuleDict({t:nn.Linear(g[t].x.shape[1],args.hidden) for t in g.node_types})
        self.convs = nn.ModuleList([HeteroConv({e:SAGEConv((args.hidden,args.hidden),args.hidden,aggr=["mean","max","sum"]) for e in g.edge_types},aggr="sum")
                                    for _ in range(args.layers)])
        self.head = nn.Linear(args.hidden,1)

    def hidden(self,g):
        h = {t:F.relu(self.inputs[t](g[t].x)) for t in self.types}
        if self.spike:
            #spike fusion: node += rho * mlp(profile vector), last column = has a profile
            for t in ("dev","repo"):
                h[t] = h[t]+self.rho*self.text_proj[t](g[t].text[:,:-1])*g[t].text[:,-1:]
        for conv in self.convs:
            out = conv(h,g.edge_index_dict)
            h = {t:F.dropout(F.relu(out[t]),self.dropout,self.training) if t in out else h[t] for t in h}
        return h

    def forward(self,g):
        return self.head(self.hidden(g)["pr"]).squeeze(-1)

    def align_loss(self,h,g,ratio=0.1,repeats=8,max_anchors=512):
        #spike alignment: similarity matrices of graph and profile vectors should match on random node subsets
        losses = []
        for t in ("dev","repo"):
            has = g[t].text[:,-1] > 0
            if has.sum() < 4:
                continue
            a = F.normalize(h[t][has],dim=1)
            b = F.normalize(self.text_proj[t](g[t].text[has,:-1]),dim=1)
            k = int(min(max_anchors,max(2,ratio*len(a))))
            idx = ch.stack([ch.randperm(len(a),device=a.device)[:k] for _ in range(repeats)])
            a,b = a[idx],b[idx]
            losses.append(F.mse_loss(ch.bmm(a,a.transpose(1,2)),ch.bmm(b,b.transpose(1,2))))
        return self.coef*ch.stack(losses).sum() if losses else ch.zeros((),device=h["pr"].device)

    def losses(self,g,mask):
        h = self.hidden(g)
        bce = F.binary_cross_entropy_with_logits(self.head(h["pr"]).squeeze(-1)[mask],g["pr"].y[mask],reduction="sum")
        if not self.spike or not self.training:
            return bce,ch.zeros((),device=bce.device)
        return bce,self.align_loss(h,g)

def add_inputs(graphs,agent_flag,profiles):
    for part,months in graphs.items():
        for i,g in enumerate(months):
            if agent_flag:
                g["pr"].x = ch.cat([g["pr"].x,g["pr"].agent[:,None]],1)
            if profiles is not None:
                for t in ("dev","repo"):
                    g[t].text = profiles[part][i][t]
    return graphs

def standardise(graphs):
    stats = {}
    for t in graphs["train"][0].node_types:
        x = ch.cat([g[t].x for g in graphs["train"]])
        stats[t] = (x.mean(0),x.std(0).clamp(min=1e-6))
    for part in graphs.values():
        for g in part:
            for t in g.node_types:
                g[t].x = (g[t].x-stats[t][0])/stats[t][1]
    return graphs

def mask_of(g,told):
    #random sample prs, plus the extra ai-marked prs for the told model
    m = g["pr"].is_seed & g["pr"].in_random
    return m | (g["pr"].is_seed & (g["pr"].agent > 0)) if told else m

@ch.no_grad()
def evaluate(model,months,device):
    model.eval()
    s,y,r,ids = [],[],[],[]
    for g in months:
        g = g.to(device)
        seed = g["pr"].is_seed.cpu().numpy()
        s.append(model(g).float().cpu().numpy()[seed])
        y.append(g["pr"].y.cpu().numpy()[seed])
        r.append(g["pr"].in_random.cpu().numpy()[seed])
        ids.append(g["pr"].pr_id.cpu().numpy()[seed])
        g.to("cpu")
    s,y,r,ids = (np.concatenate(v) for v in (s,y,r,ids))
    return roc_auc_score(y[r],s[r]),pd.Series(s,index=ids)

def train(train_months,val_months,seed,args,told=False):
    ch.manual_seed(seed)
    np.random.seed(seed)
    model = HeteroSAGE(train_months[0],args).to(args.device)
    opt = ch.optim.Adam(model.parameters(),lr=args.lr,weight_decay=args.wd)
    total = sum(int(mask_of(g,told).sum()) for g in train_months)
    best = (0.0,None,0)
    for epoch in range(1,args.epochs+1):
        model.train()
        opt.zero_grad()
        for g in train_months:
            g = g.to(args.device)
            bce,align = model.losses(g,mask_of(g,told))
            (bce/total+align/len(train_months)).backward()
            g.to("cpu")
        opt.step()
        if epoch%5 == 0:
            auc,_ = evaluate(model,val_months,args.device)
            if auc > best[0]:
                best = (auc,{k:v.detach().clone() for k,v in model.state_dict().items()},epoch)
    model.load_state_dict(best[1])
    return model,best[2]

@ch.no_grad()
def vectors(model,months,device):
    #[pr, author, repo] vectors for every seed pr
    model.eval()
    ids,out = [],[]
    for g in months:
        g = g.to(device)
        h = model.hidden(g)
        seed,n = g["pr"].is_seed,g["pr"].num_nodes
        def owner(edge,pr_first):
            ei = g[edge].edge_index
            p,o = (ei[0],ei[1]) if pr_first else (ei[1],ei[0])
            idx = ch.full((n,),-1,device=ei.device)
            idx[p] = o
            return idx[seed]
        a,r = owner(("dev","authored","pr"),False),owner(("pr","in","repo"),True)
        pick = lambda x,i: x[i.clamp(min=0)]*(i >= 0)[:,None]
        out.append(ch.stack([h["pr"][seed],pick(h["dev"],a),pick(h["repo"],r)],1).cpu())
        ids.append(g["pr"].pr_id[seed].cpu())
        g.to("cpu")
    return ch.cat(ids),ch.cat(out)

def align(x,x_val,y_val):
    #least squares map (with bias) into the full model's coordinates, fitted on val pr inputs only
    out = ch.empty_like(x)
    for j in range(x.shape[1]):
        a = ch.cat([x_val[:,j],ch.ones(len(x_val),1)],1)
        w = ch.linalg.lstsq(a,y_val[:,j]).solution
        out[:,j] = ch.cat([x[:,j],ch.ones(len(x),1)],1)@w
    return out

def out_of_fold(model,graphs,args,path):
    #train prs get vectors from a model trained on the other half of the months, so no vector saw its own label
    ids,vec = vectors(model,graphs["val"]+graphs["test"],args.device)
    _,val_full = vectors(model,graphs["val"],args.device)
    half = [graphs["train"][0::2],graphs["train"][1::2]]
    all_ids,all_vec = [ids],[vec]
    for k in (0,1):
        other,_ = train(half[1-k],graphs["val"],args.seed,args)
        hid,hvec = vectors(other,half[k],args.device)
        _,val_half = vectors(other,graphs["val"],args.device)
        all_ids.append(hid)
        all_vec.append(align(hvec,val_half,val_full))
    ch.save({"pr_id":ch.cat(all_ids),"emb":ch.cat(all_vec)},path)

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=root/"out")
    ap.add_argument("--epochs",type=int,default=150)
    ap.add_argument("--seeds",type=int,default=3)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--hidden",type=int,default=64)
    ap.add_argument("--layers",type=int,default=2)
    ap.add_argument("--dropout",type=float,default=0.2)
    ap.add_argument("--lr",type=float,default=0.003)
    ap.add_argument("--wd",type=float,default=1e-4)
    ap.add_argument("--rho",type=float,default=0.25)
    ap.add_argument("--align-coef",type=float,default=5.0)
    ap.add_argument("--device",default="cuda" if ch.cuda.is_available() else "cpu")
    ap.add_argument("--agent-flag",action="store_true")
    ap.add_argument("--spike",default=None)
    ap.add_argument("--oof",action="store_true")
    args = ap.parse_args()
    ch.set_num_threads(4)
    name = "graphsage"+("_told" if args.agent_flag else "")+("_spike" if args.spike else "")
    profiles = ch.load(args.out/args.spike) if args.spike else None
    graphs = standardise(add_inputs(ch.load(args.out/"graph.pt",weights_only=False),args.agent_flag,profiles))
    scores,rows = [],[]
    for i in range(args.seeds):
        model,epoch = train(graphs["train"],graphs["val"],args.seed+i,args,args.agent_flag)
        res = {k:evaluate(model,graphs[k],args.device) for k in ("val","test")}
        rows.append({"seed":args.seed+i,"epoch":epoch,"val":res["val"][0],"test":res["test"][0]})
        print(f"{name} seed {args.seed+i}: epoch {epoch}, val {res['val'][0]:.4f}, test {res['test'][0]:.4f}",flush=True)
        scores.append(pd.concat([res["val"][1],res["test"][1]]))
        if args.oof:
            out_of_fold(model,graphs,args,args.out/f"emb_oof_{name}.pt")
            return
    mean = pd.concat(scores,axis=1).mean(axis=1)
    save_preds(args.out/f"preds_{name}.parquet",mean.index,mean.values)
    pd.DataFrame(rows).to_csv(args.out/f"seeds_{name}.csv",index=False,float_format="%.4f")

if __name__ == "__main__":
    main()
