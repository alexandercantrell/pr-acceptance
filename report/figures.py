import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from common import load,rarely_accepts

RED,BLUE,GREY = "#d62728","#1f77b4","#9c9c9c"
MODELS = [("lightgbm","LightGBM"),("graphsage","GraphSAGE"),("llm","LLM (Qwen2.5-1.5B + LoRA)"),("llm_prefix","LLM + Graph Soft Prompt (ST-KGLP)"),
          ("graphsage_spike","GraphSAGE + LLM Profiles (SPiKE)"),("baseline","Baseline: Repository's Past Rate")]
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],"font.size":13,"axes.spines.top":False,"axes.spines.right":False})

def save(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=200,facecolor="white")
    plt.close(fig)

def fig_models(res,n_all,n_without,path):
    res = res.set_index("model")
    fig,ax = plt.subplots(figsize=(10,4.6))
    for i,(m,label) in enumerate(MODELS):
        r,y = res.loc[m],len(MODELS)-1-i
        for auc,lo,hi,dy,c in [(r.test_auc,r.lo,r.hi,0.14,RED),(r.without_rarely,r.without_lo,r.without_hi,-0.14,BLUE)]:
            ax.plot([lo,hi],[y+dy]*2,color=c,lw=2)
            ax.plot(auc,y+dy,"o",ms=8,color=c)
            ax.text(hi+0.004,y+dy,f"{auc:.3f}",va="center",fontsize=11)
    ax.plot([],[],"o-",color=RED,label=f"All Test PRs ({n_all:,})")
    ax.plot([],[],"o-",color=BLUE,label=f"Without 'Rarely Accepts' Repositories ({n_without:,})")
    ax.set(yticks=range(len(MODELS)),yticklabels=[l for _,l in MODELS][::-1],xlim=(0.66,0.84),xlabel="Test AUC, Jul-Sep 2025 (Dot = Estimate, Line = 95% CI)")
    ax.grid(axis="x",color="#e6e6e6")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=2,frameon=False,fontsize=12)
    save(fig,path)

def fig_ai_expected(ai,lgbm_ai,path):
    ai = ai[ai.who == "ai"].set_index("model").expected
    l = lgbm_ai.set_index("who").loc["ai"]
    rows = [("LightGBM",l.blind,l.told),("GraphSAGE",ai.graphsage,ai.graphsage_told),("LLM",ai.llm,ai.llm_told)]
    fig,ax = plt.subplots(figsize=(10,3.6))
    for i,(label,blind,told) in enumerate(rows):
        y = len(rows)-1-i
        ax.plot([told*100,blind*100],[y,y],color="#d9d9d9",lw=2)
        ax.plot(blind*100,y,"o",ms=10,color=RED)
        ax.plot(told*100,y,"o",ms=10,color=BLUE)
        ax.text(blind*100+0.9,y,f"{blind:.1%}",va="center",fontsize=11)
        ax.text(told*100-0.9,y,f"{told:.1%}",va="center",ha="right",fontsize=11)
    ax.axvline(l.actual*100,color="black",lw=1.5,ls="--")
    ax.text(l.actual*100+0.4,len(rows)-0.45,f"Actually Accepted: {l.actual:.1%}",fontsize=12)
    ax.plot([],[],"o",color=RED,label="Model Not Told Which PRs Are AI-Marked")
    ax.plot([],[],"o",color=BLUE,label="Model Told")
    ax.set(yticks=range(len(rows)),yticklabels=[r[0] for r in rows][::-1],xlim=(15,52),ylim=(-0.5,len(rows)-0.2),
           xlabel=f"Expected Acceptance of AI-Marked Test PRs (%), n = {int(l.n):,}")
    ax.grid(axis="x",color="#e6e6e6")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=2,frameon=False,fontsize=12)
    save(fig,path)

def fig_ai_months(d,path,min_n=15):
    d["month"] = d.ts.dt.strftime("%Y-%m")
    g = d.groupby(["month","agent2"]).y.agg(["size","mean"]).unstack()
    months = list(g.index)
    test = [i for i,m in enumerate(months) if d[d.month == m].split.iloc[0] == "test"]
    ok = [m for m in months if g.loc[m,("size",True)] >= min_n]
    xs = [months.index(m) for m in ok]
    fig,ax = plt.subplots(figsize=(10,4.2))
    ax.axvspan(min(test)-0.5,max(test)+0.5,color="#f2f2f2")
    ax.text(min(test)-0.35,72,"Test Months",fontsize=11,color=GREY)
    ax.plot(range(len(months)),g[("mean",False)]*100,"o-",color=BLUE,lw=2,label="Other PRs")
    ax.plot(xs,g.loc[ok,("mean",True)]*100,"o-",color=RED,lw=2,label="AI-Marked PRs")
    for x,m in zip(xs,ok):
        ax.text(x,g.loc[m,("mean",True)]*100-4.5,f"n={int(g.loc[m,('size',True)])}",ha="center",fontsize=9,color=GREY)
    labels = [pd.Timestamp(m).strftime("%b\n%Y" if m.endswith(("-07","-01")) or i == 0 else "%b") for i,m in enumerate(months)]
    ax.set(xticks=range(len(months)),ylim=(0,78),ylabel="Accepted (%)")
    ax.set_xticklabels(labels,fontsize=10)
    ax.grid(axis="y",color="#e6e6e6")
    ax.legend(loc="lower right",frameon=False,fontsize=12)
    save(fig,path)
    rate,other = g[("mean",True)],g[("mean",False)]
    before,after = [m for m in ok if months.index(m) < min(test)],[months[i] for i in test]
    print(f"Months Check: ai before test {rate[before].min():.1%}-{rate[before].max():.1%}, ai test {rate[after].min():.1%}-{rate[after].max():.1%}, other {other.min():.1%}-{other.max():.1%}")

def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=root/"out")
    args = ap.parse_args()
    d = load(args.out)
    t = d[(d.split == "test") & d.in_random]
    fig_models(pd.read_csv(args.out/"results.csv"),len(t),int((~rarely_accepts(t)).sum()),args.out/"fig_models.png")
    fig_ai_expected(pd.read_csv(args.out/"ai_expected.csv"),pd.read_csv(args.out/"lgbm_ai.csv"),args.out/"fig_ai_expected.png")
    fig_ai_months(d,args.out/"fig_ai_months.png")

if __name__ == "__main__":
    main()
