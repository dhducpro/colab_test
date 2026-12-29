"""Paper-ready descriptive figures from complete instance means only."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def main(out):
    out=Path(out); target=out/"figures";target.mkdir(exist_ok=True)
    def read(name):
        f=out/name
        return pd.read_csv(f) if f.exists() else pd.DataFrame()
    stats=read("instance_summary.csv");cmp=read("comparisons.csv")
    if stats.empty:return
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        fig.tight_layout()
        for ext in ("pdf","png"):fig.savefig(target/f"{name}.{ext}",dpi=220,bbox_inches="tight")
        plt.close(fig)
    main=stats[stats.group=="main"].copy()
    if not main.empty:
        pivot=main.pivot(index=["case","n"],columns="method",values="mean").dropna()
        if not pivot.empty and "TSR" in pivot:
            ratio=pivot.div(pivot.TSR,axis=0)
            ratio["size"]=["52–55" if n<90 else "103–107" for _,n in ratio.index]
            ax=ratio.groupby("size").mean().plot.bar(rot=0,figsize=(6,3.2))
            ax.set_ylabel("Makespan / TSR");ax.set_xlabel("Number of tasks");ax.axhline(1,color="gray",lw=.8)
            save(ax.figure,"main_normalized")
    ab=stats[stats.group=="ablation"]
    if not ab.empty:
        pv=ab.pivot(index="case",columns="method",values="mean").dropna()
        if not pv.empty and "TSR" in pv:
            ax=pv.div(pv.TSR,axis=0).mean().reindex(["TSR","Joint","Sync","Proposed"]).plot.bar(rot=0,figsize=(5,3))
            ax.set_ylabel("Mean normalized makespan");ax.axhline(1,color="gray",lw=.8);save(ax.figure,"ablation")
    if not cmp.empty:
        for group,baseline,xlabel in (("battery","Sequential","Battery capacity / minimum"),
                                       ("cooperation","TSR","Cooperative task fraction"),
                                       ("scale","TSR","Number of tasks")):
            sub=cmp[(cmp.group==group)&(cmp.baseline==baseline)].copy()
            if sub.empty:continue
            if group=="battery":sub.loc[sub.kind=="base","level"]=1.15
            # Within each parameter level, average per-instance percentage gains.
            summary=sub.groupby("level").gain_pct.agg(["mean","min","max"])
            if summary.empty:continue
            x=summary.index.astype(float); fig,ax=plt.subplots(figsize=(5,3))
            ax.plot(x,summary["mean"],marker="o")
            ax.fill_between(x,summary["min"].to_numpy(),summary["max"].to_numpy(),alpha=.15)
            ax.axhline(0,color="gray",lw=.8);ax.set_xlabel(xlabel);ax.set_ylabel("Makespan gain (%)")
            save(fig,group)
    anyt=read("anytime.csv")
    if not anyt.empty:
        for group,name in (("main","anytime"),("long_budget","anytime_long_budget")):
            sub=anyt[anyt.groups.str.split(";").apply(lambda g: group in g) & anyt.method.isin(["TSR","ALNS","GA","Proposed"])]
            if not sub.empty:
                pivot=sub.pivot_table(index=["case","seed","checkpoint"],columns="method",values="ratio").reindex(columns=["TSR","ALNS","GA","Proposed"]).dropna()
                if not pivot.empty:
                    # Keep the same matched case/seed cohort at all plotted checkpoints.
                    checkpoints=pivot.index.get_level_values("checkpoint").unique()
                    count=pivot.reset_index().groupby(["case","seed"]).checkpoint.nunique()
                    complete=count[count==len(checkpoints)].index
                    pivot=pivot[pivot.index.droplevel("checkpoint").isin(complete)]
                    if not pivot.empty:
                        ax=pivot.groupby("checkpoint").mean().plot(marker="o",figsize=(6,3.2))
                        ax.set_ylabel("Makespan / common initial");ax.set_xlabel("CPU seconds");save(ax.figure,name)
    print("Figures:",target)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);main(p.parse_args().out)
