"""IJCAI final supplementary campaign and paper tables; V5 code/results untouched."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import argparse, json, sys, math
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from collections import defaultdict
from statistics import mean
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"robot_ijcai"))
import experiment as e
from pdpcr.core import Instance
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORIGINAL_MAKE_CASE=e.make_case
METHODS=(*e.BASELINES,"Proposed")
FLEETS=(5,10,15,20)
FLEET_CASES=tuple(e.LONG_CASES)
BUDGET=300.
def make_case(case):
    name, kind, level=case
    if kind!="fleet": return ORIGINAL_MAKE_CASE(case)
    ins,q,theta=ORIGINAL_MAKE_CASE((name,"base",0))
    fleet=int(level)
    return Instance(ins.name,fleet,[fleet]+ins.requirements[1:-1]+[fleet],
                    ins.processing,ins.travel),q,theta
e.make_case=make_case

def extra_plan():
    jobs={}
    for name in FLEET_CASES:
        base,_,_=ORIGINAL_MAKE_CASE((name,"base",0))
        assert base.robots==10
        for fleet in FLEETS:
            if fleet==base.robots: continue  # 10-robot runs are already in V5 main.
            for seed in range(3):
                for method in METHODS:
                    jobs[((name,"fleet",fleet),method,seed,BUDGET)]=["fleet"]
    for name in e.SCALING:
        for n in (200,300):
            for seed in range(3):
                for method in ("ALNS","GA"):
                    jobs[((name,"scale",n),method,seed,BUDGET)]=["scale"]
    return jobs

def sha():
    return e.study.digest([e.signature(),sha256(Path(__file__).read_bytes()).hexdigest()])
def load_row(folder,j,sig):
    path=folder/"jobs"/(e.job_id(j)+".json")
    if not path.is_file(): return None
    row=json.loads(path.read_text())
    h=row.pop("checksum")
    if h!=e.study.digest(row): raise ValueError(f"Checksum failed: {path}")
    return e.validate(row,j,sig)
def load_v5(base,solver):
    jobs=e.plan(300.,3600.,120.,600.,300.)
    sig=e.study.digest([e.signature(),solver])
    expected=dict(signature=sig,exact_solver=solver,jobs=[dict(job=j,groups=g) for j,g in jobs.items()])
    if e.study.digest(json.loads((base/"manifest.json").read_text()))!=e.study.digest(expected):
        raise ValueError("V5 manifest does not match the final benchmark protocol.")
    done={}
    for j in jobs:
        r=load_row(base,j,sig)
        if r is not None: done[j]=r
    return jobs,done
def run_extra(out,workers,smoke=False):
    jobs=extra_plan()
    if smoke:
        jobs={((FLEET_CASES[0],"fleet",m),a,0,3.):["fleet"] for m in (5,20) for a in ("TSR","Proposed")}
        out=out/"smoke"
    out.mkdir(parents=True,exist_ok=True); (out/"jobs").mkdir(exist_ok=True)
    sig=sha(); expected=dict(signature=sig,jobs=[dict(job=j,groups=g) for j,g in jobs.items()])
    done={}
    with e.Lease(out):
        marker=out/"manifest.json"
        if marker.exists():
            if e.study.digest(json.loads(marker.read_text()))!=e.study.digest(expected):
                raise ValueError("Supplementary manifest mismatch; use a new output folder.")
        else: e.atomic(marker,expected)
        for j in jobs:
            r=load_row(out,j,sig)
            if r is not None: done[j]=r
        pending=[j for j in jobs if j not in done]
        print(f"Supplement: {len(done)}/{len(jobs)} validated; {len(pending)} pending; {workers} workers",flush=True)
        if pending:
            with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
                for offset in range(0,len(pending),workers*2):
                    fs={pool.submit(e.one,j,sig):j for j in pending[offset:offset+workers*2]}
                    for future in as_completed(fs):
                        j=fs[future]; row=e.validate(future.result(),j,sig)
                        e.atomic(out/"jobs"/(e.job_id(j)+".json"),dict(row,checksum=e.study.digest(row)))
                        done[j]=row
                        print(f"Supplement {len(done)}/{len(jobs)}: {e.job_id(j)} = {row['final']['makespan']:.3f}",flush=True)
                    e.atomic(out/"progress.json",dict(done=len(done),planned=len(jobs)))
        e.atomic(out/"progress.json",dict(done=len(done),planned=len(jobs)))
    return jobs,done

def lower_bound(ins):
    # Every completing schedule must supply at least the processing robot-time.
    # Also every individual task must run for its processing time.
    return max(sum(r*p for r,p in zip(ins.requirements[1:-1],ins.processing[1:-1]))/ins.robots,
               max(ins.processing[1:-1]))
def events(row):
    return sorted((float(t),float(c)) for t,_,c in (row.get("trace") or []))
def value_at(ev,t):
    v=[c for s,c in ev if s<=t]
    return min(v) if v else None
def auc(ev,start,end,initial):
    if not end>start or initial<=0:return None
    incumbent=value_at(ev,start)
    if incumbent is None:return None
    area=0.; last=start
    for t,c in ev:
        if t<=start:continue
        if t>end:break
        area+=(t-last)*incumbent;last=t;incumbent=min(incumbent,c)
    return (area+(end-last)*incumbent)/((end-start)*initial)
def env_key(row):
    env=row["environment"]
    return tuple(str(env.get(k,"unknown")) for k in ("cpu","python","numpy","platform"))
def frame(rows,path):
    if rows: pd.DataFrame(rows).to_csv(path,index=False)
def main_report(base,out,base_jobs,base_done,extra_jobs,extra_done):
    out.mkdir(parents=True,exist_ok=True); figures=out/"figures";figures.mkdir(exist_ok=True)
    all_jobs={**base_jobs,**extra_jobs}; all_done={**base_done,**extra_done}
    summary=[]; paired=defaultdict(dict); expected=defaultdict(set)
    bound_cache={}
    def groups(j):
        c,m,seed,budget=j
        g=list(all_jobs[j])
        if c[1]=="base" and c[0] in FLEET_CASES and seed<3 and "main" in g:
            g.append("fleet")
        return g
    def group_case(j,g):
        c,m,seed,budget=j
        return (c[0],"fleet",10) if g=="fleet" and c[1]=="base" else c
    for j in all_jobs:
        if j[1]=="MILP":continue
        for g in groups(j):
            c=group_case(j,g)
            expected[g,c].add((j[1],j[2]))
    for j,row in all_done.items():
        case,m,seed,budget=j
        if m=="MILP":continue
        if case not in bound_cache:
            ins,_,_=make_case(case);bound_cache[case]=lower_bound(ins)
        lb=bound_cache[case]; initial=float(row["initial"]["makespan"]); final=float(row["final"]["makespan"])
        if final<lb-1e-5:raise ValueError(f"Lower bound violation {j}")
        for g in groups(j):
            c=group_case(j,g); key=(g,c,seed)
            paired[key][m]=(j,row)
            summary.append(dict(group=g,case=e.cid(c),base=c[0],kind=c[1],level=c[2],
                method=m,seed=seed,robots=row["robots"],tasks=row["n"],budget_s=budget,
                initial=initial,makespan=final,lower_bound=lb,
                bound_gap_pct=100*(final/lb-1) if lb>0 else None,
                gain_from_initial_pct=100*(1-final/initial) if initial>0 else None,
                cpu_s=row["solver_cpu_s"],iterations=row["iterations"],
                waiting=row["final"]["wait"],energy=row["final"]["total_energy"],
                recharges=row["final"]["recharges"],cpu_model=env_key(row)[0]))
    frame(summary,out/"quality_runs.csv")
    audit=[]; auc_rows=[]; checkpoint_rows=[]; targets=[]; matched=[]
    for (g,c,seed),rr in paired.items():
        required={m for m,s in expected[g,c] if s==seed}
        complete=set(rr)==required
        envs={env_key(row) for _,row in rr.values()}
        # Sequential records only CPU model; other fields were not stored in V5.
        # Compare known fields and retain that explicit limitation in the audit.
        known=[{v[k] for v in envs if v[k]!="unknown"} for k in range(4)]
        compatible=all(len(v)<=1 for v in known)
        hashes={row["initial_hash"] for _,row in rr.values()}
        budgets={j[3] for j,row in rr.values()}
        good=complete and compatible and len(hashes)==1 and len(budgets)==1
        audit.append(dict(group=g,case=e.cid(c),seed=seed,complete=complete,matched_environment=compatible,
                          full_environment_metadata=all("unknown" not in v for v in envs),
                          common_initial=len(hashes)==1,matched_budget=len(budgets)==1,
                          eligible=good,cpu_models=";".join(sorted(known[0]))))
        if not good:continue
        for m,(j,r) in rr.items():
            matched.append(dict(group=g,case=e.cid(c),base=c[0],level=c[2],method=m,seed=seed,
               robots=r["robots"],tasks=r["n"],budget_s=j[3],makespan=r["final"]["makespan"],
               cpu_s=r["solver_cpu_s"],waiting=r["final"]["wait"],energy=r["final"]["total_energy"],
               recharges=r["final"]["recharges"],cpu_model=env_key(r)[0]))
        evs={m:events(r) for m,(_,r) in rr.items()}
        if not all(evs.values()):continue
        start=max(ev[0][0] for ev in evs.values()); budget=next(iter(budgets))
        for m,(j,r) in rr.items():
            ev=evs[m]; initial=r["initial"]["makespan"]
            for horizon in (30.,60.,120.,300.,600.):
                if horizon>budget or horizon<=start:continue
                a=auc(ev,start,horizon,initial); v=value_at(ev,horizon)
                if a is None or v is None:continue
                detail=dict(group=g,case=e.cid(c),base=c[0],level=c[2],method=m,seed=seed,
                            robots=r["robots"],tasks=r["n"],budget_s=budget,
                            checkpoint=horizon,common_start_s=start)
                auc_rows.append(dict(**detail,normalized_auc=a))
                checkpoint_rows.append(dict(**detail,makespan=v,normalized_makespan=v/initial))
                for pct in (5,10,20):
                    t=next((t for t,cost in ev if cost<=initial*(1-pct/100)+1e-9),None)
                    targets.append(dict(**detail,target_gain_pct=pct,attained=t is not None and t<=horizon,
                                        time_to_target_s=t if t is not None and t<=horizon else None))
    frame(audit,out/"hardware_audit.csv");frame(matched,out/"matched_quality.csv")
    frame(auc_rows,out/"auc_runs.csv");frame(checkpoint_rows,out/"checkpoint_runs.csv");frame(targets,out/"target_runs.csv")
    def aggregate(rows,cols,metrics,name):
        if not rows:return pd.DataFrame()
        df=pd.DataFrame(rows)
        # Average seeds per instance before aggregating instances.
        casecols=cols+["case"]
        per=df.groupby(casecols,as_index=False,dropna=False)[metrics].mean()
        res=per.groupby(cols,as_index=False,dropna=False).agg({**{k:"mean" for k in metrics},"case":"count"})
        res=res.rename(columns={"case":"instances"});res.to_csv(out/name,index=False);return res
    a=aggregate(auc_rows,["group","method","checkpoint"],["normalized_auc"],"auc_summary.csv")
    cp=aggregate(checkpoint_rows,["group","method","checkpoint"],["normalized_makespan"],"checkpoint_summary.csv")
    ta=aggregate(targets,["group","method","checkpoint","target_gain_pct"],["attained"],"target_coverage.csv")
    mq=pd.DataFrame(matched)
    for group,x in (("fleet","robots"),("scale","tasks")):
        if mq.empty:continue
        sub=mq[mq.group==group]
        if sub.empty:continue
        per=sub.groupby(["case",x,"method"],as_index=False).makespan.mean()
        piv=per.pivot(index=["case",x],columns="method",values="makespan").reindex(columns=METHODS).dropna()
        if piv.empty:continue
        norm=piv.div(piv["TSR"],axis=0)
        result=norm.groupby(level=x).mean();result.to_csv(out/f"{group}_normalized.csv")
        ax=result.plot(marker="o",figsize=(6,3.5));ax.set_ylabel("Makespan / TSR");ax.axhline(1,color="gray",lw=.8)
        ax.figure.tight_layout()
        for ext in ("pdf","png"):ax.figure.savefig(figures/f"{group}.{ext}",dpi=220)
        plt.close(ax.figure)
    for df,col,name in ((a,"normalized_auc","auc"),(cp,"normalized_makespan","checkpoint")):
        if df.empty:continue
        for group in ("main","long_budget","ablation"):
            sub=df[df.group==group]
            if sub.empty:continue
            ax=sub.pivot(index="checkpoint",columns="method",values=col).plot(marker="o",figsize=(6,3.5))
            ax.set_xlabel("CPU seconds");ax.set_ylabel(col.replace("_"," "));ax.figure.tight_layout()
            for ext in ("pdf","png"):ax.figure.savefig(figures/f"{name}_{group}.{ext}",dpi=220)
            plt.close(ax.figure)
    e.atomic(out/"completion.json",dict(v5_validated=len(base_done),v5_planned=len(base_jobs),
             supplementary_validated=len(extra_done),supplementary_planned=len(extra_jobs),
             complete=len(all_done)==len(all_jobs),paired_groups_eligible=sum(x["eligible"] for x in audit),
             paired_groups_total=len(audit),warning="Check hardware_audit; excluded unmatched comparisons; V5 sequential lacks full environment metadata."))
    print("Final tables and figures:",out,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=min(8,os.cpu_count() or 1))
    p.add_argument("--solver",choices=["gurobi","highs"],default="gurobi")
    p.add_argument("--mode",choices=["full","smoke","summary"],default="full")
    a=p.parse_args()
    if not 1<=a.workers<=8:p.error("workers must be 1..8")
    if a.mode=="smoke":run_extra(a.out/"supplement",a.workers,True);return
    base_jobs,base_done=load_v5(a.base,a.solver)
    if a.mode=="full":
        if len(base_done)!=len(base_jobs):raise RuntimeError("Finish the V5 campaign before supplement.")
        jobs,done=run_extra(a.out/"supplement",a.workers)
    else:
        jobs=extra_plan();done={};folder=a.out/"supplement"
        for j in jobs:
            row=load_row(folder,j,sha())
            if row is not None:done[j]=row
    main_report(a.base,a.out,base_jobs,base_done,jobs,done)
if __name__=="__main__":main()
