"""Incumbent-updating utility-space branch-and-bound for heterogeneous QR.

Reuses saved v1 SLSQP allocations as initial feasible incumbents. Unlike the
v2 frozen certification benchmark, every LP primal recovery is considered
for improvement. Convex mode uses the common curvature map for primal
recovery and exact structural test + validated scalar bounds for pruning.
Generic mode substitutes an identity map and interval subdivision.
Numerical primal proposals never certify infeasibility.
"""
from benchmark import (generate, evaluate, feasible, structure, check, Deadline,
                       TARGETS, TYPES, SPREADS, BUDGETS, SEEDS)
from certify import exact_structure, rational_feasible, interval_payoff, q, up, down
from review_certificate import ReviewLP, IdentityMap
import argparse, heapq, itertools, json, math, time, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

VERSION="qr_global_v3"
METHODS=("convex_global","generic_global")

def global_search(I, incumbent, seconds=120., eps=.001, intervals=30,
                  mode="convex_global"):
    start=time.perf_counter();deadline=start+seconds
    if mode not in METHODS or seconds<=0 or not 0<eps<1:raise ValueError("invalid settings")
    # Original v1 generator has individual protection caps 1. This code's
    # exact_structure and MarginLP checks operate on that full [0,1] box.
    x=rational_feasible(incumbent,I); lb=interval_payoff(x,I); initial_lb=lb
    if lb<=0:raise ValueError("positive payoff required")
    f,_,ft=evaluate(x,I)
    pi=I[4];T=len(pi)
    def dot_upper(u):return up(sum(q(v)*q(w) for v,w in zip(pi,u)))
    ok,Uq=exact_structure(I); U=up(Uq)
    upper=np.full(T,U); initial_ub=dot_upper(upper); independent_ub=initial_ub
    heap=[];ids=itertools.count(); cache={}; closed=lb; active=0.
    nodes=0; candidates=0; improvements=0; probes=0; probe_pruned=0
    map_kind="identity";oracle=None
    def threshold():return down(q(lb)/(1-q(eps)))
    def result(ub,status=None):
        ub=max(lb,ub)
        certified=q(lb)>=(1-q(eps))*q(ub)
        if status is None:status="certified" if certified else "time_limit" if heap or active else "unresolved"
        return dict(status=status,eligible=ok,initial_lb=initial_lb,lb=lb,ub=ub,
                    initial_ub=initial_ub,independent_ub=independent_ub,
                    gap_pct=100*(ub-lb)/ub,initial_incumbent_gap_pct=100*(ub-initial_lb)/ub,
                    gain_pct=100*(lb-initial_lb)/initial_lb,
                    seconds=time.perf_counter()-start,allocation=x.tolist(),
                    candidates=candidates,improvements=improvements,nodes=nodes,
                    probes=probes,probe_pruned=probe_pruned,map_kind=map_kind,
                    calls=0 if oracle is None else oracle.calls,
                    validated=0 if oracle is None else oracle.validated,
                    rejected=0 if oracle is None else oracle.rejected)
    if mode=="convex_global" and not ok:
        return result(initial_ub,"outside_class")
    try:
        check(deadline)
        maps=[IdentityMap() for _ in x]
        if mode=="convex_global":
            # The map is only a primal proposal mechanism in finite precision.
            # The independent exact check above, not its floating-point
            # approximation, justifies derivative-sign bracketing.
            try:
                recovered,_,stats=structure(I)
                if recovered is not None:
                    maps=recovered;map_kind="general" if stats["variable_targets"] else "constant"
                else:map_kind="identity_fallback"
            except (ValueError,FloatingPointError,OverflowError):
                map_kind="identity_fallback"
        check(deadline)
        oracle=ReviewLP(I,maps,intervals,"convex" if mode=="convex_global" else "generic")
        def consider(cand):
            nonlocal x,lb,f,ft,candidates,improvements
            if cand is None:return
            candidates+=1
            if not np.all(np.isfinite(cand)):return
            if evaluate(cand,I)[0]<=lb+1e-12:return
            # Downward repair and exact rational resource feasibility check.
            cand=rational_feasible(feasible(cand,I),I)
            newlb=interval_payoff(cand,I)
            if newlb>lb:
                x=cand;lb=newlb;f,_,ft=evaluate(x,I);improvements+=1
        def ask(theta):
            # Cache only a proved exclusion or inconclusive status, not an
            # assertion that a numerical candidate exactly attains the level.
            key=tuple(theta)
            if key in cache:return cache[key]
            cand,no=oracle.solve(theta,deadline)
            consider(cand)
            cache[key]=no
            return no
        def push(l,u):
            nonlocal closed
            ub=dot_upper(u)
            if ub<=threshold():closed=max(closed,ub)
            else:heapq.heappush(heap,(-ub,next(ids),l,u))
        # Independent type upper bounds: every update is validated, even at
        # timeout. LP candidates generated here may already improve the LB.
        for t in range(T):
            l=float(ft[t]);h=upper[t]
            for _ in range(8):
                check(deadline)
                if h<=l:break
                mid=(l+h)/2
                theta=np.zeros(T);theta[t]=mid
                if ask(theta): h=mid;upper[t]=h
                else:l=max(l,mid,float(ft[t])) # search heuristic only
        independent_ub=dot_upper(upper)
        push(np.zeros(T),upper)
    except Deadline:
        return result(dot_upper(upper),"time_limit")
    try:
        while heap:
            check(deadline)
            neg,_,l,u=heapq.heappop(heap);active=-neg
            if active<=threshold():
                closed=max(closed,active);active=0.;continue
            nodes+=1
            j=int(np.argmax(pi*(u-l)));mid=(l[j]+u[j])/2
            # If the incumbent approximately dominates the lower corner,
            # querying it is uninformative. Instead probe the upper child's
            # lower corner, which is strictly more ambitious in coordinate j.
            # Numerical dominance never causes pruning by itself.
            dominated=bool(np.all(ft>=l))
            if not dominated and ask(l):
                active=0.;continue
            if active<=threshold():
                closed=max(closed,active);active=0.;continue
            if mid<=l[j] or mid>=u[j]:
                closed=max(closed,active);active=0.;continue
            u1=u.copy();u1[j]=mid;l2=l.copy();l2[j]=mid
            upper_excluded=False
            if dominated:
                probes+=1
                upper_excluded=ask(l2)
                probe_pruned+=int(upper_excluded)
            # If timeout interrupts the probe, active still covers the parent.
            push(l,u1)
            if not upper_excluded:push(l2,u)
            active=0.
    except Deadline:pass
    return result(max([lb,closed,active]+[-v[0] for v in heap]))

def run_one(task):
    source,out,sec,eps,mode=task
    r=json.loads(Path(source).read_text());name=r["instance"]
    target=Path(out)/"runs"/f"{name}__{mode}.json"
    row={k:r[k] for k in ("instance","m","T","spread","budget","seed")}
    row["method"]=mode
    try:
        if r.get("value") is None or not r.get("allocation"):raise ValueError("missing saved incumbent")
        I=generate(r["m"],r["T"],r["spread"],r["budget"],r["seed"])
        x=np.asarray(r["allocation"],float)
        if x.shape!=(r["m"],) or not np.all(np.isfinite(x)):raise ValueError("invalid allocation")
        val=evaluate(x,I)[0]
        if not math.isclose(val,float(r["value"]),rel_tol=1e-8,abs_tol=1e-10):
            raise ValueError("saved value and regenerated instance disagree")
        cpu=time.process_time()
        ans=global_search(I,x,sec,eps,mode=mode)
        row.update(ans,cpu_s=time.process_time()-cpu,slsqp_value=val)
        row["certified_0p1"]=bool(q(ans["lb"])*1000>=999*q(ans["ub"]))
        row["certified_1"]=bool(q(ans["lb"])*100>=99*q(ans["ub"]))
        if not ans["initial_lb"]<=ans["lb"]<=ans["ub"]:
            raise ArithmeticError("inconsistent bounds")
    except Exception as e:row.update(status="error",error=repr(e),traceback=traceback.format_exc())
    tmp=target.with_suffix(".tmp");tmp.write_text(json.dumps(row,allow_nan=False));tmp.replace(target)
    return name,mode,row["status"]

def summary(out):
    rows=[json.loads(p.read_text()) for p in sorted((out/"runs").glob("*.json"))]
    if not rows:return
    df=pd.DataFrame(rows);df.to_csv(out/"global_results.csv",index=False)
    df.groupby(["method","status"],dropna=False).size().rename("n").reset_index().to_csv(out/"status_counts.csv",index=False)
    good=df[df.status!="error"].copy()
    if good.empty:return
    good["improved"]=good.improvements>0
    good.groupby(["method","eligible","m","T","spread"],dropna=False).agg(
        n=("instance","size"),improved=("improved","sum"),mean_gain_pct=("gain_pct","mean"),
        max_gain_pct=("gain_pct","max"),certified_0p1=("certified_0p1","sum"),
        certified_1=("certified_1","sum"),mean_gap=("gap_pct","mean"),
        mean_seconds=("seconds","mean"),mean_cpu=("cpu_s","mean")).reset_index().to_csv(out/"summary.csv",index=False)
    c=good[(good.method=="convex_global")&(good.eligible==True)]
    g=good[(good.method=="generic_global")&(good.eligible==True)]
    keys=["instance","m","T","spread","budget","seed"]
    matched=c.merge(g,on=keys,suffixes=("_convex","_generic"))
    matched.to_csv(out/"matched.csv",index=False)
    if not matched.empty:
        matched.groupby(["m","T","spread"]).agg(n=("instance","size"),
            convex_certified=("certified_0p1_convex","sum"),generic_certified=("certified_0p1_generic","sum"),
            convex_gain=("gain_pct_convex","mean"),generic_gain=("gain_pct_generic","mean"),
            convex_gap=("gap_pct_convex","mean"),generic_gap=("gap_pct_generic","mean"),
            convex_seconds=("seconds_convex","mean"),generic_seconds=("seconds_generic","mean")).reset_index().to_csv(out/"matched_summary.csv",index=False)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",required=True);ap.add_argument("--output",required=True)
    ap.add_argument("--seconds",type=float,default=120.);ap.add_argument("--eps",type=float,default=.001)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    args=ap.parse_args()
    if args.seconds<=0 or not 0<args.eps<1 or args.workers<1:raise SystemExit("Invalid parameters")
    src=Path(args.source);out=Path(args.output);(out/"runs").mkdir(parents=True,exist_ok=True)
    cfg=json.loads((src/"config.json").read_text())
    if cfg.get("version")!="qr_full_v1":raise SystemExit("Expected QR benchmark v1")
    expected={f"m{m}_t{t}_s{s:.2f}_{b}_seed{k}__SLSQP.json" for m,t,s,b,k in itertools.product(TARGETS,TYPES,SPREADS,BUDGETS,SEEDS)}
    files={p.name:p for p in (src/"runs").glob("*__SLSQP.json")}
    if set(files)!=expected:raise SystemExit(f"Expected all 360 v1 SLSQP records; missing {len(expected-set(files))}; extra {len(set(files)-expected)}")
    settings=json.dumps(dict(source=str(src.resolve()),version=VERSION,seconds=args.seconds,eps=args.eps,methods=sorted(set(args.methods))),sort_keys=True,indent=2)
    config=out/"config.json"
    if config.exists() and config.read_text()!=settings:raise SystemExit("Use a new output folder for changed settings")
    config.write_text(settings)
    fs=sorted(files.values());np.random.default_rng(2027).shuffle(fs)
    tasks=[]
    for p in fs:
        name=p.name.removesuffix("__SLSQP.json")
        for mode in args.methods:
            if not (out/"runs"/f"{name}__{mode}.json").exists():tasks.append((str(p),str(out),args.seconds,args.eps,mode))
    total=len(fs)*len(args.methods)
    print(f"Remaining {len(tasks)} of {total} method-instance records. Reusing v1 SLSQP.",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(run_one,z) for z in tasks]),1):
            print(f"[{i}/{len(tasks)}] {f.result()}",flush=True)
            if i%10==0:summary(out)
    summary(out)
    print("Global benchmark complete. Inspect output status and matched results.",flush=True)

if __name__=="__main__":main()
