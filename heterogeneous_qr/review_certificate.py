"""Frozen-incumbent RQ3 benchmark: common LP dual proposals, two scalar bounding oracles.
The convex oracle uses exact structural checks; the generic oracle uses only
outward interval enclosures and derivative signs on individual intervals.
Both return valid upper bounds at timeout, conditional on interval arithmetic.
"""
from certify import MarginLP, exact_structure, rational_feasible, interval_payoff, q, up, down
from benchmark import generate, evaluate, check, Deadline, TARGETS, TYPES, SPREADS, BUDGETS, SEEDS
import time, heapq, itertools, argparse, json, math, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from mpmath import iv

class IdentityMap:
    def forward(self,x):return x
    def inverse(self,x):return x,1.

class ReviewLP(MarginLP):
    def __init__(self,I,maps,intervals,mode):
        super().__init__(I,maps,intervals);self.mode=mode
    def validate(self,theta,lm,mu,deadline):
        if self.mode=="convex":return super().validate(theta,lm,mu,deadline)
        # Generic branch-and-bound on each scalar term; no global monotonicity.
        # A strictly signed derivative on an interval certifies an endpoint maximum.
        # Otherwise use an interval enclosure. Unresolved subintervals remain in heap.
        it=[iv.mpf(float(v)) for v in theta];il=[iv.mpf(float(v)) for v in lm];im=[iv.mpf(float(v)) for v in mu]
        total=sum((l*b for l,b in zip(il,self.iB)),iv.mpf(0))
        for j in range(self.m):
            check(deadline)
            cj=sum((il[k]*self.iA[k][j] for k in range(self.K)),iv.mpf(0))
            def g(y,derivative=False):
                result=-cj if derivative else -cj*y
                for t in range(self.T):
                    v=self.ia[j]*y+self.ib[j]-it[t]
                    w=iv.exp(self.ir[j][t]-self.id[j][t]*y)/self.iscale[t]
                    result+=im[t]*w*(self.ia[j]-self.id[j][t]*v if derivative else v)
                return result
            def bound(L,R):
                I=iv.mpf([L,R]);d=g(I,True)
                if d.a>=0:return up(g(iv.mpf(R)).b)
                if d.b<=0:return up(g(iv.mpf(L)).b)
                return up(g(I).b)
            lo=max(down(g(iv.mpf(y)).a) for y in (0.,.5,1.))
            heap=[(-bound(0.,1.),0.,1.)]
            for _ in range(64):
                check(deadline)
                upper=-heap[0][0]
                if upper-lo<=1e-8:break
                _,L,R=heapq.heappop(heap);mid=(L+R)/2
                if mid<=L or mid>=R:
                    heapq.heappush(heap,(-bound(L,R),L,R));break
                lo=max(lo,down(g(iv.mpf(mid)).a))
                for a,b in ((L,mid),(mid,R)):
                    heapq.heappush(heap,(-bound(a,b),a,b))
            total+=iv.mpf(float(-heap[0][0]))
        return bool(total.b<0)

def certify_review(I,incumbent,seconds=120.,eps=.001,intervals=30,mode="convex"):
    start=time.perf_counter();deadline=start+seconds
    x=rational_feasible(incumbent,I);lb=interval_payoff(x,I)
    ok,Uq=exact_structure(I);U=up(Uq);pi=I[4];T=len(pi)
    def dot_upper(y):return up(sum(q(v)*q(w) for v,w in zip(pi,y)))
    initial_ub=dot_upper(np.full(T,U))
    if mode=="convex" and not ok:return dict(status="outside_class",eligible=False,independent_ub=initial_ub,lb=lb,ub=initial_ub,gap_pct=100*(initial_ub-lb)/initial_ub,seconds=time.perf_counter()-start,calls=0,validated=0,rejected=0,nodes=0)
    # Neither mode changes the frozen SLSQP incumbent. The LP weights propose
    # multipliers only; no numerical inverse map is required for the bound.
    maps=[IdentityMap() for _ in range(len(I[0]))]
    oracle=ReviewLP(I,maps,intervals,mode);ids=itertools.count();heap=[];cache={};closed=lb;active=0.;nodes=0
    independent_ub=initial_ub
    def push(l,u):
        nonlocal closed
        ub=dot_upper(u)
        # Conservative threshold: downward rounding of LB/(1-eps).
        target=down(q(lb)/(1-q(eps)))
        if ub<=target:closed=max(closed,ub)
        else:heapq.heappush(heap,(-ub,next(ids),l,u))
    # Tighten each individual maximum with validated infeasibility certificates.
    # If a deadline interrupts, retain the previous valid global bound.
    upper=np.full(T,U)
    try:
        for t in range(T):
            l=float(evaluate(x,I)[2][t]);h=upper[t]
            for _ in range(8):
                check(deadline);mid=(l+h)/2
                theta=np.zeros(T);theta[t]=mid
                cand,no=oracle.solve(theta,deadline)
                if no:h=mid
                else:l=mid # search choice only, not a certified lower bound
                upper[t]=h
        independent_ub=dot_upper(upper)
        push(np.zeros(T),upper)
    except Deadline:
        ub=max(lb,dot_upper(upper))
        return dict(status="time_limit",eligible=ok,independent_ub=ub,lb=lb,ub=ub,gap_pct=100*(ub-lb)/ub,seconds=time.perf_counter()-start,calls=oracle.calls,validated=oracle.validated,rejected=oracle.rejected,nodes=nodes)
    try:
        while heap:
            check(deadline)
            neg,_,l,u=heapq.heappop(heap);active=-neg
            if active<=down(q(lb)/(1-q(eps))):
                closed=max(closed,active);active=0.;continue
            key=tuple(l);nodes+=1
            # Feasible lower corners need no optimization; they do not justify pruning.
            if np.all(evaluate(x,I)[2]>=l):no=False
            elif key in cache:no=cache[key]
            else:
                cand,no=oracle.solve(l,deadline);cache[key]=no
            if no:active=0.;continue
            j=int(np.argmax(pi*(u-l)));mid=(l[j]+u[j])/2
            if mid<=l[j] or mid>=u[j]:closed=max(closed,active);active=0.;continue
            u1=u.copy();u1[j]=mid;l2=l.copy();l2[j]=mid
            push(l,u1);push(l2,u);active=0.
    except Deadline:pass
    ub=max([lb,closed,active]+[-v[0] for v in heap])
    gap=100*(ub-lb)/ub
    certified=q(lb)>=(1-q(eps))*q(ub)
    return dict(eligible=ok,independent_ub=independent_ub,status="certified" if certified else "time_limit" if heap or active else "unresolved",lb=lb,ub=ub,gap_pct=gap,seconds=time.perf_counter()-start,calls=oracle.calls,validated=oracle.validated,rejected=oracle.rejected,nodes=nodes)


def run_one(task):
    source,out,sec,eps,mode=task
    r=json.loads(Path(source).read_text());name=r["instance"]
    target=Path(out)/"runs"/f"{name}__{mode}.json"
    base={k:r[k] for k in ("instance","m","T","spread","budget","seed")}
    row=dict(**base,method=mode)
    try:
        if r.get("value") is None or not r.get("allocation"):raise ValueError("missing saved incumbent")
        I=generate(r["m"],r["T"],r["spread"],r["budget"],r["seed"])
        x=np.array(r["allocation"],dtype=float)
        if x.shape!=(r["m"],) or not np.all(np.isfinite(x)):raise ValueError("invalid allocation")
        raw=evaluate(x,I)[0]
        if not math.isclose(raw,float(r["value"]),rel_tol=1e-8,abs_tol=1e-10):raise ValueError("saved value and regenerated instance disagree")
        cpu0=time.process_time()
        ans=certify_review(I,x,sec,eps,mode=mode)
        row.update(ans,cpu_s=time.process_time()-cpu0,slsqp_value=raw)
        row["certified_0p1"]=bool(q(ans["lb"])*1000>=999*q(ans["ub"]))
        row["certified_1"]=bool(q(ans["lb"])*100>=99*q(ans["ub"]))
        row["independent_gap_pct"]=100*(ans["independent_ub"]-ans["lb"])/ans["independent_ub"]
        if ans["ub"]<ans["lb"]:raise ArithmeticError("upper bound below lower bound")
    except Exception as e:
        row.update(status="error",error=repr(e),traceback=traceback.format_exc())
    tmp=target.with_suffix(".tmp");tmp.write_text(json.dumps(row,allow_nan=False));tmp.replace(target)
    return name,mode,row["status"]

def summary(out):
    rows=[json.loads(p.read_text()) for p in (out/"runs").glob("*.json")]
    if not rows:return
    df=pd.DataFrame(rows);df.to_csv(out/"certificates.csv",index=False)
    df.groupby(["method","status"],dropna=False).size().rename("n").reset_index().to_csv(out/"status_counts.csv",index=False)
    good=df[df.status!="error"].copy()
    if good.empty:return
    good.groupby(["method","eligible","m","T","spread"],dropna=False).agg(n=("instance","size"),certified_0p1=("certified_0p1","sum"),certified_1=("certified_1","sum"),mean_gap=("gap_pct","mean"),median_gap=("gap_pct","median"),max_gap=("gap_pct","max"),mean_independent_gap=("independent_gap_pct","mean"),mean_time=("seconds","mean"),mean_cpu=("cpu_s","mean")).reset_index().to_csv(out/"summary.csv",index=False)
    c=good[(good.method=="convex")&(good.eligible==True)]
    g=good[(good.method=="generic")&(good.eligible==True)]
    matched=c.merge(g,on=["instance","m","T","spread","budget","seed"],suffixes=("_convex","_generic"))
    matched.to_csv(out/"matched.csv",index=False)
    if not matched.empty:
        matched.groupby(["m","T","spread"]).agg(n=("instance","size"),convex_certified_0p1=("certified_0p1_convex","sum"),generic_certified_0p1=("certified_0p1_generic","sum"),convex_gap=("gap_pct_convex","mean"),generic_gap=("gap_pct_generic","mean"),convex_seconds=("seconds_convex","mean"),generic_seconds=("seconds_generic","mean")).reset_index().to_csv(out/"matched_summary.csv",index=False)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--source",required=True);ap.add_argument("--output",required=True)
    ap.add_argument("--seconds",type=float,default=120.);ap.add_argument("--eps",type=float,default=.001);ap.add_argument("--workers",type=int,default=4)
    args=ap.parse_args();src=Path(args.source);out=Path(args.output);(out/"runs").mkdir(parents=True,exist_ok=True)
    if args.seconds<=0 or not 0<args.eps<1 or args.workers<1:raise SystemExit("Invalid parameters")
    cfg=json.loads((src/"config.json").read_text())
    if cfg.get("version")!="qr_full_v1":raise SystemExit("Expected QR benchmark v1")
    expected={f"m{m}_t{t}_s{s:.2f}_{b}_seed{k}__SLSQP.json" for m,t,s,b,k in itertools.product(TARGETS,TYPES,SPREADS,BUDGETS,SEEDS)}
    files={p.name:p for p in (src/"runs").glob("*__SLSQP.json")}
    if set(files)!=expected:raise SystemExit(f"Expected all 360 v1 SLSQP records. Missing {len(expected-set(files))}; extra {len(set(files)-expected)}")
    settings=json.dumps(dict(source=str(src.resolve()),version="qr_review_v2",seconds=args.seconds,eps=args.eps),sort_keys=True,indent=2)
    config=out/"config.json"
    if config.exists() and config.read_text()!=settings:raise SystemExit("Use a new output folder for changed settings")
    config.write_text(settings)
    tasks=[]
    # Interleave methods and deterministic shuffled instances to avoid ordering bias.
    fs=sorted(files.values()); np.random.default_rng(2027).shuffle(fs)
    for p in fs:
        name=p.name.removesuffix("__SLSQP.json")
        for mode in ("convex","generic"):
            target=out/"runs"/f"{name}__{mode}.json"
            if not target.exists():tasks.append((str(p),str(out),args.seconds,args.eps,mode))
    print(f"Remaining {len(tasks)} of 720 method-instance records. SLSQP is not rerun.",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(run_one,z) for z in tasks]),1):
            print(f"[{i}/{len(tasks)}] {f.result()}",flush=True)
            if i%10==0:summary(out)
    summary(out)
    print("Review benchmark complete. Inspect errors and matched_summary.csv.",flush=True)

if __name__=="__main__":main()
