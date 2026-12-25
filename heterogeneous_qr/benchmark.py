"""Full heterogeneous QR benchmark. Python 3.10+, NumPy/SciPy/pandas.
Reference: Pham et al., IJCAI 2026, DOI 10.24963/ijcai.2026/392, Sec. 6.
This is an independently generated extension, not an exact reproduction.
"""
import os
# Avoid multiplying BLAS threads by process workers.
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse, heapq, itertools, json, math, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, linprog
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.sparse import csr_matrix, eye, kron, vstack
import pandas as pd

METHODS=("SLSQP","HOM-SLSQP","DIRECT-CONVEX","LP-GRID")
TARGETS=(20,50,100,200); TYPES=(2,3,4); SPREADS=(0.,.35,.85)
BUDGETS=("tight","loose"); SEEDS=range(5)
VERSION="qr_full_v1"
class Deadline(Exception): pass

def check(deadline):
    if time.perf_counter()>=deadline: raise Deadline()

def generate(m,T,spread,budget,seed):
    # Same primitive draws for all spread/budget variants of a seed.
    rng=np.random.default_rng(np.random.SeedSequence([2027,m,T,seed]))
    b=rng.uniform(1,400,m)/1000; a=rng.uniform(600,1000,m)/1000-b
    r=rng.uniform(-5,5,(m,T))
    # QR sensitivity range and mixture weights are our explicit experimental choices.
    d0=rng.uniform(.5,2,m); noise=rng.uniform(-1,1,(m,T))
    d=d0[:,None]*np.exp(spread*noise)
    pi=rng.dirichlet(np.ones(T)*2)
    K=5; A=np.zeros((K,m))
    for k in range(K): A[k,rng.choice(m,m//2,replace=False)]=1
    z=rng.uniform(size=K)
    B=m*(.2+.15*z if budget=="tight" else .35+.15*z)
    return a,b,r,d,pi,A,B

def evaluate(x,I,d=None):
    a,b,r,orig,pi,A,B=I
    if d is None:d=orig
    w=np.exp(r-d*x[:,None]); q=w/w.sum(axis=0)
    pay=a*x+b
    F=(q*pay[:,None]).sum(axis=0)
    g=(q*(a[:,None]-d*(pay[:,None]-F))*pi).sum(axis=1)
    return float(F@pi),g,F

def feasible(x,I):
    A,B=I[-2:]; x=np.clip(x,0,1); use=A@x
    return x*min(1.,float(np.min(np.divide(B,use,out=np.full_like(B,np.inf),where=use>0))))

def local(I,d,deadline,seed,starts=20):
    m=len(I[0]); A,B=I[-2:]; rng=np.random.default_rng(seed)
    best=feasible(np.full(m,.5),I)
    bf=evaluate(best,I,d)[0]; completed=0; status="done"
    for k in range(starts):
        try:
            check(deadline)
            x0=best.copy() if k==0 else feasible(rng.uniform(0,1,m),I)
            def cb(x):
                nonlocal best,bf
                if np.min(x)>=-1e-8 and np.max(x)<=1+1e-8 and np.max(A@x-B)<=1e-7:
                    x=feasible(x,I); v=evaluate(x,I,d)[0]
                    if v>bf:bf=v;best=x.copy()
                check(deadline)
            sol=minimize(lambda x:-evaluate(x,I,d)[0],x0,jac=lambda x:-evaluate(x,I,d)[1],
                         method="SLSQP",bounds=[(0,1)]*m,
                         constraints=[{"type":"ineq","fun":lambda x:B-A@x,"jac":lambda x:-A}],
                         callback=cb, options={"maxiter":400,"ftol":1e-10})
            cb(sol.x); completed+=1
        except Deadline: status="time_limit";break
    return best,{"status":status,"starts_completed":completed}

def bounds_at(a,b,p,U,y):
    v=np.r_[a*y+b-np.full(len(p),U),np.full(len(p),a*y+b)]
    pp=np.tile(p,2); L=a-pp*v; R=pp*L+a*pp
    ratio=np.divide(R,L,out=np.zeros_like(R),where=abs(L)>1e-12)
    lo=max(p.min(),float(np.max(np.where(L< -1e-12,ratio,-np.inf))))
    hi=min(p.max(),float(np.min(np.where(L>1e-12,ratio,np.inf))))
    return lo,hi

def structural_coordinate(a,b,p,U):
    # Exact criterion up to floating-point arithmetic: compare all lower/upper
    # bounds over sign intervals, testing extrema of cross-multiplied quadratics.
    lo0,hi0=bounds_at(a,b,p,U,0);lo1,hi1=bounds_at(a,b,p,U,1)
    lo=max(lo0,lo1);hi=min(hi0,hi1)
    minimum=lo<=p.min()+1e-10 and hi>=p.min()-1e-10
    if lo<=hi+1e-10:return "constant",float((lo+hi)/2),minimum
    pp=np.tile(p,2); v0=np.r_[np.full(len(p),b-U),np.full(len(p),b)]
    L0=a-pp*v0; L1=-pp*a
    R0=pp*L0+a*pp; R1=pp*L1
    # Constants represented as signed denominators so cross-product direction is uniform.
    l0=np.r_[L0,-1.,1.];l1=np.r_[L1,0.,0.]
    r0=np.r_[R0,-p.min(),p.max()];r1=np.r_[R1,0.,0.]
    roots=-L0/L1; cuts=np.sort(np.unique(np.r_[0.,roots[(roots>0)&(roots<1)],1.]))
    for y in cuts:
        low,high=bounds_at(a,b,p,U,y)
        if low>high+1e-9:return "fail",None,minimum
    for left,right in zip(cuts[:-1],cuts[1:]):
        mid=(left+right)/2
        neg=np.where(l0+l1*mid<0)[0];pos=np.where(l0+l1*mid>0)[0]
        i=neg[:,None];j=pos[None,:]
        q0=r0[i]*l0[j]-r0[j]*l0[i]
        q1=r0[i]*l1[j]+r1[i]*l0[j]-r0[j]*l1[i]-r1[j]*l0[i]
        q2=r1[i]*l1[j]-r1[j]*l1[i]
        vv=np.clip(np.divide(-q1,2*q2,out=np.full_like(q1,left),where=q2>0),left,right)
        f=lambda y:q0+q1*y+q2*y*y
        if min(float(f(left).min()),float(f(right).min()),float(f(vv).min()))< -1e-10:
            return "fail",None,minimum
    return "variable",None,minimum

class Map:
    """Analytic exponential or numerically integrated general map."""
    def __init__(self,a,b,p,U,kind,k):
        self.kind=kind;self.k=k
        if kind=="constant":
            self.upper=-np.expm1(-k)/k
        else:
            y=np.linspace(0,1,4097)
            v=np.vstack([np.broadcast_to(a*y+b-U,(len(p),len(y))),np.broadcast_to(a*y+b,(len(p),len(y)))])
            pp=np.tile(p,2)[:,None]; L=a-pp*v; R=pp*L+a*pp
            ratio=np.divide(R,L,out=np.zeros_like(R),where=abs(L)>1e-12)
            lo=np.maximum(p.min(),np.max(np.where(L< -1e-12,ratio,-np.inf),axis=0))
            hi=np.minimum(p.max(),np.min(np.where(L>1e-12,ratio,np.inf),axis=0))
            if np.max(lo-hi)>1e-7:raise ValueError("Numerically inconsistent curvature interval")
            curv=(lo+hi)/2
            phi=cumulative_trapezoid(np.exp(-cumulative_trapezoid(curv,y,initial=0)),y,initial=0)
            self.forward_i=PchipInterpolator(y,phi)
            self.inverse_i=PchipInterpolator(phi,y);self.deriv_i=self.inverse_i.derivative()
            self.upper=float(phi[-1])
    def forward(self,x):
        return -np.expm1(-self.k*x)/self.k if self.kind=="constant" else self.forward_i(x)
    def inverse(self,z):
        z=np.clip(z,0,self.upper)
        if self.kind=="constant":return -np.log1p(-self.k*z)/self.k,1/(1-self.k*z)
        return self.inverse_i(z),self.deriv_i(z)

def structure(I):
    a,b,r,d,pi,A,B=I; U=float(max(a+b)); start=time.perf_counter()
    desc=[structural_coordinate(a[j],b[j],d[j],U) for j in range(len(a))]
    kinds=[x[0] for x in desc]; stats={"structural_min_exp":all(x[2] for x in desc),
        "structural_constant":all(k=="constant" for k in kinds),"structural_general":all(k!="fail" for k in kinds),
        "variable_targets":kinds.count("variable"),"failed_targets":kinds.count("fail")}
    maps=[Map(a[j],b[j],d[j],U,k,curv) for j,(k,curv,_) in enumerate(desc)] if stats["structural_general"] else None
    stats["structural_seconds"]=time.perf_counter()-start
    return maps,U,stats

class Oracle:
    def __init__(self,I,maps,deadline,method,grid_intervals):
        self.I=I; self.maps=maps;self.deadline=deadline;self.method=method
        self.a,self.b,self.r,self.d,self.pi,self.A,self.B=I
        self.m,self.T=self.r.shape;self.calls=0;self.unknown=0
        self.upper=np.array([f.upper for f in maps])
        self.k=np.array([f.k if f.kind=="constant" else 1. for f in maps])
        self.const=np.array([f.kind=="constant" for f in maps]);self.variable=np.where(~self.const)[0]
        self.warm=self.forward(feasible(np.full(self.m,.5),I))
        self.scale=np.exp(self.r).sum(axis=0)
        if method=="LP-GRID":
            self.pts=np.linspace(0,1,grid_intervals+1); n=len(self.pts)
            self.n=n; self.gridphi=np.array([f.forward(self.pts) for f in maps])
            self.w=np.exp(self.r[:,:,None]-self.d[:,:,None]*self.pts)/self.scale[None,:,None]
            self.pay=self.a[:,None]*self.pts+self.b[:,None]
            self.eq=kron(eye(self.m),np.ones((1,n)),format="csr")
            self.res=csr_matrix((self.A[:,:,None]*self.pts[None,None,:]).reshape(len(self.B),-1))
    def forward(self,x):
        z=-np.expm1(-self.k*x)/self.k
        for j in self.variable:z[j]=self.maps[j].forward(x[j])
        return z
    def inverse(self,z):
        z=np.clip(z,0,self.upper);arg=np.clip(1-self.k*z,1e-15,None)
        x=-np.log(arg)/self.k; dx=1/arg
        for j in self.variable:x[j],dx[j]=self.maps[j].inverse(z[j])
        return np.clip(x,0,1),dx
    def __call__(self,theta):
        check(self.deadline);self.calls+=1
        if self.method=="LP-GRID":
            h=self.w*(self.pay[:,None,:]-theta[None,:,None])
            mat=vstack([self.res,csr_matrix(-h.transpose(1,0,2).reshape(self.T,-1))],format="csr")
            rem=max(.001,self.deadline-time.perf_counter())
            sol=linprog(np.zeros(self.m*self.n),A_ub=mat,b_ub=np.r_[self.B,np.zeros(self.T)],
                        A_eq=self.eq,b_eq=np.ones(self.m),bounds=(0,None),method="highs",options={"time_limit":rem})
            if sol.status==1:raise Deadline()
            if sol.status==2:return "infeasible",None # grid-restricted oracle only
            if not sol.success:self.unknown+=1;return "unknown",None
            z=np.sum(sol.x.reshape(self.m,self.n)*self.gridphi,axis=1)
            x=feasible(self.inverse(z)[0],self.I)
        else:
            def data(z):
                x,dx=self.inverse(z)
                w=np.exp(self.r-self.d*x[:,None])/self.scale
                v=self.a[:,None]*x[:,None]+self.b[:,None]-theta
                h=(w*v).sum(axis=0); J=(w*(self.a[:,None]-self.d*v)*dx[:,None]).T
                return x,dx,h,J
            def con(v):
                x,dx,h,J=data(v[:-1])
                return np.r_[(self.B-self.A@x)/self.B,h-v[-1]]
            def jac(v):
                x,dx,h,J=data(v[:-1])
                return np.vstack([np.column_stack([-self.A*dx[None,:]/self.B[:,None],np.zeros(len(self.B))]),
                                  np.column_stack([J,-np.ones(self.T)])])
            def run(z):
                h=data(z)[2]
                return minimize(lambda v:-v[-1],np.r_[z,h.min()],jac=lambda v:np.r_[np.zeros(self.m),-1.],
                                method="SLSQP",bounds=[(0,float(u)) for u in self.upper]+[(None,None)],
                                constraints=[{"type":"ineq","fun":con,"jac":jac}],
                                callback=lambda v:check(self.deadline), options={"ftol":1e-9,"maxiter":250})
            sol=run(self.warm)
            if not sol.success or np.min(con(sol.x))<-1e-7:
                check(self.deadline);sol=run(self.forward(feasible(np.full(self.m,.5),self.I)))
            if not sol.success or np.min(con(sol.x))<-1e-7:
                self.unknown+=1;return "unknown",None
            self.warm=np.clip(sol.x[:-1],0,self.upper);x=feasible(self.inverse(self.warm)[0],self.I)
        F=evaluate(x,self.I)[2]
        if np.min(F-theta)>=-1e-7:return "feasible",x
        # A successful direct convex NLP with negative slack is numerical evidence
        # of infeasibility, NOT a rigorously certified dual bound.
        if self.method=="DIRECT-CONVEX" and sol.x[-1]<-1e-7:return "infeasible",x
        self.unknown+=1;return "unknown",x

def box_search(I,maps,U,deadline,method,tol,grid_intervals):
    # Adaptive utility-space search shared by both numerical oracles.
    # Not the full finite-precision FPTAS and not Pham's B&B implementation.
    pi=I[4];T=len(pi); best=feasible(np.full(len(I[0]),.5),I)
    bf=evaluate(best,I)[0]; oracle=Oracle(I,maps,deadline,method,grid_intervals)
    ids=itertools.count(); heap=[]; cache={}; unresolved=[]; nodes=0; status="done"
    def push(l,u):
        ub=float(pi@u)
        if ub>bf+tol:heapq.heappush(heap,(-ub,next(ids),l,u))
    push(np.zeros(T),np.full(T,U))
    active=None
    try:
        while heap:
            check(deadline)
            neg,_,l,u=heapq.heappop(heap);ub=-neg;active=ub
            if ub<=bf+tol:active=None;break
            key=tuple(l)
            if key in cache: outcome,x=cache[key]
            else: outcome,x=oracle(l);cache[key]=(outcome,x)
            nodes+=1
            if x is not None:
                F=evaluate(x,I)[0]
                if F>bf:bf=F;best=x.copy()
            if outcome=="unknown":
                unresolved.append(ub);active=None;continue
            if outcome=="infeasible" or ub<=bf+tol:active=None;continue
            j=int(np.argmax(pi*(u-l))); mid=(l[j]+u[j])/2
            if mid<=l[j] or mid>=u[j]:unresolved.append(ub);active=None;continue
            u1=u.copy();u1[j]=mid;l2=l.copy();l2[j]=mid
            push(l,u1);push(l2,u);active=None
    except Deadline:status="time_limit"
    if unresolved and status=="done":status="numerical_unknown"
    # Include tolerance-pruned boxes; this is diagnostic only, not a certified gap.
    if method=="DIRECT-CONVEX":
        numeric_upper=min(U,max([bf+tol]+[-it[0] for it in heap]+unresolved+([active] if active is not None else [])))
    else:numeric_upper=None
    return best,{"status":status,"oracle_calls":oracle.calls,"nodes":nodes,
                 "unknown_oracles":oracle.unknown,"numerical_upper":numeric_upper,"certified_bound":False}

def one(task):
    m,T,s,b,seed,limit,tol,intervals,folder=task
    name=f"m{m}_t{T}_s{s:.2f}_{b}_seed{seed}"
    I=generate(m,T,s,b,seed)
    maps,U,stats=structure(I); out=Path(folder)
    for method in METHODS:
        path=out/"runs"/f"{name}__{method}.json"
        if path.exists():continue
        row=dict(instance=name,m=m,T=T,spread=s,budget=b,seed=seed,method=method,**stats)
        t0=time.perf_counter();cpu0=time.process_time();deadline=t0+limit
        try:
            if method in ("DIRECT-CONVEX","LP-GRID") and maps is None:
                row.update(status="not_convexifiable",value=None,cpu_s=0.,wall_s=0.)
            else:
                if method=="SLSQP":x,details=local(I,I[3],deadline,seed+100)
                elif method=="HOM-SLSQP":
                    dbar=np.broadcast_to((I[3]@I[4])[:,None],I[3].shape)
                    x,details=local(I,dbar,deadline,seed+100)
                else:x,details=box_search(I,maps,U,deadline,method,tol,intervals)
                f,_,Ft=evaluate(x,I);A,B=I[-2:]
                row.update(details,value=f,raw_value=f*1000,allocation=x.tolist(),type_values=Ft.tolist(),
                           max_violation=max(0.,float(np.max(A@x-B)),float(-x.min()),float(x.max()-1)),
                           wall_s=time.perf_counter()-t0,cpu_s=time.process_time()-cpu0)
        except Exception as e:
            row.update(status="error",value=None,error=repr(e),traceback=traceback.format_exc(),wall_s=time.perf_counter()-t0,cpu_s=time.process_time()-cpu0)
        # Atomic per-method checkpoints, including failures/skips.
        tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(row,allow_nan=False));tmp.replace(path)
    return name

def summarize(out):
    rows=[json.loads(p.read_text()) for p in (out/"runs").glob("*.json")]
    if not rows:return
    df=pd.DataFrame(rows)
    slim=df.drop(columns=["allocation","type_values","traceback"],errors="ignore")
    slim.to_csv(out/"results.csv",index=False)
    structure_cols=["instance","m","T","spread","budget","seed","structural_min_exp","structural_constant","structural_general","variable_targets","failed_targets","structural_seconds"]
    st=slim[structure_cols].drop_duplicates("instance")
    st.groupby(["m","T","spread","budget"]).agg(instances=("instance","count"),min_exp_rate=("structural_min_exp","mean"),constant_rate=("structural_constant","mean"),general_rate=("structural_general","mean"),mean_structural_seconds=("structural_seconds","mean")).reset_index().to_csv(out/"structure_summary.csv",index=False)
    good=slim[slim.value.notna()].copy()
    if good.empty:return
    # Best observed feasible heterogeneous objective is not an optimality certificate.
    best=good.groupby("instance").value.max().rename("best_observed")
    base=good[good.method=="HOM-SLSQP"].set_index("instance").value.rename("hom_value")
    good=good.join(best,on="instance").join(base,on="instance")
    good["gap_to_best_observed_pct"]=100*(good.best_observed-good.value)/good.best_observed.clip(lower=1e-12)
    good["gain_vs_hom_pct"]=100*(good.value-good.hom_value)/good.hom_value.clip(lower=1e-12)
    good.to_csv(out/"paired_results.csv",index=False)
    good.groupby(["m","T","spread","budget","method"]).agg(runs=("value","count"),mean_value=("value","mean"),mean_gap_pct=("gap_to_best_observed_pct","mean"),mean_gain_vs_hom_pct=("gain_vs_hom_pct","mean"),mean_wall_s=("wall_s","mean"),mean_cpu_s=("cpu_s","mean"),max_violation=("max_violation","max")).reset_index().to_csv(out/"summary.csv",index=False)
    slim.groupby(["method","status"]).size().rename("count").reset_index().to_csv(out/"status_counts.csv",index=False)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",required=True)
    ap.add_argument("--workers",type=int,default=min(4,os.cpu_count() or 1))
    ap.add_argument("--time-limit",type=float,default=120.)
    ap.add_argument("--utility-tol",type=float,default=.002)
    ap.add_argument("--grid-intervals",type=int,default=30)
    args=ap.parse_args()
    assert args.workers>=1 and args.time_limit>0 and args.utility_tol>0 and args.grid_intervals>=2
    out=Path(args.output);(out/"runs").mkdir(parents=True,exist_ok=True)
    config=dict(version=VERSION,targets=TARGETS,types=TYPES,spreads=SPREADS,budgets=BUDGETS,seeds=list(SEEDS),methods=METHODS,time_limit=args.time_limit,utility_tol=args.utility_tol,grid_intervals=args.grid_intervals)
    file=out/"config.json";serialized=json.dumps(config,sort_keys=True,indent=2)
    if file.exists() and file.read_text()!=serialized:raise SystemExit("Output config differs. Use a fresh folder for changed settings.")
    file.write_text(serialized)
    tasks=[(m,T,s,b,seed,args.time_limit,args.utility_tol,args.grid_intervals,str(out))
           for m,T,s,b,seed in itertools.product(TARGETS,TYPES,SPREADS,BUDGETS,SEEDS)]
    remaining=[q for q in tasks if not all((out/"runs"/f"m{q[0]}_t{q[1]}_s{q[2]:.2f}_{q[3]}_seed{q[4]}__{me}.json").exists() for me in METHODS)]
    print(f"Full benchmark: {len(tasks)} instances, {len(METHODS)} methods; {len(remaining)} instances incomplete; workers={args.workers}",flush=True)
    print(f"Nominal upper budget: {len(tasks)*len(METHODS)*args.time_limit/3600:.1f} worker-hours, excluding overhead.",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(one,t) for t in remaining]
        for i,f in enumerate(as_completed(futures),1):
            print(f"[{i}/{len(futures)}] {f.result()}",flush=True)
            if i%10==0:summarize(out)
    summarize(out);print("Finished. Results:",out,flush=True)

if __name__=="__main__":main()
