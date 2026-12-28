"""Optional exact-form SCIP benchmark on the same prespecified 30 cases.
Requires PySCIPOpt. Solver dual bound is numerical, not interval-certified.
Both methods start from the same saved SLSQP allocation and receive equal
SOFT elapsed-time allowance for setup and search. No data changed in v1/v2.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse,json,time,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from benchmark import generate,evaluate
from certify import rational_feasible,interval_payoff
from global_search import global_search
from pyscipopt import Model, quicksum, exp
INSTANCES=['m100_t2_s0.00_tight_seed0', 'm100_t2_s0.35_loose_seed0', 'm100_t3_s0.00_loose_seed0', 'm100_t3_s0.35_tight_seed0', 'm100_t4_s0.00_tight_seed0', 'm100_t4_s0.35_loose_seed0', 'm100_t4_s0.35_tight_seed0', 'm200_t2_s0.00_tight_seed0', 'm200_t2_s0.35_loose_seed0', 'm200_t3_s0.00_loose_seed0', 'm200_t3_s0.35_tight_seed0', 'm200_t4_s0.00_tight_seed0', 'm200_t4_s0.35_loose_seed2', 'm200_t4_s0.35_tight_seed2', 'm20_t2_s0.00_tight_seed0', 'm20_t2_s0.35_loose_seed0', 'm20_t2_s0.85_loose_seed4', 'm20_t2_s0.85_tight_seed4', 'm20_t3_s0.00_loose_seed0', 'm20_t3_s0.35_tight_seed0', 'm20_t3_s0.85_loose_seed3', 'm20_t3_s0.85_tight_seed3', 'm20_t4_s0.00_tight_seed0', 'm20_t4_s0.35_loose_seed1', 'm50_t2_s0.00_tight_seed0', 'm50_t2_s0.35_loose_seed0', 'm50_t3_s0.00_loose_seed0', 'm50_t3_s0.35_tight_seed0', 'm50_t4_s0.00_tight_seed0', 'm50_t4_s0.35_loose_seed0']
def scip(I, saved, seconds):
    start=time.perf_counter()
    a,b,r,d,pi,A,B=I;m,T=r.shape
    x0=rational_feasible(saved,I);LB=interval_payoff(x0,I)
    weights=np.exp(r-r.max(axis=0));alpha=weights/weights.sum(axis=0)
    Z=1/np.sum(alpha*np.exp(-d),axis=0)
    model=Model("HQR");model.hideOutput()
    model.setIntParam("parallel/maxnthreads",1)
    model.setRealParam("limits/gap",.001)
    x=[model.addVar(lb=0.,ub=1.,name=f"x_{j}") for j in range(m)]
    z=[model.addVar(lb=1.,ub=float(Z[t])*(1+1e-10),name=f"z_{t}") for t in range(T)]
    q=[[model.addVar(lb=0.,ub=1.,name=f"q_{j}_{t}") for t in range(T)] for j in range(m)]
    v=[model.addVar(lb=0.,ub=float(np.max(a+b))*(1+1e-10),name=f"v_{t}") for t in range(T)]
    for k in range(len(B)):
        model.addCons(quicksum(float(A[k,j])*x[j] for j in range(m))<=float(B[k]))
    for t in range(T):
        for j in range(m):
            model.addCons(q[j][t]==float(alpha[j,t])*exp(-float(d[j,t])*x[j])*z[t])
        model.addCons(quicksum(q[j][t] for j in range(m))==1.)
        model.addCons(v[t]==quicksum((float(a[j])*x[j]+float(b[j]))*q[j][t] for j in range(m)))
    model.setObjective(quicksum(float(pi[t])*v[t] for t in range(T)),"maximize")
    p=alpha*np.exp(-d*x0[:,None]);den=p.sum(axis=0);prob=p/den
    warm=model.createSol()
    for j in range(m):
        model.setSolVal(warm,x[j],float(x0[j]))
        for t in range(T):model.setSolVal(warm,q[j][t],float(prob[j,t]))
    for t in range(T):
        model.setSolVal(warm,z[t],float(1/den[t]))
        model.setSolVal(warm,v[t],float(prob[:,t]@(a*x0+b)))
    accepted=bool(model.addSol(warm))
    model.setRealParam("limits/time",max(.001,seconds-(time.perf_counter()-start)))
    model.optimize()
    best=model.getBestSol()
    if best is not None:
        candidate=rational_feasible(np.array([model.getSolVal(best,xx) for xx in x]),I)
        new=interval_payoff(candidate,I)
        if new>LB:x0=candidate;LB=new
    bound=float(model.getDualbound())
    trivial=float(np.max(a+b))*float(np.sum(pi))
    if not math.isfinite(bound) or bound>trivial:bound=trivial
    if bound<LB-1e-7:raise ArithmeticError("Numerical SCIP bound below validated feasible objective")
    return dict(lb=LB,ub=bound,gap_pct=100*(max(bound,LB)-LB)/max(bound,LB),seconds=time.perf_counter()-start,status=str(model.getStatus()),warm_accepted=accepted,bound_kind="numerical SCIP dual",allocation=x0.tolist())
def run(task):
    source,out,seconds,method=task
    p=Path(source);r=json.loads(p.read_text())
    file=Path(out)/"runs"/f"{r['instance']}__{method}.json"
    if file.exists():return
    I=generate(r['m'],r['T'],r['spread'],r['budget'],r['seed']);x=np.asarray(r['allocation'])
    assert math.isclose(evaluate(x,I)[0],r['value'],rel_tol=1e-8,abs_tol=1e-10)
    cpu=time.process_time()
    a=scip(I,x,seconds) if method=="SCIP" else global_search(I,x,seconds=seconds,mode="convex_global")
    a.update({k:r[k] for k in ('instance','m','T','spread','budget','seed')});a.update(method=method,cpu_s=time.process_time()-cpu,warm_wall_s=r.get('wall_s'))
    a['accounted_total_s']=a['seconds']+(a['warm_wall_s'] or 0.)
    tmp=file.with_suffix(".tmp");tmp.write_text(json.dumps(a,allow_nan=False));tmp.replace(file)
    return r['instance'],method,a['gap_pct']
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--output',required=True);ap.add_argument('--seconds',type=float,default=30.);ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    source=Path(args.source);out=Path(args.output);(out/'runs').mkdir(parents=True,exist_ok=True)
    config=dict(source=str(source),seconds=args.seconds,instances=INSTANCES)
    cfg=out/'config.json'
    if cfg.exists() and json.loads(cfg.read_text())!=config:raise SystemExit('Use a new output directory for changed settings')
    cfg.write_text(json.dumps(config))
    files=[source/'runs'/f'{i}__SLSQP.json' for i in INSTANCES]
    assert all(p.exists() for p in files)
    jobs=[(str(p),str(out),args.seconds,m) for p in files for m in ('SCIP','convex_global')]
    np.random.default_rng(2027).shuffle(jobs)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(run,j) for j in jobs]),1):print(i,'/60',f.result(),flush=True)
    df=pd.DataFrame([json.loads(p.read_text()) for p in sorted((out/'runs').glob('*.json'))]);df.drop(columns='allocation').to_csv(out/'scip_comparison.csv',index=False)
    print(df.groupby('method').agg(n=('instance','count'),gap=('gap_pct','mean'),seconds=('seconds','mean'),accounted_total=('accounted_total_s','mean')))
if __name__=='__main__':main()
