"""Reproducible IJCAI robot experiment runner (CPU heuristic budgets).
Run as a script with up to 8 independent workers. No baseline files modified.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
import argparse,csv,json,math,random,sys,subprocess
from pathlib import Path
from hashlib import sha256
from time import process_time,perf_counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from math import dist
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/"battery_main"
sys.path.insert(0,str(BASE))
import study, methods
from inputs import NAMES,PILOT,load
from pdpcr.core import Instance
from pdpcr.battery import to_vendor,minimum_capacity,verify_routes
from vendor.battery_warehouse import ts_battery as ts
from charging import optimize
from run import atomic,Lease,manifest as baseline_manifest,key as baseline_key
from search import variant

DATA=json.loads((BASE/"inputs.json").read_text())
CASES={c["name"]:c for c in DATA["instances"]}
LONG_CASES=["lc103","lr103","lrc103","lc1_2_2","lr1_2_2","lrc1_2_2"]
ABLATION=PILOT+LONG_CASES
VARIANTS={"Joint":(True,False),"Sync":(False,True),"Proposed":(True,True)}
BASELINES=("TSR","ALNS","GA")
THETA=15.
SCALING=["lc1_2_1","lr1_2_1","lrc1_2_1"]

def make_case(case):
    """Case descriptor: base, battery, cooperation, scale or small integer aisle."""
    name, kind, level=case
    if kind in ("base","battery"):
        ins=load(name)
        return ins, minimum_capacity(ins)*(float(level) if kind=="battery" else 1.15), THETA
    if kind=="small":
        n,seed=map(int,name.split("_"))
        rng=random.Random(seed); fleet=3; depot=(0,0)
        def point(): return 2*rng.randrange(4),rng.randint(1,7)
        def d(a,b):
            return abs(a[1]-b[1]) if a[0]==b[0] else abs(a[0]-b[0])+min(a[1]+b[1],16-a[1]-b[1])
        p=[depot]; q=[depot]; r=[fleet]
        for _ in range(n):
            a,b=point(),point()
            while a==b: b=point()
            p.append(a);q.append(b);r.append(rng.randint(1,2))
        p.append(depot);q.append(depot);r.append(fleet)
        ins=Instance(name,fleet,r,[d(a,b) for a,b in zip(p,q)],
                     [[d(a,b) if i!=j else 0 for j,b in enumerate(p)] for i,a in enumerate(q)])
        return ins,math.floor(1.2*minimum_capacity(ins)),10.
    data=CASES[name]; depot=data["depot"]; rows=[list(row) for row in data["tasks"]]
    if kind=="cooperation":
        # Nested cooperative subsets, independent of solver seeds. Same demands
        # (2..5) for tasks cooperative at multiple levels; others need one robot.
        rng=random.Random(20270103+NAMES.index(name))
        order=list(range(len(rows)));rng.shuffle(order)
        demands={i:rng.randint(2,5) for i in order}
        active=set(order[:round(float(level)*len(rows))])
        for i,row in enumerate(rows): row[4]=demands[i] if i in active else 1
    elif kind=="scale":
        # Synthetic stress cases: deterministic concatenation of nearby family
        # instances sharing depot geometry; not original Li-Lim instances.
        family=name.split("1_2_")[0]
        for other in NAMES:
            if len(rows)>=int(level): break
            if other!=name and other.startswith(family+"1_2_"):
                src=CASES[other]
                dx,dy=depot[0]-src["depot"][0],depot[1]-src["depot"][1]
                rows += [[a+dx,b+dy,c+dx,d+dy,r] for a,b,c,d,r in src["tasks"]]
        if len(rows)<int(level): raise ValueError("Insufficient distinct source task rows")
        rows=rows[:int(level)]
    else: raise ValueError(case)
    p=[depot]+[r[:2] for r in rows]+[depot]
    d=[depot]+[r[2:4] for r in rows]+[depot]
    ins=Instance(name,10,[10]+[r[4] for r in rows]+[10],
                 [dist(a,b) for a,b in zip(p,d)],[[dist(a,b) for b in p] for a in d])
    return ins,1.15*minimum_capacity(ins),THETA

def cid(case):
    return "__".join(map(str,case))
def job_id(job):
    case,method,seed,seconds=job
    return f"{cid(case)}__{method}__s{seed}__{seconds:g}s"
def plan(seconds, exact_seconds, study_seconds=120, long_seconds=600, scale_seconds=300):
    jobs={}
    def add(case, method, seed, budget, group):
        job=(tuple(case),method,seed,float(budget))
        jobs.setdefault(job,[]).append(group)
    for name in NAMES:
        case=(name,"base",0)
        for seed in range(5):
            for meth in (*BASELINES,"Proposed","Sequential"):
                add(case,meth,seed,seconds,"main" if meth!="Sequential" else "sequential")
                if meth=="Proposed": add(case,meth,seed,seconds,"sequential")
                if name in ABLATION and seed<3 and meth in ("TSR","Proposed"):
                    add(case,meth,seed,study_seconds,"ablation")
            if name in ABLATION and seed<3:
                for meth in ("Joint","Sync"): add(case,meth,seed,study_seconds,"ablation")
        for seed in range(3):
            if name in PILOT:
                for level in (1.05,1.15,1.6):
                    case=(name,"base",0) if level==1.15 else (name,"battery",level)
                    for meth in ("Proposed","Sequential"):
                        add(case,meth,seed,study_seconds,"battery")
                for level in (.2,.5,.8):
                    for meth in ("TSR","Proposed"):
                        add((name,"cooperation",level),meth,seed,study_seconds,"cooperation")
    # Fixed non-pilot cases across size and spatial families, selected before results.
    for name in LONG_CASES:
        for seed in range(5):
            for meth in (*BASELINES,"Proposed"):
                add((name,"base",0),meth,seed,long_seconds,"long_budget")
    for name in SCALING:
        for level in (200,300):
            for seed in range(3):
                for meth in ("TSR","Proposed"):
                    add((name,"scale",level),meth,seed,scale_seconds,"scale")
    for n,first in ((6,101),(8,105),(10,109)):
        for seed in range(first,first+4):
            case=(f"{n}_{seed}","small",0)
            add(case,"MILP",0,exact_seconds,"exact")
            for s in range(3):
                for meth in ("TSR","Proposed"):
                    add(case,meth,s,min(seconds,30.),"exact")
    return jobs

def signature():
    files=[p for d in (BASE,ROOT,ROOT.parent/"battery_mip") for p in d.rglob("*.py")
           if "__pycache__" not in p.parts]+[BASE/"inputs.json"]
    return study.digest({str(p.relative_to(ROOT.parent)):sha256(p.read_bytes().replace(bytes([13,10]),bytes([10]))).hexdigest()
                         for p in sorted(files)})

def config_for(ins,q,theta,seconds,sig):
    return dict(signature=sig,capacity_factor=q/minimum_capacity(ins),recharge_time=theta,
                cpu_seconds=seconds,max_iterations=0)

def sequential(ins,q,theta,seed,seconds):
    """Same feasible Calvo initialization, stripped charges during phase 1.
    Fixed robot routes in phase 2; common incumbent retained as safeguard.
    Trace contains feasible endpoints only, never uncharged phase scores.
    """
    v=to_vendor(ins,q,theta);v.integrated=True
    wall,start=perf_counter(),process_time();deadline=start+seconds
    initial=methods.calvo_adapted(v); init_routes=initial[2]
    v.integrated=False
    direct=[[(j,"N") for j,_ in route] for route in init_routes]
    direct_state=methods.state_from_routes(v,direct)
    reserve=min(60.,.1*seconds)
    last=[wall]
    def progress(i,value):
        now=perf_counter()
        if now-last[0]>=30:
            print(f"  {ins.name}/Sequential/{seed}: {process_time()-start:.1f}s CPU, uncharged={value:.3f}",flush=True)
            last[0]=now
    with variant(sequential=True):
        result=methods.solve_tsr(v,direct_state,seed,deadline-reserve,start,0,progress)
    raw=result.state[2];mark=process_time()
    routes=optimize(ins,raw,q,theta,min(deadline-min(.1,seconds*.02),mark+reserve))
    cpu=process_time()-start
    a,b=study.metrics(ins,q,theta,init_routes),study.metrics(ins,q,theta,routes)
    phase2=b["makespan"]
    fallback=b["makespan"]>a["makespan"]+1e-7
    if fallback: b=a
    if cpu>seconds+.001: raise TimeoutError("Sequential CPU budget exceeded")
    return dict(initial=a,final=b,initial_hash=study.digest(init_routes),
                solver_cpu_s=cpu,wall_s=perf_counter()-wall,iterations=result.iterations,
                trace=None,stats=dict(uncharged_makespan=result.state[1].cmax,
                                      repaired_makespan=phase2,fallback=fallback),
                environment=dict(cpu=study.cpu_model()))

def one(job,sig,solver="gurobi"):
    case,method,seed,seconds=job
    print(f"START {job_id(job)}",flush=True)
    ins,q,theta=make_case(case)
    if method=="MILP":
        v=to_vendor(ins,q,theta);v.integrated=True
        initial=methods.calvo_adapted(v)[2]
        payload=dict(instance=vars(ins),q=q,theta=theta,seconds=seconds,solver=solver,initial_routes=initial)
        p=subprocess.run([sys.executable,str(ROOT/"exact_worker.py")],
                         input=json.dumps(payload),text=True,capture_output=True)
        if p.returncode:
            raise RuntimeError(f"MILP {solver} failed: {p.stderr[-5000:]} {p.stdout[-1000:]}")
        result=json.loads(p.stdout.strip().splitlines()[-1])
        if result.get("routes") is not None:
            verify_routes(ins,q,theta,result["routes"])
        return dict(job=job,signature=sig,n=ins.n,robots=ins.robots,q=q,theta=theta,
                    input_hash=study.digest(vars(ins)),exact=result)
    if method=="Sequential":
        row=sequential(ins,q,theta,seed,seconds)
    else:
        # Use precisely the existing protocol and shared initialization. Loader
        # override is per spawned process and restored in finally.
        old_load=study.load
        study.load=lambda _:ins
        # Preserve baseline code and identify the actual variant in progress logs.
        had_print="print" in vars(study)
        old_print=getattr(study,"print",print)
        def labelled_print(*args,**kwargs):
            if method in VARIANTS and args and isinstance(args[0],str):
                args=(args[0].replace(" / TSR / seed ",f" / {method} / seed ",1),*args[1:])
            old_print(*args,**kwargs)
        study.print=labelled_print
        conf=config_for(ins,q,theta,seconds,sig)
        try:
            joint,sync=VARIANTS.get(method,(False,False))
            with variant(joint,sync):
                row=study.run_one((ins.name,seed,"TSR" if method in VARIANTS else method),conf,1)
            row["method"]=method
            study.validate(row,(ins.name,seed,method),conf)
        finally:
            study.load=old_load
            if had_print: study.print=old_print
            else: del study.print
    return dict(row,job=job,signature=sig,n=ins.n,robots=ins.robots,q=q,theta=theta,
                input_hash=study.digest(vars(ins)),instance=ins.name,method=method,seed=seed,
                budget_s=seconds)

def validate(row,job,sig):
    case,method,seed,seconds=job
    ins,q,theta=make_case(case)
    if (study.digest(row["job"])!=study.digest(job) or row["signature"]!=sig
        or row["input_hash"]!=study.digest(vars(ins)) or abs(row["q"]-q)>1e-8
        or row["theta"]!=theta): raise ValueError("Wrong run identity")
    if method=="MILP":
        x=row["exact"]
        if x["routes"] is not None:
            r=verify_routes(ins,q,theta,x["routes"])
            if not math.isclose(r["makespan"],x["makespan"],abs_tol=1e-6):
                raise ValueError("MIP replay mismatch")
        return row
    if row["solver_cpu_s"]>seconds+.001 or row["initial_hash"]!=study.digest(row["initial"]["routes"]):
        raise ValueError("CPU/initial mismatch")
    for label in ("initial","final"):
        observed=study.metrics(ins,q,theta,row[label]["routes"])
        for k in ("makespan","wait","recharges","total_energy","max_trip_energy"):
            if not math.isclose(observed[k],row[label][k],abs_tol=1e-6):
                raise ValueError(f"Replay mismatch: {label}/{k}")
    return row

def import_old(source,seconds,sig,requested):
    """Import only individually verified baseline jobs under the same protocol."""
    from collections import Counter
    if source is None: return {}
    if not (source/"manifest.json").is_file():
        print(f"Old result manifest not found: {source}; missing jobs will be computed.",flush=True)
        return {}
    try:
        marker=json.loads((source/"manifest.json").read_text(encoding="utf-8"))
        expected=baseline_manifest(list(NAMES),list(range(5)),float(seconds),1.15,THETA,0)
        if study.digest(marker)!=study.digest(expected):
            different=[k for k in set(marker)|set(expected) if study.digest(marker.get(k))!=study.digest(expected.get(k))]
            print(f"Old manifest differs ({', '.join(sorted(different))}); rerunning incompatible baselines.",flush=True)
            return {}
    except Exception as exc:
        print(f"Cannot verify old manifest: {exc}; rerunning baselines.",flush=True)
        return {}
    current=dict(cpu=study.cpu_model(),python=study.platform.python_version(),
                 numpy=study.numpy.__version__,platform=sys.platform)
    rows={}; skipped=Counter(); initial={}
    for raw_job in marker["jobs"]:
        old_job=tuple(raw_job)
        name,seed,method=old_job
        j=((name,"base",0),method,seed,float(seconds))
        if j not in requested or method not in BASELINES: continue
        path=source/"jobs"/(baseline_key(old_job)+".json")
        if not path.is_file():
            skipped["missing"]+=1;continue
        try:
            r=json.loads(path.read_text(encoding="utf-8"))
            checksum=r.pop("checksum")
            if checksum!=study.digest(r):raise ValueError("checksum mismatch")
            env=r["environment"]
            if any(env.get(k)!=v for k,v in current.items()):
                skipped["environment mismatch"]+=1
                if skipped["environment mismatch"]==1:
                    print(f"Old environment: {env}; current: {current}",flush=True)
                continue
            study.validate(r,old_job,marker)
            if name not in initial:
                ins,q,theta=make_case(j[0])
                v=to_vendor(ins,q,theta);v.integrated=True
                initial[name]=study.digest(methods.calvo_adapted(v)[2])
            if r["initial_hash"]!=initial[name]:raise ValueError("common initial solution differs")
            row=dict(r,job=j,signature=sig,reused=True,original_signature=marker["signature"],
                     original_checksum=checksum,original_source=str(source))
            rows[j]=validate(row,j,sig)
        except Exception as exc:
            skipped["invalid result"]+=1
            print(f"Skipping incompatible {path.name}: {exc}",flush=True)
    print(f"Compatible prior baseline rows: {len(rows)} / {len(rows)+sum(skipped.values())}; skipped: {dict(skipped)}.",flush=True)
    return rows

def csv_write(path,rows):
    if not rows:return
    import tempfile
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False,newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows);tmp=Path(f.name)
    tmp.replace(path)

def report(out,done,jobs):
    from collections import defaultdict
    from statistics import mean,stdev,median
    from scipy.stats import wilcoxon
    rows=[];exact=[];trace=[];anytime=[]; grouped=defaultdict(list)
    for j,r in done.items():
        case,method,seed,seconds=j
        if method=="MILP":
            x=r["exact"];exact.append(dict(case=cid(case),n=r["n"],**{k:v for k,v in x.items() if k!="routes"}));continue
        a=r["final"]; base=dict(case=cid(case),base=case[0],kind=case[1],level=case[2],
                 method=method,seed=seed,n=r["n"],robots=r["robots"],q=r["q"],theta=r["theta"],
                 makespan=a["makespan"],waiting=a["wait"],recharges=a["recharges"],energy=a["total_energy"],
                 initial=r["initial"]["makespan"],cpu_s=r["solver_cpu_s"],budget_s=seconds,
                 iterations=r["iterations"],cpu_model=r["environment"]["cpu"],reused=r.get("reused",False),
                 fallback=r.get("stats",{}).get("fallback"),initial_hash=r["initial_hash"],groups=";".join(jobs[j]))
        rows.append(base)
        for group in jobs[j]:
            grouped[group,case,method].append(base)
        for event in r.get("trace") or []:
            trace.append(dict(case=cid(case),method=method,seed=seed,budget_s=seconds,groups=base["groups"],cpu_s=event[0],iteration=event[1],makespan=event[2]))
        for t in sorted(set([x for x in (10.,30.,60.,120.,300.,600.) if x<=seconds]+[seconds])):
            available=[e[2] for e in r.get("trace") or [] if e[0]<=t]
            if available:
                anytime.append(dict(case=cid(case),method=method,seed=seed,budget_s=seconds,groups=base["groups"],checkpoint=t,
                                    makespan=min(available),ratio=min(available)/base["initial"]))
    csv_write(out/"runs.csv",rows);csv_write(out/"trace.csv",trace);csv_write(out/"milp.csv",exact)
    csv_write(out/"anytime.csv",anytime)
    csv_write(out/"pilot_results.csv",[r for r in rows if r["kind"]=="base" and r["base"] in PILOT and r["seed"]==0])
    stats=[]; compare=[]; pooled=defaultdict(list); expected=defaultdict(set)
    for j,groups in jobs.items():
        case,m,s,b=j
        if m!="MILP":
            for g in groups:expected[g,case,m].add(s)
    means={}
    for (g,c,m),rr in grouped.items():
        ss={r["seed"] for r in rr}
        if ss!=expected[g,c,m]:continue
        v=[r["makespan"] for r in rr];means[g,c,m]=(mean(v),rr)
        stats.append(dict(group=g,case=cid(c),base=c[0],kind=c[1],level=c[2],method=m,n=rr[0]["n"],
                          seeds=len(v),budget_s=rr[0]["budget_s"],mean=mean(v),best=min(v),std=stdev(v) if len(v)>1 else 0,
                          wait=mean(r["waiting"] for r in rr),energy=mean(r["energy"] for r in rr),
                          recharges=mean(r["recharges"] for r in rr),cpu=mean(r["cpu_s"] for r in rr)))
    for (g,c,m),(val,rr) in means.items():
        if m=="Proposed":continue
        if (g,c,"Proposed") not in means:continue
        new,nn=means[g,c,"Proposed"]
        # Paired seeds and exact same common initialization.
        if {r["seed"] for r in rr}!={r["seed"] for r in nn}:continue
        if {r["initial_hash"] for r in rr+nn}.__len__()!=1:
            raise ValueError(f"Inconsistent initialization {g}/{c}")
        gain=100*(val-new)/val
        compare.append(dict(group=g,case=cid(c),base=c[0],kind=c[1],level=c[2],baseline=m,n=rr[0]["n"],
                            baseline_mean=val,proposed_mean=new,gain_pct=gain))
        pooled[g,m].append(gain)
        if g=="main" and c[0] not in PILOT: pooled["main_nonpilot",m].append(gain)
    tests=[]
    for (g,m),v in pooled.items():
        # Do not treat correlated factor settings as independent samples.
        inferential=g in ("main","main_nonpilot","ablation","sequential","exact")
        p=None
        if inferential and len(v)>=2:
            p=1. if all(abs(x)<1e-9 for x in v) else float(wilcoxon(v).pvalue)
        rng=random.Random(202701)
        bootstrap=sorted(mean(rng.choices(v,k=len(v))) for _ in range(2000)) if inferential else []
        tests.append(dict(group=g,baseline=m,instances=len(v),mean_gain=mean(v),median_gain=median(v),
                          ci95_low=bootstrap[50] if bootstrap else None,ci95_high=bootstrap[1949] if bootstrap else None,
                          wins=sum(x>1e-8 for x in v),ties=sum(abs(x)<=1e-8 for x in v),
                          losses=sum(x< -1e-8 for x in v),wilcoxon_p_unadjusted=p))
    for g in set(r["group"] for r in tests):
        eligible=sorted([r for r in tests if r["group"]==g and r["wilcoxon_p_unadjusted"] is not None],
                        key=lambda r:r["wilcoxon_p_unadjusted"])
        prev=0.
        for i,r in enumerate(eligible):
            prev=max(prev,min(1.,(len(eligible)-i)*r["wilcoxon_p_unadjusted"]))
            r["wilcoxon_p_holm"]=prev
    bounds={r["case"]:r for r in exact}
    gaps=[]
    for r in stats:
        if r["group"]!="exact" or r["case"] not in bounds:continue
        x=bounds[r["case"]]; lb=x.get("bound")
        if x.get("optimal"):lb=x["makespan"]
        if lb is not None and lb>0:
            if r["best"]<lb-1e-5:raise ValueError("Heuristic below MIP bound")
            gaps.append(dict(**r,reference=lb,reference_type="optimal" if x["optimal"] else "lower_bound",
                             mean_gap_pct=100*(r["mean"]-lb)/lb,best_gap_pct=100*(r["best"]-lb)/lb))
    for fn,data in [("instance_summary.csv",stats),("comparisons.csv",compare),("paired_tests.csv",tests),("exact_gaps.csv",gaps)]:
        csv_write(out/fn,data)
    atomic(out/"progress.json",dict(done=len(done),planned=len(jobs),
                                   remaining=len(jobs)-len(done),reused=sum(bool(r.get("reused")) for r in done.values())))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--old",type=Path);p.add_argument("--exact-source",type=Path)
    p.add_argument("--workers",type=int,default=min(8,os.cpu_count() or 1))
    p.add_argument("--seconds",type=float,default=300,help="Main and sequential CPU seconds")
    p.add_argument("--study-seconds",type=float,default=120,help="Ablation and sensitivity CPU seconds")
    p.add_argument("--long-seconds",type=float,default=600,help="Fixed six-instance extended-budget check")
    p.add_argument("--scale-seconds",type=float,default=300,help="Synthetic scalability CPU seconds")
    p.add_argument("--exact-seconds",type=float,default=3600)
    p.add_argument("--solver",choices=["gurobi","highs"],default="gurobi")
    p.add_argument("--mode",choices=["smoke","smoke-heuristic","pilot","heuristic","exact","full","summary"],default="full")
    a=p.parse_args()
    if not 1<=a.workers<=8 or a.seconds<3 or a.study_seconds<3 or a.long_seconds<3 or a.scale_seconds<3 or a.exact_seconds<1:p.error("Invalid budget/workers")
    sig=study.digest([signature(),a.solver]);jobs=plan(a.seconds,a.exact_seconds,a.study_seconds,a.long_seconds,a.scale_seconds)
    out=a.out
    if a.mode in ("smoke","smoke-heuristic"):
        out=out/a.mode
        jobs={(("lc102","base",0),m,0,3.):["smoke"] for m in (*BASELINES,"Joint","Sync","Proposed","Sequential")}
        if a.mode=="smoke":jobs[(("6_101","small",0),"MILP",0,3.)]=["smoke"]
    out.mkdir(parents=True,exist_ok=True);(out/"jobs").mkdir(exist_ok=True)
    plan_data=dict(signature=sig,exact_solver=a.solver,jobs=[dict(job=j,groups=g) for j,g in jobs.items()])
    with Lease(out):
        marker=out/"manifest.json"
        if marker.exists() and study.digest(json.loads(marker.read_text()))!=study.digest(plan_data):
            raise RuntimeError("Different code/plan; choose a NEW output folder.")
        if not marker.exists():atomic(marker,plan_data)
        done={}
        for j in jobs:
            f=out/"jobs"/(job_id(j)+".json")
            if f.exists():
                row=json.loads(f.read_text());check=row.pop("checksum")
                if check!=study.digest(row):raise ValueError(f"Checksum failure {f}")
                done[j]=validate(row,j,sig)
        if a.exact_source:
            source=a.exact_source
            if study.digest(json.loads((source/"manifest.json").read_text()))!=study.digest(plan_data):
                raise RuntimeError("Exact source plan/code/solver mismatch")
            for j in jobs:
                if j[1]!="MILP" or j in done:continue
                f=source/"jobs"/(job_id(j)+".json")
                if f.exists():
                    row=json.loads(f.read_text());check=row.pop("checksum")
                    if check!=study.digest(row):raise ValueError("Exact source checksum mismatch")
                    done[j]=validate(row,j,sig)
                    atomic(out/"jobs"/(job_id(j)+".json"),dict(row,checksum=check))
        if a.mode not in ("smoke","smoke-heuristic","summary","exact"):
            for j,r in import_old(a.old,a.seconds,sig,{j:g for j,g in jobs.items() if j not in done}).items():
                if j not in done:
                    validate(r,j,sig);atomic(out/"jobs"/(job_id(j)+".json"),dict(r,checksum=study.digest(r)));done[j]=r
        report(out,done,jobs)
        if a.mode=="summary":return
        first=[j for j in jobs if j[0][1]=="base" and j[0][0] in PILOT and j[2]==0]
        pending=[j for j in jobs if j not in done]
        if a.mode=="pilot":pending=[j for j in first if j not in done]
        elif a.mode=="heuristic":pending=[j for j in pending if j[1]!="MILP"]
        elif a.mode=="exact":pending=[j for j in pending if j[1]=="MILP"]
        else:
            # Pilot, central results, ablation, sensitivity, scale, exact.
            rank={"main":0,"sequential":1,"ablation":2,"battery":3,"cooperation":4,"scale":5,"long_budget":6,"exact":7}
            pending.sort(key=lambda j:(j not in first,min(rank.get(g,0) for g in jobs[j]),j[0][0],j[2]))
        print(f"{out} | {len(done)}/{len(jobs)} validated | {len(pending)} pending | {a.workers} workers",flush=True)
        exact_pending=[j for j in pending if j[1]=="MILP"]
        cpu_budget=sum(j[3] for j in pending if j[1]!="MILP")
        mip_budget=sum(j[3] for j in exact_pending)
        print(f"Remaining budget: {cpu_budget/3600:.2f} CPU-hours + {mip_budget/3600:.2f} serial MILP hours; ideal allocated time {cpu_budget/a.workers/3600+mip_budget/3600:.2f} h (excludes overhead)",flush=True)
        pending=[j for j in pending if j[1]!="MILP"]
        if pending:
            with ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context("spawn")) as pool:
                # Bounded batches keep progress and disk state current.
                for begin in range(0,len(pending),a.workers*2):
                    batch=pending[begin:begin+a.workers*2]
                    fs={pool.submit(one,j,sig,a.solver):j for j in batch}
                    for f in as_completed(fs):
                        j=fs[f];r=validate(f.result(),j,sig);done[j]=r
                        atomic(out/"jobs"/(job_id(j)+".json"),dict(r,checksum=study.digest(r)))
                        val=r.get("final",{}).get("makespan",r.get("exact",{}).get("makespan"))
                        print(f"[{len(done)}/{len(jobs)}] {job_id(j)}: {val} | CPU {r.get('solver_cpu_s','MIP wall')}",flush=True)
                    report(out,done,jobs)
        for j in exact_pending:
            print(f"MILP start | {job_id(j)} | {a.solver}",flush=True)
            r=validate(one(j,sig,a.solver),j,sig);done[j]=r
            atomic(out/"jobs"/(job_id(j)+".json"),dict(r,checksum=study.digest(r)))
            print(f"[{len(done)}/{len(jobs)}] {job_id(j)}: {r['exact']['makespan']} bound={r['exact']['bound']}",flush=True)
            report(out,done,jobs)
        report(out,done,jobs)
if __name__=="__main__": main()
