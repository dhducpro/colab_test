"""Research pilot: remove hard screening from a fixed-order insertion neighborhood.
Warm-start with the original screened candidate (not used to exclude any candidate).
All legal split modes retaining an old recharge, all coalitions, all cuts are searched
by a best-first tree using a lower bound on partial selections. Local certification only.
Outputs do not modify any previous benchmark. AI-assisted research code.
"""
import sys, math, random, itertools, heapq, argparse, csv, json
from pathlib import Path
from time import process_time
from collections import Counter
from statistics import mean
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'robot_ijcai_cert'))
from run_cert import e
from cert_search import reinsert
from oracle import oracle
from pdpcr import battery_moves as bm
from pdpcr.battery import to_vendor
from vendor.battery_warehouse import ts_battery as ts
import methods

def cuts(inst,residual,ev,task):
    out,inc=residual; crossing=[];sink=inst.n+1
    for tail in [x for x in ev.order if x in (0,sink) or out[x]][:-1]:
        crossing=[x for x in crossing if x[1]!=tail]
        for (head,k),count in out[tail].items():crossing.extend([(tail,head,k)]*count)
        assert len(crossing)==inst.m
        opts=[]
        for i,h,k in crossing:
            options=[]
            for a,b in itertools.product(('N','R'),repeat=2):
                if (a=='R' and i==0) or (b=='R' and h==sink) or (k=='R' and a==b=='N'):continue
                options.append((i,h,k,a,b,ev.z[i]+ts.dur(inst,i,task,a),ts.dur(inst,task,h,b)+ev.tau[h]))
            assert options
            opts.append(options)
        # For any q remaining units, the q-th smallest per-unit minimum arrival
        # and continuation are separately valid lower bounds on the two maxima.
        amin=[sorted(min(o[5] for o in unit) for unit in opts[j:]) for j in range(len(opts)+1)]
        bmin=[sorted(min(o[6] for o in unit) for unit in opts[j:]) for j in range(len(opts)+1)]
        yield opts,amin,bmin

def expand(inst,raw,task,excluded,incumbent,deadline):
    start=process_time()
    r=ts.finalize(inst,ts.copy(raw))
    if r is None:raise ValueError('Residual not a DAG')
    residual,ev,_=r
    require=inst.r[task];m=inst.m
    best=incumbent
    U=best[1].cmax if best is not None else math.inf
    data=list(cuts(inst,residual,ev,task));heap=[];serial=itertools.count()
    stats=Counter()
    def push(c,startidx,selected,A,B):
        nonlocal U
        q=require-len(selected)
        if m-startidx<q:return
        _,aa,bb=data[c]
        lb=max(ev.cmax,max(A,aa[startidx][q-1])+max(B,bb[startidx][q-1])) if q else max(ev.cmax,A+B)
        if lb>=U-1e-9:
            stats['pruned_partial_nodes']+=1
            return
        heapq.heappush(heap,(lb,-len(selected),next(serial),c,startidx,selected,A,B))
        stats['queued_nodes']+=1
    for c in range(len(data)):push(c,0,(),0.,0.)
    seen=set()
    while heap:
        if heap[0][0]>=U-1e-9:break
        if process_time()>=deadline:break
        lb,_,_,c,startidx,chosen,A,B=heapq.heappop(heap);stats['expanded_nodes']+=1
        q=require-len(chosen)
        if q:
            options,_,_=data[c]
            # Complete one child expansion atomically before checking deadline.
            for i in range(startidx,m-q+1):
                for s in options[i]:
                    push(c,i+1,chosen+(s,),max(A,s[5]),max(B,s[6]))
        else:
            key=tuple(sorted(s[:5] for s in chosen))
            if key in seen:continue
            seen.add(key)
            trial=ts.copy(residual)
            for i,h,k,a,b in key:
                ts.add(trial,i,h,k,-1);ts.add(trial,i,task,a,1);ts.add(trial,task,h,b,1)
            # Exact pre-repair identity and bound verified on every repaired leaf.
            pre=ts.evaluate(inst,trial)
            if pre is None or not math.isclose(pre.cmax,lb,abs_tol=1e-6,rel_tol=0):raise AssertionError((pre.cmax if pre else None,lb))
            t=process_time();r=ts.finalize(inst,trial)
            stats['repair_cpu_s']+=process_time()-t;stats['repairs']+=1
            if r is not None:
                if r[1].cmax<lb-1e-6:raise AssertionError('Nonmonotone repair')
                if bm._signature(r[0]) not in excluded and r[1].cmax<U:
                    best=r;U=r[1].cmax
    # All pruned nodes had lower bound >= an earlier incumbent, hence >= current U.
    # If no incumbent exists, no normalized optimality gap can be reported.
    L=min(U,heap[0][0]) if heap else U
    stats['expanded_cpu_s']=process_time()-start
    stats['open_nodes']=len(heap)
    stats['certified']=int(best is not None and U-L<=1e-7)
    stats['lower_bound']=L if math.isfinite(L) else None
    stats['gap_pct']=100*max(0,U-L)/max(U,1e-12) if best is not None else None
    return best,dict(stats)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--medium-seconds',type=float,default=0.5);ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    small=sorted({j[0] for j in e.plan(300,3600,120,600,300) if j[0][1]=='small'})
    med=[(n,'base',0) for n in e.LONG_CASES]
    rows=[];fields=None
    for c in (small[:1]+med[:1] if a.smoke else small+med):
        ins,q,theta=e.make_case(c);inst=to_vendor(ins,q,theta);inst.integrated=True
        for seed in range(1 if a.smoke else 3):
            rng=random.Random(seed);sol,ev,_=methods.calvo_adapted(inst)
            for call in range(1 if a.smoke else 4):
                task=rng.choice(sorted({v for i,h,k in ev.crit for v in (i,h) if 0<v<inst.n+1}))
                residual=bm._bypass(sol,task,inst.n+1,rng);excluded=[bm._signature(sol)]
                start=process_time();deadline=math.inf if c[1]=='small' else start+a.medium_seconds
                ba=Counter()
                b=reinsert(inst,ts.copy(residual),task,rng,deadline,excluded,stats=ba)
                baseline_cpu=process_time()-start
                full,st=expand(inst,residual,task,excluded,b,deadline)
                elapsed=baseline_cpu+st['expanded_cpu_s']
                U=full[1].cmax if full else None;B=b[1].cmax if b else None
                O=None
                if c[1]=='small':
                    truth,n,_=oracle(inst,ts.copy(residual),task,excluded);O=truth[1].cmax if truth else None
                    if (U is None)!=(O is None) or (U is not None and (abs(U-O)>1e-6 or not st['certified'])):
                        raise AssertionError(('oracle mismatch',c,seed,call,U,O,st))
                if B is not None:assert U is not None and U<=B+1e-7
                row=dict(case=e.cid(c),kind=c[1],seed=seed,call=call,task=task,screened_best=B,unscreened_best=U,oracle_best=O,improvement_pct=100*(B-U)/B if B and U is not None else None,screened_cpu_s=baseline_cpu,total_cpu_s=elapsed,screened_repairs=ba['candidate_repairs'],extra_repairs=st.get('repairs',0),nodes=st.get('expanded_nodes',0),pruned=st.get('pruned_partial_nodes',0),open_nodes=st['open_nodes'],certified=st['certified'],local_lower_bound=st['lower_bound'],local_gap_pct=st['gap_pct'])
                rows.append(row)
                # Evolve sample states using the original algorithm, not the experimental arm.
                if b:sol,ev,_=b
        print(c,'calls',len(rows),flush=True)
    with (a.out/'unscreened_calls.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary=[]
    for kind in sorted({r['kind'] for r in rows}):
        arows=[r for r in rows if r['kind']==kind];valid=[r for r in arows if r['improvement_pct'] is not None]
        summary.append(dict(kind=kind,calls=len(arows),valid_pairs=len(valid),strict_better=sum(r['improvement_pct']>1e-8 for r in valid),mean_gain_pct=mean(r['improvement_pct'] for r in valid) if valid else None,max_gain_pct=max((r['improvement_pct'] for r in valid),default=None),certified=sum(r['certified'] for r in arows),mean_screened_cpu_s=mean(r['screened_cpu_s'] for r in arows),mean_total_cpu_s=mean(r['total_cpu_s'] for r in arows)))
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
