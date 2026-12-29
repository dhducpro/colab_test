"""IJCAI experimental TSR extensions; original battery_main is untouched.

Exactness of joint_split applies to the cut score with independent screened
options, not to the subsequently repaired global schedule or to full TSR.
"""
from itertools import groupby
from time import process_time
from math import inf
from contextlib import contextmanager
import methods
from pdpcr import battery_moves as bm
from vendor.battery_warehouse import ts_battery as ts

def options(inst, ev, task, tail, head, kind, used):
    """All legal, locally battery-screened splits of ONE crossing flow unit."""
    if not inst.integrated:
        x = bm._split(inst, ev, task, tail, head, kind, used)
        return [x] if x is not None else []
    sink, t, c = inst.n+1, inst.t, inst.c
    Q = inst.Q + ts.ENERGY_TOLERANCE
    result = []
    for pre in ("N","R"):
        if pre == "R" and (tail == 0 or used+t[tail][sink] > Q):
            continue
        e = (used+t[tail][task] if pre == "N" else t[0][task])+c[task]
        if e+t[task][sink] > Q:
            continue
        for post in ("N","R"):
            if kind == "R" and pre == post == "N":
                continue # retain original recharge on at least one leg
            if post == "R":
                if head == sink or t[0][head]+c[head]+t[head][sink] > Q:
                    continue
            elif e+t[task][head]+c[head]+t[head][sink] > Q:
                continue
            result.append(bm.Split(tail,head,kind,pre,post,
                ev.z[tail]+ts.dur(inst,tail,task,pre),
                ts.dur(inst,task,head,post)+ev.tau[head]))
    return result

def joint_split(groups, required):
    """Min max(A)+max(B), choosing r DISTINCT flow units, one option each.
    Sweep A thresholds; maintain smallest eligible B of each unit, then
    choose r smallest B. O(K log K + K*m log m), K total options, m units.
    """
    if required < 1 or len(groups) < required:
        return None
    entries = sorted(((s.arrival, i, s) for i, g in enumerate(groups) for s in g),
                     key=lambda x: (x[0],x[1],x[2].continuation))
    eligible, best = {}, None
    for a, batch in groupby(entries, key=lambda x:x[0]):
        for _, i, s in batch:
            old = eligible.get(i)
            if old is None or (s.continuation,s.arrival) < (old.continuation,old.arrival):
                eligible[i] = s
        if len(eligible) < required:
            continue
        chosen = sorted(eligible.values(),key=lambda s:(s.continuation,s.arrival))[:required]
        score = max(s.arrival for s in chosen)+max(s.continuation for s in chosen)
        if best is None or score < best[0]:
            best = score, chosen
    return best

def joint_reinsert(inst, residual, task, rng, deadline, excluded_signatures=()):
    if process_time() >= deadline:
        return None
    finalized = ts.finalize(inst,residual)
    if finalized is None:
        return None
    residual, ev, routes = finalized
    energy = bm._energy_by_arc(inst,routes)
    out, incoming = residual
    order = [v for v in ev.order if v in (0,inst.n+1) or out[v]]
    crossing, ranked, seen = {}, [], set()
    for tail in order[:-1]:
        if process_time() >= deadline:
            return None
        for p, kd in incoming[tail]:
            crossing.pop((p,tail,kd),None)
        for h,kd in out[tail]:
            arc=(tail,h,kd)
            crossing[arc] = [options(inst,ev,task,*arc,u) for u in energy[arc]]
        result=joint_split([g for groups in crossing.values() for g in groups],inst.r[task])
        if result is None:
            continue
        val, chosen=result
        key=tuple(sorted((s.tail,s.head,s.kind,s.to_task,s.from_task) for s in chosen))
        if key not in seen:
            seen.add(key); ranked.append((val,rng.random(),chosen))
    best=None
    for _,_,chosen in sorted(ranked,key=lambda x:x[:2])[:3]:
        if process_time() >= deadline:
            break
        trial=ts.copy(residual)
        for s in chosen:
            ts.add(trial,s.tail,s.head,s.kind,-1)
            ts.add(trial,s.tail,task,s.to_task,1)
            ts.add(trial,task,s.head,s.from_task,1)
        result=ts.finalize(inst,trial)
        if (result is not None and bm._signature(result[0]) not in excluded_signatures
                and (best is None or result[1].cmax < best[1].cmax)):
            best=result
    return best

def sync_destroy(inst, solution, ev, rng, max_candidates, deadline, *, allow_pairs=True):
    """Rank task bottlenecks using downstream criticality, coalition waiting,
    and delay on incoming recharges. Half of samples retain critical focus."""
    sink=inst.n+1
    critical=sorted({v for i,j,k in ev.crit for v in (i,j) if 0<v<sink})
    charge=sorted({v for i,j,k in ev.crit if k=="R" for v in (i,j) if 0<v<sink})
    if not critical: return
    tasks=list(range(1,sink))
    scale=max(1.,sum(inst.c[1:sink])/inst.n)
    weights=[]
    for j in tasks:
        lag=sum(f*max(0.,ev.z[j]-ev.z[i]-ts.dur(inst,i,j,k))
                for (i,k),f in solution[1][j].items())/inst.r[j]
        delay=sum(f*max(0.,ts.dur(inst,i,j,k)-ts.dur(inst,i,j,"N"))
                  for (i,k),f in solution[1][j].items())/inst.r[j]
        slack=max(0.,ev.cmax-ev.z[j]-ev.tau[j])
        weights.append((1+(lag+delay)/scale)/(1+slack/scale))
    seen={bm._signature(solution)}
    for attempt in range(max_candidates):
        if process_time()>=deadline: return
        first=(rng.choice(charge or critical) if attempt%2==0 else
               rng.choices(tasks,weights=weights,k=1)[0])
        residual=bm._bypass(solution,first,sink,rng)
        if allow_pairs and inst.n>1 and attempt%2==1:
            adjacent=sorted({v for row in (solution[0][first],solution[1][first])
                             for v,_ in row if 0<v<sink})
            pool=adjacent or [j for j in tasks if j!=first]
            second=rng.choices(pool,weights=[weights[j-1] for j in pool],k=1)[0]
            residual=bm._bypass(residual,second,sink,rng)
            if rng.random()<.5: first,second=second,first
            partial=bm._reinsert(inst,residual,first,rng,deadline)
            if partial is None: continue
            residual,first=partial[0],second
        restored=bm._reinsert(inst,residual,first,rng,deadline,seen)
        if restored is None: continue
        signature=bm._signature(restored[0])
        if signature not in seen:
            seen.add(signature); yield restored[0]

@contextmanager
def variant(joint=False,sync=False,sequential=False):
    """Scoped patches in a single worker; restore baseline even on exception."""
    old_reinsert, old_destroy, old_toggle=bm._reinsert,methods.destroy_repair_candidates,ts.toggle_moves
    try:
        if joint: bm._reinsert=joint_reinsert
        if sync: methods.destroy_repair_candidates=sync_destroy
        if sequential: ts.toggle_moves=lambda *args: []
        yield
    finally:
        bm._reinsert=old_reinsert
        methods.destroy_repair_candidates=old_destroy
        ts.toggle_moves=old_toggle
