"""Ablations of the ORIGINAL battery-aware TSR. No changes to V5 source."""
from contextlib import contextmanager
from time import process_time
import methods
from pdpcr import battery_moves as bm
from vendor.battery_warehouse import ts_battery as ts

ARMS = ('TSR-basic','TSR-charging','DR-time-only','DR-greedy','TSR')

def simple_reinsert(inst,residual,task,rng,deadline,excluded_signatures=(),*,energy_aware):
    """Same cuts, destroy operator, three-candidate budget, and final repair.
    time-only: preserve original recharge on a legal leg, rank using travel/time
    without energy screening. Shared finalize adds necessary recharges.
    greedy: same screened split options as full TSR, choose r smallest A+B
    and rank cuts by sum(A+B), NOT synchronized max(A)+max(B).
    """
    if process_time()>=deadline:return None
    fin=ts.finalize(inst,residual)
    if fin is None:return None
    residual,ev,routes=fin
    energy=bm._energy_by_arc(inst,routes) if energy_aware else None
    out,incoming=residual;crossing={};ranked=[];seen=set();sink=inst.n+1
    for tail in [v for v in ev.order if v in (0,sink) or out[v]][:-1]:
        if process_time()>=deadline:return None
        for p,k in incoming[tail]:crossing.pop((p,tail,k),None)
        for head,kind in out[tail]:
            arc=tail,head,kind
            if energy_aware:
                crossing[arc]=[s for u in energy[arc] if (s:=bm._split(inst,ev,task,*arc,u)) is not None]
            else:
                # Do not delete a pre-existing recharge; repair decides any additional ones.
                before='R' if kind=='R' and tail!=0 else 'N'
                after='R' if kind=='R' and before=='N' and head!=sink else 'N'
                s=bm.Split(tail,head,kind,before,after,ev.z[tail]+ts.dur(inst,tail,task,before),ts.dur(inst,task,head,after)+ev.tau[head])
                crossing[arc]=[s]*out[tail][head,kind]
        units=[s for group in crossing.values() for s in group]
        if len(units)<inst.r[task]:continue
        chosen=sorted(units,key=lambda s:(s.arrival+s.continuation,s.arrival,s.tail,s.head,s.kind))[:inst.r[task]]
        key=tuple(sorted((s.tail,s.head,s.kind,s.to_task,s.from_task) for s in chosen))
        if key not in seen:
            seen.add(key);ranked.append((sum(s.arrival+s.continuation for s in chosen),rng.random(),chosen))
    best=None
    for _,_,chosen in sorted(ranked,key=lambda x:x[:2])[:3]:
        if process_time()>=deadline:break
        trial=ts.copy(residual)
        for s in chosen:
            ts.add(trial,s.tail,s.head,s.kind,-1)
            ts.add(trial,s.tail,task,s.to_task,1)
            ts.add(trial,task,s.head,s.from_task,1)
        fin=ts.finalize(inst,trial)
        if fin is not None and bm._signature(fin[0]) not in excluded_signatures and (best is None or fin[1].cmax<best[1].cmax):best=fin
    return best

@contextmanager
def arm(method):
    old=(methods.destroy_repair_candidates,ts.toggle_moves,bm._reinsert)
    try:
        if method in ('TSR-basic','TSR-charging'):
            methods.destroy_repair_candidates=lambda *a,**k: ()
        if method=='TSR-basic':ts.toggle_moves=lambda *a,**k: ()
        if method in ('DR-time-only','DR-greedy'):
            bm._reinsert=lambda *a,**k:simple_reinsert(*a,**k,energy_aware=method=='DR-greedy')
        yield
    finally:
        methods.destroy_repair_candidates,ts.toggle_moves,bm._reinsert=old
