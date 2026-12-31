"""Matched 300s pilot, screened vs no-hard-screening search.
No existing output overwritten. Same constructor, seed, CPU budget, original TSR
search, repair and charge polish; only reinsertion policy changes.
"""
import argparse,json,sys,math
from pathlib import Path
from collections import defaultdict,Counter
from contextlib import contextmanager
from time import process_time
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from unscreened_pilot import expand,bm,ts,reinsert,e,to_vendor
import run_cert as prior
v,D,CURRENT=prior.v,prior.D,prior.CURRENT
old=prior.old
ROOT=Path(__file__).resolve().parent
SIG=D([prior.SIG,{p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))}])
METHODS=('Bound-TSR','No-hard-screen')
@contextmanager
def arm(wide,stats):
    orig=bm._reinsert
    def f(inst,residual,task,rng,deadline,excluded_signatures=()):
        b=reinsert(inst,ts.copy(residual),task,rng,deadline,excluded_signatures,stats=stats)
        if not wide or process_time()>=deadline:return b
        best,s=expand(inst,residual,task,excluded_signatures,b,deadline)
        for k in ('repairs','expanded_nodes','pruned_partial_nodes','expanded_cpu_s','certified'):
            stats['wide_'+k]+=s.get(k,0)
        stats['wide_calls']+=1
        if b is not None and best is not None and best[1].cmax<b[1].cmax-1e-7:stats['wide_improved']+=1
        return best
    bm._reinsert=f
    try:yield
    finally:bm._reinsert=orig
def one(job):
    c,m,seed,b=job;stats=Counter()
    with arm(m==METHODS[1],stats):
        r=e.one((c,'TSR',seed,b),SIG)
    r.update(job=job,method=m);r['stats']['reinsertion_audit']=dict(stats)
    return e.validate(r,job,SIG)
def plan(mode):
    if mode=='smoke':return {('noscreen',('lc103','base',0),0,3.):METHODS}
    return {('noscreen',(n,'base',0),s,300.):METHODS for n in e.LONG_CASES for s in range(3)}
def report(out,blocks,rows):
    import pandas as pd
    rr=[];complete=0
    for block,ms in blocks.items():
        opt=old.selected(block,ms,rows)
        if opt is None:continue
        complete+=1;key,pair=opt
        _,c,s,b=block
        for m,r in pair.items():
            rr.append(dict(case=e.cid(c),seed=s,method=m,cpu_model=key[0],makespan=r['final']['makespan'],initial_hash=r['initial_hash'],cpu_s=r['solver_cpu_s'],iterations=r['iterations'],**r['stats']['reinsertion_audit']))
    df=pd.DataFrame(rr);df.to_csv(out/'runs.csv',index=False)
    if not df.empty:
        expected=defaultdict(set)
        for _,c,s,b in blocks:expected[e.cid(c)].add(s)
        have=[c for c,z in df.groupby('case') if set(z.seed)==expected[c]]
        agg=df[df.case.isin(have)].groupby(['case','method']).makespan.mean().unstack()
        if not agg.empty:
            agg['gain_pct']=100*(agg[METHODS[0]]-agg[METHODS[1]])/agg[METHODS[0]]
            agg.to_csv(out/'case_comparison.csv')
            x=agg.gain_pct
            e.atomic(out/'summary.json',dict(cases=len(x),mean_gain_pct=float(x.mean()),wins=int((x>1e-8).sum()),ties=int((x.abs()<=1e-8).sum()),losses=int((x< -1e-8).sum())))
    st=dict(complete=complete==len(blocks),blocks_complete=complete,blocks_total=len(blocks))
    e.atomic(out/'progress.json',st);print(st,flush=True)
    return st
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['smoke','pilot'],default='pilot');p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    assert 1<=a.workers<=8
    out=a.out/a.mode;out.mkdir(parents=True,exist_ok=True)
    blocks=plan(a.mode);rows=defaultdict(dict);planned={(c,m,s,b) for (_,c,s,b),ms in blocks.items() for m in ms}
    with e.Lease(out):
        mf=out/'manifest.json';manifest=dict(signature=SIG,blocks=[dict(block=k,methods=ms) for k,ms in blocks.items()])
        if mf.exists() and D(json.loads(mf.read_text()))!=D(manifest):raise ValueError('Source or plan changed; use new output')
        if not mf.exists():e.atomic(mf,manifest)
        for d in (out/'jobs').glob('*'):
            for j in planned:
                f=d/(e.job_id(j)+'.json')
                if f.exists():
                    r=v.loadfile(f,j,SIG);rows[j][v.envkey(r)]=dict(r,_origin='No-screen pilot')
        todo=set()
        for block,ms in blocks.items():
            if old.selected(block,ms,rows):continue
            _,c,s,b=block
            todo.update((c,m,s,b) for m in ms if CURRENT not in rows.get((c,m,s,b),{}))
        todo=sorted(todo,key=lambda j:(j[0],j[2],j[1]))
        print('Remaining',len(todo),'CPU hours',sum(j[3] for j in todo)/3600,flush=True)
        dest=out/'jobs'/D(CURRENT)[:16];done=0
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context('spawn')) as pool:
            for i in range(0,len(todo),a.workers*2):
                fs={pool.submit(one,j):j for j in todo[i:i+a.workers*2]}
                for f in as_completed(fs):
                    j=fs[f];r=e.validate(f.result(),j,SIG)
                    v.save(dest/(e.job_id(j)+'.json'),r);rows[j][CURRENT]=dict(r,_origin='No-screen pilot')
                    done+=1;print(f'[{done}/{len(todo)}] {e.job_id(j)} Cmax={r["final"]["makespan"]:.4f}',flush=True)
                report(out,blocks,rows)
        if not report(out,blocks,rows)['complete']:raise RuntimeError('Unmatched block. Check hardware and seed.')
if __name__=='__main__':main()
