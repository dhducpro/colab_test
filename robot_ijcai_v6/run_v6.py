"""Resume V5 without editing it, add targeted TSR ablations and paper-ready reports."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import argparse,sys,json,math,subprocess,random
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'robot_ijcai'))
import experiment as e
from ablation import arm,ARMS
from pdpcr.core import Instance
from pdpcr.battery import verify_routes
original_case=e.make_case

def make_case(case):
    if case[1]!='fleet':return original_case(case)
    name,_,fleet=case; ins,q,theta=original_case((name,'base',0))
    return Instance(name,fleet,[fleet]+ins.requirements[1:-1]+[fleet],ins.processing,ins.travel),q,theta
e.make_case=make_case
D=e.study.digest
OLD_SIG=D([e.signature(),'gurobi'])
SIG=D([e.signature(),{p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))}])
LABEL={'TSR':'TSR-BR','Proposed':'Legacy-Joint-Sync','Joint':'Legacy-Joint','Sync':'Legacy-Sync'}
def label(m):return LABEL.get(m,m)
def envkey(r):
    v=r.get('environment',{});return tuple(str(v.get(k,'unknown')) for k in ('cpu','python','numpy','platform'))
CURRENT=(e.study.cpu_model(),e.study.platform.python_version(),e.study.numpy.__version__,sys.platform)
def canonical(case):return (case[0],'base',0) if case[1]=='fleet' and case[2]==10 else case

def plan(smoke=False):
    blocks={}
    def add(g,c,s,b,ms):blocks[g,c,s,float(b)]=tuple(ms)
    if smoke:
        add('ablation',('lc102','base',0),0,3,ARMS);add('fleet',('lc102','fleet',5),0,3,('TSR','ALNS','GA'));return blocks
    for n in e.NAMES:
        c=(n,'base',0)
        for s in range(5):
            add('main',c,s,300,('TSR','GA','ALNS','Proposed'))
            add('sequential',c,s,300,('TSR','Sequential'))
            add('ablation',c,s,300,ARMS)
            if n in e.LONG_CASES:add('long_budget',c,s,600,('TSR','GA','ALNS','Proposed'))
        if n in e.ABLATION:
            for s in range(3):add('legacy_extensions',c,s,120,('TSR','Joint','Sync','Proposed'))
        if n in e.PILOT:
            for s in range(3):
                for level in (1.05,1.15,1.6):
                    c=(n,'base',0) if level==1.15 else (n,'battery',level)
                    add('battery',c,s,120,('TSR','DR-time-only','DR-greedy','Sequential','Proposed'))
                for level in (.2,.5,.8):add('cooperation',(n,'cooperation',level),s,120,('TSR','DR-time-only','DR-greedy','Proposed'))
        if n in e.LONG_CASES:
            for s in range(3):
                for fleet in (5,10,15,20):add('fleet',(n,'fleet',fleet),s,300,('TSR','ALNS','GA'))
    for n in e.SCALING:
        for size in (200,300):
            for s in range(3):add('scale',(n,'scale',size),s,300,('TSR','ALNS','GA'))
    for j,groups in e.plan(300,3600,120,600,300).items():
        c,m,s,b=j
        if m=='TSR' and 'exact' in groups:add('small',c,s,b,('TSR','Proposed'))
    return blocks

def one(j):
    c,m,s,b=j
    print('V6 START',e.job_id(j),flush=True)
    if m in ARMS and m!='TSR':
        with arm(m):r=e.one((c,'TSR',s,b),SIG)
        r.update(job=j,method=m)
    else:r=e.one(j,SIG)
    if m=='Sequential':r['environment']=dict(zip(('cpu','python','numpy','platform'),CURRENT))
    return e.validate(r,j,SIG)

def loadfile(path,j,sig):
    r=json.loads(path.read_text());check=r.pop('checksum')
    if check!=D(r):raise ValueError(f'Checksum failure: {path}')
    return e.validate(r,j,sig)
def save(path,row):
    path.parent.mkdir(parents=True,exist_ok=True);e.atomic(path,dict(row,checksum=D(row)))
def old_rows(base):
    jobs=e.plan(300,3600,120,600,300)
    expected=dict(signature=OLD_SIG,exact_solver='gurobi',jobs=[dict(job=j,groups=g) for j,g in jobs.items()])
    if not (base/'manifest.json').is_file():raise FileNotFoundError(f'V5 not found: {base}')
    if D(json.loads((base/'manifest.json').read_text()))!=D(expected):raise ValueError('V5 manifest mismatch; do not silently reuse data. Check repository revision and path.')
    done={};bad=[]
    for j in jobs:
        f=base/'jobs'/(e.job_id(j)+'.json')
        if f.exists():
            try:done[j]=loadfile(f,j,OLD_SIG)
            except Exception as exc:bad.append(dict(job=e.job_id(j),error=str(exc)))
    print(f'V5 read-only: {len(done)}/{len(jobs)} independently validated; {len(bad)} invalid',flush=True)
    return done,bad

def candidates(block,methods,rows):
    g,c,s,b=block;jobs=[(canonical(c),m,s,b) for m in methods]
    keys={env for j in jobs for env in rows.get(j,{}) if 'unknown' not in env}
    # Sequential V5 stores CPU-only metadata; allow it only with matching V5 CPU.
    for key in sorted(keys,key=lambda x:(not all(rows.get(j,{}).get(x,{}).get('_origin')=='V5' for j in jobs if j[1]!='Sequential'),x)):
        found={}
        for j in jobs:
            r=rows.get(j,{}).get(key)
            if r is None and j[1]=='Sequential':
                r=next((v for k,v in rows.get(j,{}).items() if k[0]==key[0] and k[1:]==('unknown',)*3 and v.get('_origin')=='V5'),None)
            if r is not None:found[j[1]]=r
        if len(found)==len(jobs) and len({r['initial_hash'] for r in found.values()})==1:
            if any('unknown' in envkey(r) for r in found.values()) and any(r['_origin']!='V5' for r in found.values()):continue
            yield key,found

def exact_one(j,initial):
    print('HiGHS START',e.job_id(j),flush=True)
    c,_,_,b=j;ins,q,theta=make_case(c)
    payload=dict(instance=vars(ins),q=q,theta=theta,seconds=b,initial_routes=initial)
    p=subprocess.run([sys.executable,str(ROOT/'exact_highs.py')],input=json.dumps(payload),text=True,capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr[-4000:]+p.stdout[-1000:])
    x=json.loads(p.stdout.strip().splitlines()[-1]);r=dict(job=j,signature=SIG,n=ins.n,robots=ins.robots,q=q,theta=theta,input_hash=D(vars(ins)),exact=x)
    return e.validate(r,j,SIG)

def table(out,name,rows):
    if isinstance(rows,pd.DataFrame):df=rows
    else:df=pd.DataFrame(rows)
    df.to_csv(out/name,index=False)
    return df

def report(out,blocks,rows,exact,bad):
    records=[];aud=[];curves=[];coverage=[];bounds={}
    for block,ms in blocks.items():
        g,c,s,b=block;opt=next(candidates(block,ms,rows),None)
        audit=dict(group=g,case=e.cid(c),seed=s,budget_s=b,complete=bool(opt))
        if opt is None:aud.append(audit);continue
        key,rr=opt;audit.update(cpu=key[0],python=key[1],numpy=key[2],platform=key[3],full_metadata=all('unknown' not in envkey(r) for r in rr.values()),origins=';'.join(sorted({r['_origin'] for r in rr.values()})))
        aud.append(audit)
        common=max((r['trace'][0][0] for r in rr.values() if r.get('trace')),default=0)
        if c not in bounds:
            ins,_,_=make_case(c);bounds[c]=max(sum(r*p for r,p in zip(ins.requirements[1:-1],ins.processing[1:-1]))/ins.robots,max(ins.processing[1:-1]))
        lb=bounds[c]
        for m,r in rr.items():
            v=r['final'];initial=r['initial']['makespan'];
            if lb>v['makespan']+1e-5:raise ValueError('Invalid lower bound')
            base=dict(group=g,case=e.cid(c),base=c[0],kind=c[1],level=(1.15 if g=='battery' and c[1]=='base' else c[2]),method=label(m),seed=s,budget_s=b,robots=r['robots'],tasks=r['n'],cpu_model=key[0])
            records.append(dict(**base,origin=r['_origin'],makespan=v['makespan'],initial=initial,lower_bound=lb,lb_gap_pct=100*(v['makespan']/lb-1),waiting=v['wait'],energy=v['total_energy'],recharges=v['recharges'],cpu_s=r['solver_cpu_s'],iterations=r['iterations'],initial_hash=r['initial_hash']))
            ev=r.get('trace') or []
            if not ev:continue
            # Anytime is defined only for trace methods; no fabricated Sequential trace.
            for t in (10,30,60,120,300,600):
                if not common<t<=b:continue
                pts=[(x[0],x[2]) for x in ev if x[0]<=t];prior=[v for time,v in pts if time<=common]
                if not prior:continue
                val=min(prior);prev=common;area=0.
                for time,vv in pts:
                    if time<=common:continue
                    area+=(time-prev)*val;prev=time;val=min(val,vv)
                area+=(t-prev)*val
                curves.append(dict(**base,checkpoint=t,normalized_makespan=val/initial,normalized_auc=area/((t-common)*initial)))
                for target in (5,10,20):
                    hit=next((time for time,vv in pts if vv<=initial*(1-target/100)+1e-8),None)
                    coverage.append(dict(**base,checkpoint=t,target_pct=target,attained=hit is not None,time_to_target=hit))
    table(out,'hardware_audit.csv',aud);table(out,'invalid_v5.csv',bad)
    df=table(out,'runs.csv',records);curve=table(out,'anytime_runs.csv',curves);cov=table(out,'target_runs.csv',coverage)
    tests=[];comparisons=[];gaps=[]
    if not df.empty:
        expected=defaultdict(set)
        for g,c,s,b in blocks:expected[g,e.cid(c)].add(s)
        complete=[(g,c) for (g,c),z in df.groupby(['group','case']) if set(z.seed)==expected[g,c]]
        f=df.set_index(['group','case']);f=f.loc[f.index.isin(complete)].reset_index()
        ag=f.groupby(['group','case','base','kind','level','robots','tasks','method','budget_s'],as_index=False).agg(mean=('makespan','mean'),best=('makespan','min'),std=('makespan','std'),seeds=('seed','nunique'),waiting=('waiting','mean'),energy=('energy','mean'),recharges=('recharges','mean'),cpu_s=('cpu_s','mean'),iterations=('iterations','mean'))
        table(out,'instance_summary.csv',ag)
        for (g,c),z in ag.groupby(['group','case']):
            ref=z[z.method=='TSR-BR']
            if ref.empty:continue
            a=ref.iloc[0]
            for _,r in z.iterrows():
                if r.method=='TSR-BR':continue
                comparisons.append(dict(group=g,case=c,base=r.base,level=r.level,baseline=r.method,baseline_mean=r['mean'],tsr_br_mean=a['mean'],gain_pct=100*(r['mean']-a['mean'])/r['mean']))
        cmp=table(out,'comparisons.csv',comparisons)
        if not cmp.empty:
            # Adjacent comparisons isolate the contribution of each added mechanism.
            step_rows=[];step_tests=[]
            ab=ag[ag.group=='ablation'].pivot(index='case',columns='method',values='mean')
            for left,right in zip(map(label,ARMS[:-1]),map(label,ARMS[1:])):
                if left not in ab or right not in ab:continue
                pair=ab[[left,right]].dropna();gain=100*(pair[left]-pair[right])/pair[left]
                for c,v in gain.items():step_rows.append(dict(case=c,without=left,with_component=right,gain_pct=v))
                v=gain.to_numpy()
                if len(v)==0:continue
                pv=(1. if np.allclose(v,0,atol=1e-8) else float(wilcoxon(v).pvalue)) if len(v)>1 else None
                rng=np.random.default_rng(2027);ci=np.percentile(rng.choice(v,(4000,len(v)),replace=True).mean(axis=1),[2.5,97.5])
                step_tests.append(dict(without=left,with_component=right,instances=len(v),mean_gain_pct=v.mean(),median_gain_pct=np.median(v),ci95_low=ci[0],ci95_high=ci[1],wins=int(sum(v>1e-8)),ties=int(sum(abs(v)<=1e-8)),losses=int(sum(v< -1e-8)),p=pv))
            eligible=sorted([r for r in step_tests if r['p'] is not None],key=lambda r:r['p']);last=0
            for k,r in enumerate(eligible):last=max(last,min(1,(len(eligible)-k)*r['p']));r['p_holm']=last
            table(out,'ablation_steps.csv',step_rows);table(out,'ablation_step_tests.csv',step_tests)
            for (g,m),z in cmp.groupby(['group','baseline']):
                vals=z.gain_pct.to_numpy();infer=g in ('main','sequential','ablation','long_budget','legacy_extensions','small')
                p= (1. if np.allclose(vals,0,atol=1e-8) else float(wilcoxon(vals).pvalue)) if infer and len(vals)>1 else None
                rng=np.random.default_rng(2027);ci=np.percentile(rng.choice(vals,(4000,len(vals)),replace=True).mean(axis=1),[2.5,97.5]) if infer else (None,None)
                tests.append(dict(group=g,baseline=m,instances=len(vals),mean_gain_pct=vals.mean(),median_gain_pct=np.median(vals),ci95_low=ci[0],ci95_high=ci[1],wins=int(sum(vals>1e-8)),ties=int(sum(abs(vals)<=1e-8)),losses=int(sum(vals< -1e-8)),p=p))
            for g in {r['group'] for r in tests}:
                eligible=sorted([r for r in tests if r['group']==g and r['p'] is not None],key=lambda r:r['p']);last=0
                for k,r in enumerate(eligible):last=max(last,min(1,(len(eligible)-k)*r['p']));r['p_holm']=last
            for g,var in [('ablation','baseline'),('main','baseline')]:
                z=cmp[cmp.group==g];
                if not z.empty:
                    ax=z.boxplot(column='gain_pct',by=var,rot=25,grid=False,figsize=(8,4));ax.axhline(0,color='gray');ax.set_title('');ax.figure.suptitle('');ax.set_ylabel('TSR-BR gain (%)');ax.figure.tight_layout()
                    for ext in ('png','pdf'):ax.figure.savefig(out/f'{g}.{ext}',dpi=180)
                    plt.close(ax.figure)
        for g in ('fleet','scale','battery','cooperation'):
            z=ag[ag.group==g]
            if not z.empty:
                piv=z.pivot(index=['case','level'],columns='method',values='mean').dropna();norm=piv.div(piv['TSR-BR'],axis=0);norm=norm.groupby(level='level').mean();table(out,f'{g}_normalized.csv',norm.reset_index())
                ax=norm.plot(marker='o');ax.set_ylabel('Makespan / TSR-BR');ax.figure.tight_layout()
                for ext in ('png','pdf'):ax.figure.savefig(out/f'{g}.{ext}',dpi=180)
                plt.close(ax.figure)
        for _,r in ag[ag.group=='small'].iterrows():
            if r.case not in exact:continue
            x=exact[r.case]['exact'];lb=x.get('bound');ref=x['makespan'] if x.get('optimal') else lb
            if ref is not None and ref>0:
                if r['best']<ref-1e-5:raise ValueError('Heuristic below certified bound')
                gaps.append(dict(case=r.case,method=r.method,solver=x['solver'],reference=ref,reference_type='optimal' if x.get('optimal') else 'lower_bound',mean_gap_pct=100*(r['mean']/ref-1),best_gap_pct=100*(r['best']/ref-1)))
    table(out,'paired_tests.csv',tests);table(out,'exact_gaps.csv',gaps)
    table(out,'milp.csv',[dict(case=c,**{k:v for k,v in r['exact'].items() if k!='routes'}) for c,r in exact.items()])
    for z,fn,metrics,cols in ((curve,'anytime_summary.csv',['normalized_makespan','normalized_auc'],['group','method','checkpoint']),(cov,'target_summary.csv',['attained'],['group','method','checkpoint','target_pct'])):
        if not z.empty:
            per=z.groupby(cols+['case'],as_index=False)[metrics].mean();summary=per.groupby(cols,as_index=False)[metrics].mean();table(out,fn,summary)
            if fn=='anytime_summary.csv':
                for g in ('main','ablation','long_budget'):
                    sub=summary[summary.group==g]
                    if sub.empty:continue
                    for metric in metrics:
                        ax=sub.pivot(index='checkpoint',columns='method',values=metric).plot(marker='o',figsize=(7,4));ax.set_xlabel('CPU seconds');ax.set_ylabel(metric.replace('_',' '));ax.figure.tight_layout()
                        for ext in ('png','pdf'):ax.figure.savefig(out/f'{g}_{metric}.{ext}',dpi=180)
                        plt.close(ax.figure)
    done=sum(a['complete'] for a in aud);progress=dict(blocks_complete=done,blocks_total=len(blocks),exact_complete=len(exact),exact_total=12,complete=done==len(blocks) and len(exact)==12)
    e.atomic(out/'progress.json',progress);print('PROGRESS',progress,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--exact-workers',type=int,default=2);p.add_argument('--mode',choices=('full','summary','smoke'),default='full');p.add_argument('--skip-exact',action='store_true');a=p.parse_args()
    if not 1<=a.workers<=8 or not 1<=a.exact_workers<=a.workers:p.error('invalid workers')
    smoke=a.mode=='smoke';out=a.out/('smoke' if smoke else 'results');out.mkdir(parents=True,exist_ok=True)
    blocks=plan(smoke);rows=defaultdict(dict);exact={};bad=[]
    with e.Lease(out):
        manifest=dict(signature=SIG,old_signature=OLD_SIG,blocks=[dict(block=k,methods=v) for k,v in blocks.items()],exact_solver='highs',exact_seconds=3600)
        mf=out/'manifest.json'
        if mf.exists() and D(json.loads(mf.read_text()))!=D(manifest):raise ValueError('V6 manifest mismatch: use a new output folder for changed protocol')
        if not mf.exists():e.atomic(mf,manifest)
        def insert(j,r,origin):
            r=dict(r,_origin=origin)
            if j[1]=='MILP':exact[e.cid(j[0])]=r
            else:rows[j].setdefault(envkey(r),r)
        if not smoke:
            old,bad=old_rows(a.base)
            # V5 remains completely separate; every imported row has passed checksum and route replay.
            for j,r in old.items():insert(j,r,'V5')
        planned={ (canonical(c),m,s,b) for (g,c,s,b),ms in blocks.items() for m in ms}
        exactjobs=[j for j in e.plan(300,3600,120,600,300) if j[1]=='MILP'] if not smoke else []
        for folder in sorted((out/'jobs').glob('*')):
            if not folder.is_dir():continue
            for j in planned|set(exactjobs):
                path=folder/(e.job_id(j)+'.json')
                if path.exists():insert(j,loadfile(path,j,SIG),'V6')
        pending=set()
        for block,ms in blocks.items():
            if next(candidates(block,ms,rows),None):continue
            g,c,s,b=block
            js=[(canonical(c),m,s,b) for m in ms]
            for j in js:
                if CURRENT not in rows.get(j,{}):pending.add(j)
        order={m:i for i,m in enumerate(ARMS)}
        pending=sorted(pending,key=lambda j:(0 if j[0][1]=='base' and j[3]==300 else 1,j[0],j[2],j[3],order.get(j[1],99),j[1]))
        exact_pending=[j for j in exactjobs if e.cid(j[0]) not in exact]
        cpu=sum(j[3] for j in pending)/3600;ex=sum(j[3] for j in exact_pending)/3600
        print('CURRENT ENV',CURRENT,flush=True)
        print(f'NEW: {len(pending)} heuristic runs, {cpu:.2f} CPU-hours (~{cpu/a.workers:.2f} h at {a.workers} workers); {len(exact_pending)} small MIPs (~{math.ceil(len(exact_pending)/a.exact_workers)} h at full 3600s limits). Existing main results reused when matched.',flush=True)
        if a.mode=='summary':report(out,blocks,rows,exact,bad);return
        e.atomic(out/'run_progress.json',dict(new_done=0,new_total=len(pending),exact_pending=len(exact_pending)))
        dest=out/'jobs'/D(CURRENT)[:16];dest.mkdir(parents=True,exist_ok=True)
        count=0
        if pending:
            with ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context('spawn')) as pool:
                # All seeds/resume records are written independently; failed jobs are not marked done.
                failures=[]
                for begin in range(0,len(pending),a.workers*2):
                    batch=pending[begin:begin+a.workers*2];fs={pool.submit(one,j):j for j in batch};before=count
                    for f in as_completed(fs):
                        j=fs[f]
                        try:r=e.validate(f.result(),j,SIG)
                        except Exception as exc:
                            failures.append(dict(job=e.job_id(j),error=f'{type(exc).__name__}: {exc}'));e.atomic(out/'failures.json',failures);print('FAILED',failures[-1],flush=True);continue
                        save(dest/(e.job_id(j)+'.json'),r);insert(j,r,'V6');count+=1
                        print(f'[{count}/{len(pending)}] {e.job_id(j)} = {r["final"]["makespan"]:.4f} | CPU {r["solver_cpu_s"]:.1f}',flush=True)
                    e.atomic(out/'run_progress.json',dict(new_done=count,new_total=len(pending),failed=len(failures)))
                    if count==before:raise RuntimeError('All jobs of a batch failed; inspect failures.json before retrying.')
        report(out,blocks,rows,exact,bad)
        if exact_pending and not a.skip_exact:
            with ProcessPoolExecutor(max_workers=a.exact_workers,mp_context=get_context('spawn')) as pool:
                fs={}
                for j in exact_pending:
                    c=j[0];ins,q,theta=make_case(c)
                    choices=[r['final'] for k,rr in rows.items() if k[0]==c for r in rr.values()]
                    if choices:initial=min(choices,key=lambda x:x['makespan'])['routes']
                    else:
                        v=e.to_vendor(ins,q,theta);v.integrated=True;initial=e.methods.calvo_adapted(v)[2]
                    fs[pool.submit(exact_one,j,initial)]=j
                for f in as_completed(fs):
                    j=fs[f]
                    try:r=f.result()
                    except Exception as exc:
                        print('EXACT FAILED',e.job_id(j),str(exc),flush=True);continue
                    save(dest/(e.job_id(j)+'.json'),r);insert(j,r,'V6');print('EXACT',e.job_id(j),r['exact']['makespan'],r['exact']['bound'],r['exact']['optimal'],flush=True)
        report(out,blocks,rows,exact,bad)
        if not smoke and not json.loads((out/'progress.json').read_text())['complete'] and not a.skip_exact:raise RuntimeError('Incomplete matched blocks: inspect hardware_audit.csv and invalid_v5.csv; run again.')
if __name__=='__main__':main()
