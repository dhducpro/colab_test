"""Hybrid multi-start SLSQP and interval-validated utility-space certificates.

Run alongside benchmark.py. The certificate treats the generated binary64
coefficients as exact real constants. It requires the exact-rational curvature
condition, and uses mpmath.iv outward interval arithmetic to enclose exponential
terms. LP only proposes dual multipliers; its status is never used to prune a
box. A time limit leaves an explicit valid (possibly loose) upper bound.
"""
import time, heapq, itertools, argparse, csv
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.optimize import linprog
from mpmath import iv
from benchmark import generate, evaluate, feasible, local, structure, Deadline, check
iv.dps=30

def q(x): return Q(float(x))
def up(x): return float(np.nextafter(float(x),np.inf))
def down(x): return float(np.nextafter(float(x),-np.inf))

def exact_structure(I):
    a,b,r,d,pi,A,B=I
    # Exact U >= all payoffs on [0,1] (avoid rounding down a+b).
    U=max(q(x)+q(y) for x,y in zip(a,b))
    for aj,bj,pj in zip(a,b,d):
        a0,b0=q(aj),q(bj); p=list(map(q,pj))
        bounds=[]
        for pt in p:
            for theta in (Q(0),U):
                L0=a0-pt*(b0-theta);L1=-pt*a0
                bounds.append((L0,L1,pt*L0+a0*pt,pt*L1))
        bounds.extend([(-Q(1),Q(0),-min(p),Q(0)),(Q(1),Q(0),max(p),Q(0))])
        def interval(y):
            lo=min(p);hi=max(p)
            for l0,l1,r0,r1 in bounds:
                L=l0+l1*y;R=r0+r1*y
                if L<0:lo=max(lo,R/L)
                elif L>0:hi=min(hi,R/L)
                elif R<0:return False
            return lo<=hi
        if not interval(Q(0)) or not interval(Q(1)):return False,U
        # Constant curvature if the endpoint intervals intersect.
        def limits(y):
            lower=[min(p)];upper=[max(p)]
            for l0,l1,r0,r1 in bounds:
                L=l0+l1*y;R=r0+r1*y
                if L<0:lower.append(R/L)
                elif L>0:upper.append(R/L)
            return max(lower),min(upper)
        lo0,hi0=limits(Q(0));lo1,hi1=limits(Q(1))
        if max(lo0,lo1)<=min(hi0,hi1):continue
        cuts=sorted({Q(0),Q(1)}|{-l0/l1 for l0,l1,_,_ in bounds if l1 and 0<-l0/l1<1})
        for y in cuts:
            if not interval(y):return False,U
        for L,R in zip(cuts[:-1],cuts[1:]):
            mid=(L+R)/2
            neg=[v for v in bounds if v[0]+v[1]*mid<0]
            pos=[v for v in bounds if v[0]+v[1]*mid>0]
            for ln0,ln1,rn0,rn1 in neg:
                for lp0,lp1,rp0,rp1 in pos:
                    c0=rn0*lp0-rp0*ln0
                    c1=rn0*lp1+rn1*lp0-rp0*ln1-rp1*ln0
                    c2=rn1*lp1-rp1*ln1
                    z=[L,R]
                    if c2>0 and L<-c1/(2*c2)<R:z.append(-c1/(2*c2))
                    if min(c0+c1*x+c2*x*x for x in z)<0:return False,U
    return True,U

def rational_feasible(x,I):
    A,B=I[-2:]
    x=np.clip(np.asarray(x),0,1)*(1-1e-12)
    # Verify feasibility for the exact binary64 input, not a floating tolerance.
    if min(x)<0 or max(x)>1 or any(sum(q(a)*q(v) for a,v in zip(row,x))>q(b) for row,b in zip(A,B)):
        return np.zeros_like(x)
    return x

def interval_payoff(x,I):
    a,b,r,d,pi,A,B=I
    total=iv.mpf(0)
    for t,pt in enumerate(pi):
        num=iv.mpf(0);den=iv.mpf(0)
        for j,y in enumerate(x):
            xx=iv.mpf(float(y));w=iv.exp(iv.mpf(float(r[j,t]))-iv.mpf(float(d[j,t]))*xx)
            num+=w*(iv.mpf(float(a[j]))*xx+iv.mpf(float(b[j])))
            den+=w
        total+=iv.mpf(float(pt))*num/den
    return down(total.a)

class MarginLP:
    def __init__(self,I,maps,intervals=30):
        self.I=I; self.maps=maps
        self.a,self.b,self.r,self.d,self.pi,self.A,self.B=I
        self.m,self.T=self.r.shape;self.K=len(self.B)
        self.scale=np.exp(self.r).sum(axis=0) # fixed positive scaling constants
        self.Uq=max(q(x)+q(y) for x,y in zip(self.a,self.b))
        self.pts=np.linspace(0,1,intervals+1); self.n=len(self.pts)
        self.gridphi=np.array([f.forward(self.pts) for f in maps])
        self.w=np.exp(self.r[:,:,None]-self.d[:,:,None]*self.pts)/self.scale[None,:,None]
        self.pay=self.a[:,None]*self.pts+self.b[:,None]
        from scipy.sparse import eye,kron
        self.eq=hstack([kron(eye(self.m),np.ones((1,self.n)),format="csr"),csr_matrix((self.m,1))],format="csr")
        self.res=csr_matrix((self.A[:,:,None]*self.pts[None,None,:]).reshape(self.K,-1))
        self.calls=0; self.validated=0; self.rejected=0
        # Cache exact interval constants.
        self.ia=[iv.mpf(float(x)) for x in self.a];self.ib=[iv.mpf(float(x)) for x in self.b]
        self.ir=[[iv.mpf(float(x)) for x in row] for row in self.r]
        self.id=[[iv.mpf(float(x)) for x in row] for row in self.d]
        self.iscale=[iv.mpf(float(x)) for x in self.scale]
        self.iA=[[iv.mpf(float(x)) for x in row] for row in self.A]
        self.iB=[iv.mpf(float(x)) for x in self.B]
    def solve(self,theta,deadline):
        check(deadline);self.calls+=1
        if any(q(t)>self.Uq for t in theta):return None,True
        h=self.w*(self.pay[:,None,:]-theta[None,:,None])
        top=hstack([self.res,csr_matrix((self.K,1))])
        bot=hstack([csr_matrix(-h.transpose(1,0,2).reshape(self.T,-1)),csr_matrix(np.ones((self.T,1)))])
        mat=vstack([top,bot],format="csr")
        sol=linprog(np.r_[np.zeros(self.m*self.n),-1],A_ub=mat,b_ub=np.r_[self.B,np.zeros(self.T)],
            A_eq=self.eq,b_eq=np.ones(self.m),bounds=[(0,None)]*(self.m*self.n)+[(None,None)],method="highs",
            options={"time_limit":max(.001,deadline-time.perf_counter())})
        if not sol.success:return None,False
        # A primal candidate may improve the incumbent even when the level is infeasible.
        z=np.sum(sol.x[:-1].reshape(self.m,self.n)*self.gridphi,axis=1)
        x=feasible(np.array([f.inverse(v)[0] for f,v in zip(self.maps,z)]),self.I)
        # LP dual multipliers are merely candidate multipliers.
        if sol.x[-1]>=-1e-9:return x,False
        mult=np.maximum(0,-sol.ineqlin.marginals);lm=mult[:self.K];mu=mult[self.K:]
        if not np.all(np.isfinite(mult)) or mu.sum()<=0:return x,False
        lm=lm/mu.sum();mu=mu/mu.sum()
        ok=self.validate(theta,lm,mu,deadline)
        self.validated+=int(ok);self.rejected+=int(not ok)
        return x,ok

    def validate(self,theta,lm,mu,deadline):
        # Because the exact curvature test has passed, each g_j is concave in z_j.
        # Thus g'_j(y) has the same sign as the monotone transformed derivative.
        c=lm@self.A
        def deriv(y):
            w=np.exp(self.r-self.d*y[:,None])/self.scale
            v=self.a[:,None]*y[:,None]+self.b[:,None]-theta
            return (w*(self.a[:,None]-self.d*v)*mu).sum(axis=1)-c
        lo=np.zeros(self.m);hi=np.ones(self.m)
        for _ in range(32):
            mid=(lo+hi)/2;pos=deriv(mid)>0
            lo=np.where(pos,mid,lo);hi=np.where(pos,hi,mid)
        # Widen bracket so rounding of the numerical root cannot imply a false sign.
        lo=np.maximum(0,lo-1e-7);hi=np.minimum(1,hi+1e-7)
        yy=(lo+hi)/2
        w=np.exp(self.r-self.d*yy[:,None])/self.scale
        est=float(lm@self.B+np.sum(w*(self.a[:,None]*yy[:,None]+self.b[:,None]-theta)*mu)-c@yy)
        if est>=-1e-9:return False
        it=[iv.mpf(float(v)) for v in theta];il=[iv.mpf(float(v)) for v in lm];im=[iv.mpf(float(v)) for v in mu]
        ub=sum((l*b for l,b in zip(il,self.iB)),iv.mpf(0))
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
            L,R=float(lo[j]),float(hi[j])
            # Exact sign enclosures. If uncertain, fall back to the entire interval
            # instead of assuming that the root finder found a global maximum.
            if L>0 and not (g(iv.mpf(L),True).a>=0):L=0.
            if R<1 and not (g(iv.mpf(R),True).b<=0):R=1.
            ub+=g(iv.mpf([L,R])).b
        return bool(ub.b<0)

def certify(I,incumbent,seconds=15.,eps=.001,intervals=30):
    start=time.perf_counter();deadline=start+seconds
    x=rational_feasible(incumbent,I);lb=interval_payoff(x,I)
    ok,Uq=exact_structure(I);U=up(Uq);pi=I[4];T=len(pi)
    def dot_upper(y):return up(sum(q(v)*q(w) for v,w in zip(pi,y)))
    initial_ub=dot_upper(np.full(T,U))
    if not ok:return dict(status="outside_class",lb=lb,ub=initial_ub,gap_pct=100*(initial_ub-lb)/initial_ub,seconds=time.perf_counter()-start,calls=0,validated=0,rejected=0,nodes=0)
    maps,_,_=structure(I)
    if maps is None:return dict(status="map_unavailable",lb=lb,ub=initial_ub,gap_pct=100*(initial_ub-lb)/initial_ub,seconds=time.perf_counter()-start,calls=0,validated=0,rejected=0,nodes=0)
    oracle=MarginLP(I,maps,intervals);ids=itertools.count();heap=[];cache={};closed=lb;active=0.;nodes=0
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
                if cand is not None and evaluate(cand,I)[0]>lb+1e-10:
                    cand=rational_feasible(cand,I);newlb=interval_payoff(cand,I)
                    if newlb>lb:lb=newlb;x=cand
        push(np.zeros(T),upper)
    except Deadline:
        ub=max(lb,dot_upper(upper))
        return dict(status="time_limit",lb=lb,ub=ub,gap_pct=100*(ub-lb)/ub,seconds=time.perf_counter()-start,calls=oracle.calls,validated=oracle.validated,rejected=oracle.rejected,nodes=nodes)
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
                if cand is not None and evaluate(cand,I)[0]>lb+1e-10:
                    cand=rational_feasible(cand,I);newlb=interval_payoff(cand,I)
                    if newlb>lb:lb=newlb;x=cand
            if no:active=0.;continue
            j=int(np.argmax(pi*(u-l)));mid=(l[j]+u[j])/2
            if mid<=l[j] or mid>=u[j]:closed=max(closed,active);active=0.;continue
            u1=u.copy();u1[j]=mid;l2=l.copy();l2[j]=mid
            push(l,u1);push(l2,u);active=0.
    except Deadline:pass
    ub=max([lb,closed,active]+[-v[0] for v in heap])
    gap=100*(ub-lb)/ub
    certified=q(lb)>=(1-q(eps))*q(ub)
    return dict(status="certified" if certified else "time_limit" if heap or active else "unresolved",lb=lb,ub=ub,gap_pct=gap,seconds=time.perf_counter()-start,calls=oracle.calls,validated=oracle.validated,rejected=oracle.rejected,nodes=nodes)

def run_case(spec):
    m,T,spread,budget,seed,seconds,eps=spec;I=generate(m,T,spread,budget,seed)
    t=time.perf_counter();x,_=local(I,I[3],t+min(10.,seconds),100+seed,starts=8)
    elapsed=time.perf_counter()-t;val=evaluate(x,I)[0]
    initial_lb=interval_payoff(rational_feasible(x,I),I)
    result=certify(I,x,seconds,eps)
    return dict(m=m,T=T,spread=spread,budget=budget,seed=seed,slsqp_value=val,slsqp_seconds=elapsed,slsqp_lb=initial_lb,slsqp_gap_pct=100*(result["ub"]-initial_lb)/result["ub"],**result)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--seconds",type=float,default=20);ap.add_argument("--eps",type=float,default=.001)
    ap.add_argument("--workers",type=int,default=4);ap.add_argument("--output",default="certificate_pilot.csv");args=ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor,as_completed
    cases=[(20,2,.35,"tight",0),(20,3,.35,"tight",0),(50,2,.35,"loose",0),(100,2,.35,"tight",0),(20,3,.85,"tight",0),(200,4,.35,"tight",0),(20,4,.35,"tight",1),(200,2,.35,"tight",0)]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(run_case,(*c,args.seconds,args.eps)) for c in cases]):
            row=f.result();rows.append(row);print(row,flush=True)
    with open(args.output,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=="__main__":main()
