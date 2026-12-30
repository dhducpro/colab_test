"""License-free completion of missing V5 small MIPs, independent route replay."""
import sys,json,math,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'robot_ijcai'))
# exact_worker adds battery_mip to sys.path before any pdpcr imports.
import exact_worker as w

def main():
    p=json.load(sys.stdin); ins=w.Instance(**p['instance']); q=p['q'];theta=p['theta']
    inst=w._integer_energy_data(ins,q,theta);start=time.perf_counter()
    routes=p['initial_routes']; upper=w.verify_routes(ins,q,theta,routes)['makespan']
    b,v=w.mip_battery.build(inst,upper);w._prevent_zero_duration_cycles(inst,b,v)
    summary,res=b.solve(time_limit=p['seconds'],mip_rel_gap=0)
    error=None; decoded=False
    if res.x is not None:
        try:
            candidate=w.mip_battery.decode_routes(inst,v,res.x)
            cost=w.verify_routes(ins,q,theta,candidate)['makespan']
            if cost>float(summary['obj'])+1e-5:raise ValueError('Decoded incumbent exceeds MIP objective')
            if cost<=upper+1e-7:routes,upper=candidate,cost
            decoded=True
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    # Only a valid finite dual bound from optimal/time-limit status is used.
    bound=summary.get('bound');bound=float(bound) if bound is not None and math.isfinite(bound) and res.status in (0,1) else None
    if bound is not None and bound>upper+1e-5:raise ValueError('MIP dual bound exceeds independently feasible upper bound')
    # Certified optimal only if a verified feasible schedule meets a solver bound.
    optimal=bound is not None and abs(upper-bound)<=1e-6
    import scipy
    print(json.dumps(dict(solver='highs',solver_version=scipy.__version__,status=int(res.status),message=str(summary['message']),optimal=optimal,bound=bound,makespan=upper,solver_objective=summary.get('obj'),gap=(upper-bound)/max(upper,1e-9) if bound is not None else None,solver_wall_s=summary['time'],total_wall_s=time.perf_counter()-start,nvars=summary['nvars'],nrows=summary['nrows'],routes=routes,decoded=decoded,decode_error=error,upper_source='decoded_or_best_verified_heuristic'),allow_nan=False))
if __name__=='__main__':main()
