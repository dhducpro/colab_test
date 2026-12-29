"""Isolated integer energy-state MILP using the existing battery_mip code.
HiGHS (SciPy) requires no commercial license. Solver limit is wall clock.
"""
import sys,os,json,time,math,warnings
from pathlib import Path
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"battery_mip"))
from pdpcr.core import Instance
from pdpcr.battery import verify_routes
from pdpcr.battery_exact import _integer_energy_data,_prevent_zero_duration_cycles,_mip_start
from vendor.battery_warehouse import mip_battery,mip_models
from scipy.optimize import milp
def single_thread(*args,**kwargs):
    kwargs["options"]={**kwargs.get("options",{}),"threads":1}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected")
        return milp(*args,**kwargs)
mip_models.milp=single_thread
def main():
    p=json.load(sys.stdin); ins=Instance(**p["instance"]);q=p["q"];theta=p["theta"]
    inst=_integer_energy_data(ins,q,theta);started=time.perf_counter()
    sink=inst.n+1
    initial=p["initial_routes"];replay=verify_routes(ins,q,theta,initial)
    upper=replay["makespan"]
    b,variables=mip_battery.build(inst,upper)
    _prevent_zero_duration_cycles(inst,b,variables)
    solver=p.get("solver","gurobi")
    if solver=="gurobi":
        import gurobipy as gp
        from pdpcr.gurobi_mip import solve_gurobi
        summary,x,optimal=solve_gurobi(b,p["seconds"],0,(),_mip_start(inst,variables,initial,replay))
        version=".".join(map(str,gp.gurobi.version()))
    else:
        import scipy
        summary,res=b.solve(time_limit=p["seconds"],mip_rel_gap=0)
        x,optimal=res.x,res.status==0
        version=scipy.__version__
    routes=None;value=None
    if x is not None:
        routes=mip_battery.decode_routes(inst,variables,x)
        value=verify_routes(ins,q,theta,routes)["makespan"]
        if value>float(summary["obj"])+1e-6:raise ValueError("Decoded incumbent exceeds solver objective")
    bound=summary.get("bound")
    if bound is not None and not math.isfinite(bound):bound=None
    gap=summary.get("gap")
    if gap is not None and not math.isfinite(gap):gap=None
    optimal=bool(optimal and value is not None)
    if optimal and not math.isclose(value,float(summary["obj"]),abs_tol=1e-6):raise ValueError("Optimal replay mismatch")
    print(json.dumps(dict(solver=solver,solver_version=version,status=int(summary["status"]),message=str(summary["message"]),optimal=optimal,
                          bound=bound,makespan=value,solver_objective=summary.get("obj"),gap=gap,
                          solver_wall_s=summary["time"],total_wall_s=time.perf_counter()-started,initial_makespan=upper,mip_start=(solver=="gurobi"),
                          nvars=summary["nvars"],nrows=summary["nrows"],routes=routes),allow_nan=False))
if __name__=="__main__":main()
