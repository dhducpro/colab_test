"""CPU-budgeted, independently verified main comparison (no solver licence)."""
from hashlib import sha256
import json
import os
from math import isclose, isfinite
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time

import numpy
from charging import optimize
from inputs import load
from methods import METHODS, calvo_adapted, solve_tsr, solve_alns, Result
from genetic import solve_ga
from pdpcr.battery import minimum_capacity, to_vendor, verify_routes


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


def cpu_model():
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[-1].strip()
    return platform.processor() or platform.machine()


def metrics(ins, q, theta, routes):
    ref = verify_routes(ins, q, theta, routes)
    wait = 0.
    energy = 0.
    for route in routes:
        prev = 0
        for task, kind in route:
            travel = (ins.travel[prev][task] if kind == "N" else
                      ins.travel[prev][ins.sink] + ins.travel[0][task])
            duration = travel + (theta if kind == "R" else 0.)
            energy += travel + ins.processing[task]
            if task != ins.sink:
                wait += max(0., ref["starts"][task] - ref["starts"][prev]
                            - ins.processing[prev] - duration)
            prev = task
    return dict(ref, wait=wait, total_energy=energy, routes=routes)


def run_one(job, config, workers=1):
    name, seed, method = job
    ins = load(name)
    q = minimum_capacity(ins) * config["capacity_factor"]
    theta, seconds = config["recharge_time"], config["cpu_seconds"]
    # Instance loading and quadratic input checks are outside the solver clock.
    inst = to_vendor(ins, q, theta)
    inst.integrated = True
    wall_start = perf_counter()
    start = process_time()
    deadline = start + seconds
    reserve = min(60., .1 * seconds)
    search_deadline = deadline - reserve
    initial = calvo_adapted(inst)
    construction_cpu = process_time() - start
    if process_time() >= deadline:
        raise TimeoutError("Common construction exceeded CPU budget; increase --seconds")
    initial_routes = initial[2]
    last_notice = perf_counter()

    def progress(iteration, best):
        nonlocal last_notice
        now = perf_counter()
        if now - last_notice >= 30:
            print(f"  {name} / {method} / seed {seed}: {iteration} iterations, "
                  f"{process_time()-start:.1f}/{seconds:g}s CPU, best={best:.3f}", flush=True)
            last_notice = now

    args = (inst, initial, seed, search_deadline, start, config["max_iterations"], progress)
    if method == "TSR":
        result = solve_tsr(*args)
    elif method == "ALNS":
        result = solve_alns(*args)
    elif method == "GA":
        result = solve_ga(*args)
    elif method == "Calvo-adapted":
        result = Result(initial, 0, [(construction_cpu, 0, initial[1].cmax)], {})
    else:
        raise ValueError("Unknown method")
    search_cpu = process_time() - start - construction_cpu
    before_polish = result.state[1].cmax
    # Identical bounded fixed-route charging refinement for every method.
    polish_start = process_time()
    guard = min(.10, seconds * .02)
    polish_deadline = min(deadline - guard, polish_start + reserve)
    routes = optimize(ins, result.state[2], q, theta, polish_deadline)
    polish_cpu = process_time() - polish_start
    solver_cpu = process_time() - start
    if solver_cpu > seconds + .001:
        raise TimeoutError(f"Solver CPU exceeded allowance: {solver_cpu:.4f}>{seconds:g}")
    verify_start = process_time()
    initial_metrics = metrics(ins, q, theta, initial_routes)
    final = metrics(ins, q, theta, routes)
    if final["makespan"] > before_polish + 1e-7:
        raise ValueError("Charging refinement lost an incumbent")
    if final["makespan"] < result.trace[-1][2] - 1e-7:
        result.trace.append((solver_cpu, result.iterations, final["makespan"]))
    row = dict(signature=config["signature"], instance=name, seed=seed, method=method,
               n=ins.n, robots=ins.robots, q=q, theta=theta,
               budget_s=seconds, max_iterations=config["max_iterations"],
               initial_hash=digest(initial_routes), input_hash=digest(vars(ins)),
               initial=initial_metrics, final=final, before_polish=before_polish,
               construction_cpu_s=construction_cpu, search_cpu_s=search_cpu,
               polish_cpu_s=polish_cpu, solver_cpu_s=solver_cpu,
               verification_cpu_s=process_time()-verify_start,
               wall_s=perf_counter()-wall_start, iterations=result.iterations,
               trace=result.trace, stats=result.stats,
               environment=dict(python=platform.python_version(), numpy=numpy.__version__,
                                platform=sys.platform, cpu=cpu_model(), workers=workers,
                                source_revision=os.environ.get("PDPCR_SOURCE_REVISION", "local")))
    return row


def validate(row, job, config):
    name, seed, method = job
    ins = load(name)
    q = minimum_capacity(ins) * config["capacity_factor"]
    expected = (config["signature"], name, seed, method, ins.n, ins.robots, q,
                config["recharge_time"], config["cpu_seconds"], config["max_iterations"])
    actual = tuple(row[k] for k in ("signature", "instance", "seed", "method", "n", "robots",
                                    "q", "theta", "budget_s", "max_iterations"))
    if actual != expected or row["input_hash"] != digest(vars(ins)):
        raise ValueError("Run identity, data or configuration mismatch")
    if row["initial_hash"] != digest(row["initial"]["routes"]):
        raise ValueError("Changed initialization")
    for label in ("initial", "final"):
        saved = row[label]
        ref = metrics(ins, q, config["recharge_time"], saved["routes"])
        for k in ("makespan", "wait", "recharges", "max_trip_energy", "total_energy"):
            if not isclose(saved[k], ref[k], rel_tol=1e-10, abs_tol=1e-7):
                raise ValueError(f"Independent replay failed: {label}/{k}")
        if len(saved["starts"]) != len(ref["starts"]) or any(
                not isclose(a, b, abs_tol=1e-7) for a, b in zip(saved["starts"], ref["starts"])):
            raise ValueError("Synchronized pickup starts changed")
    costs = [row[k] for k in ("construction_cpu_s", "search_cpu_s", "polish_cpu_s", "solver_cpu_s")]
    if not all(isfinite(x) and x >= 0 for x in costs):
        raise ValueError("Invalid CPU accounting")
    if not isclose(sum(costs[:3]), costs[3], abs_tol=.001):
        raise ValueError("CPU components do not sum to solver CPU")
    if row["solver_cpu_s"] > config["cpu_seconds"] + .001:
        raise ValueError("CPU budget violation")
    if row["final"]["makespan"] > row["initial"]["makespan"] + 1e-7:
        raise ValueError("Feasible common initial solution was lost")
    trace = row["trace"]
    if not trace or any(len(t) != 3 for t in trace):
        raise ValueError("Missing best-so-far trace")
    for t in trace:
        if not all(isfinite(x) for x in t) or t[0] < 0 or t[0] > config["cpu_seconds"] + .001:
            raise ValueError("Trace outside CPU budget")
    if any(b[0] < a[0] or b[2] > a[2] + 1e-7 for a, b in zip(trace, trace[1:])):
        raise ValueError("Invalid best-so-far trace")
    if not isclose(trace[-1][2], row["final"]["makespan"], abs_tol=1e-7):
        raise ValueError("Trace/final solution mismatch")
    if method == "Calvo-adapted" and (seed != 0 or row["iterations"] != 0):
        raise ValueError("Deterministic constructor is run once per instance")
    return row
