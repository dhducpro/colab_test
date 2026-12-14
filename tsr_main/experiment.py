"""Measure one method/instance/seed. All times are seconds."""
from hashlib import sha256
import json
from math import isclose
from time import perf_counter, process_time

from charging import optimize
from inputs import load
from pdpcr.battery import minimum_capacity, verify_routes
from search import order_only, search, snapshot

BUDGETS = (60, 120, 300, 600)
Q_FACTOR, THETA, FINAL_SECONDS = 1.15, 15, 60
ITERATIONS = 5000


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf8")).hexdigest()


def replay(ins, q, routes):
    """Sum robot waiting before pickup, excluding recharge, travel and final return."""
    result = verify_routes(ins, q, THETA, routes)
    z, t, c = result["starts"], ins.travel, ins.processing
    wait = 0.
    for route in routes:
        i = 0
        for j, kind in route:
            if j == ins.sink:
                break
            transit = t[i][j] if kind == "N" else t[i][ins.sink] + THETA + t[0][j]
            lag = z[j] - (z[i] + c[i] + transit)
            if lag < -1e-7:
                raise ValueError("Robot arrives after synchronized pickup")
            wait += max(0., lag)
            i = j
    return dict(result, wait=wait, routes=routes)


def polish(ins, q, record, seconds):
    stamp, iteration, score, source = record
    start = process_time()
    # Set aside 50 ms for final replay, CPU clock resolution and return.
    charged = optimize(ins, source, q, THETA, start + seconds - 0.05)
    if order_only(charged) != order_only(source):
        raise ValueError("Fixed teams or route order changed during charge placement")
    result = replay(ins, q, charged)
    elapsed = process_time() - start
    if elapsed > seconds + 1e-8:
        raise TimeoutError("Charging and replay exceeded their CPU allowance")
    result.update(polish_cpu_s=elapsed, incumbent_cpu_s=stamp,
                  incumbent_iteration=iteration, search_score=score)
    return result


def run_one(job, signature, iterations=ITERATIONS):
    name, seed, method = job
    start_wall, start_job = perf_counter(), process_time()
    ins = load(name)
    q = minimum_capacity(ins) * Q_FACTOR
    last_update = start_wall

    def notify(i, cpu):
        nonlocal last_update
        now = perf_counter()
        if now - last_update >= 90:
            print(f"  {name} / {seed} / {method}   {i}/{iterations}   {cpu:.0f}s CPU", flush=True)
            last_update = now

    start = process_time()
    history, stats = search(ins, method, seed, q, THETA, iterations, start, notify)
    search_cpu = process_time() - start
    final = polish(ins, q, history[-1], FINAL_SECONDS)
    # Independent retrospective snapshots. Only the last fully known incumbent
    # at or before each cutoff is copied. No checkpoint score feeds the search.
    checks = {}
    for budget in BUDGETS:
        cutoff = budget * .9
        record = snapshot(history, cutoff)
        result = polish(ins, q, record, budget * .1)
        result["search_cpu_s"] = min(search_cpu, cutoff)
        result["total_cpu_s"] = result["search_cpu_s"] + result["polish_cpu_s"]
        checks[str(budget)] = result
    first = order_only(history[0][3])
    row = dict(signature=signature, instance=name, n=ins.n, method=method, seed=seed,
               iterations=iterations, robots=ins.robots, q=q, theta=THETA,
               initial_hash=digest(first), initial_order=first, input_hash=digest(vars(ins)),
               trace=[rec[:3] for rec in history], stats=stats,
               final=final, checkpoints=checks, search_cpu_s=search_cpu,
               final_cpu_s=final["polish_cpu_s"], total_cpu_s=search_cpu+final["polish_cpu_s"],
               job_cpu_s=process_time()-start_job, wall_s=perf_counter()-start_wall)
    return row


def validate(row, job, signature, iterations):
    """Do not count a stale, mismatched, invalid or partial saved run."""
    name, seed, method = job
    ins = load(name)
    q = minimum_capacity(ins) * Q_FACTOR
    identity = (row["instance"], row["seed"], row["method"], row["signature"],
                row["iterations"], row["n"], row["q"], row["theta"], row["robots"])
    if identity != (name, seed, method, signature, iterations, ins.n, q, THETA, ins.robots):
        raise ValueError("Saved run identity/configuration mismatch")
    if row["input_hash"] != digest(vars(ins)) or row["initial_hash"] != digest(row["initial_order"]):
        raise ValueError("Saved input or initial order changed")
    if set(row["checkpoints"]) != set(map(str, BUDGETS)):
        raise ValueError("Missing or unexpected CPU checkpoint")
    for label, result in [("final", row["final"]), *row["checkpoints"].items()]:
        ref = replay(ins, q, result["routes"])
        for k in ("makespan", "wait", "max_trip_energy", "recharges"):
            if not isclose(ref[k], result[k], rel_tol=1e-10, abs_tol=1e-7):
                raise ValueError(f"Replay mismatch: {label}/{k}")
        if result["starts"] != ref["starts"]:
            raise ValueError("Pickup starts changed")
        if method == "Integrated" and result["makespan"] > result["search_score"] + 1e-7:
            raise ValueError("Feasible integrated incumbent was lost")
        if label == "final":
            if result["polish_cpu_s"] > FINAL_SECONDS + 1e-8:
                raise ValueError("Final CPU overrun")
            rec = row["trace"][-1]
        else:
            limit = int(label)
            rec = snapshot(row["trace"], .9 * limit)
            if (result["total_cpu_s"] > limit + 1e-8 or
                    result["polish_cpu_s"] > .1 * limit + 1e-8):
                raise ValueError("Checkpoint CPU overrun")
        if list(rec) != [result[k] for k in ("incumbent_cpu_s", "incumbent_iteration", "search_score")]:
            raise ValueError("Wrong incumbent for the selected budget")
    return row

