"""Compare the state-indexed Gurobi MIP with Battery TSR with destroy-and-repair."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
from math import floor, isclose, isfinite
from pathlib import Path
import random
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

from pdpcr.battery import initial_flow, minimum_capacity, solve, to_vendor, verify_routes
from pdpcr.battery_exact import solve_exact
from pdpcr.core import Instance, greedy
from vendor.battery_warehouse import ts_battery


CASE_SPECS = {
    f"aisle_n{n}_s{seed}": (n, seed)
    for n, first_seed in ((6, 101), (8, 105), (10, 109))
    for seed in range(first_seed, first_seed + 4)
}
RECHARGE_TIME = 10
CHECKPOINT = 120.0


def make_instance(name):
    """Reproduce the supplied parallel-aisle generator with integer distances."""
    tasks, seed = CASE_SPECS[name]
    rng = random.Random(seed)
    fleet, aisles, depth, spacing = 3, 4, 8, 2
    depot = (0, 0)

    def point():
        return spacing * rng.randrange(aisles), rng.randint(1, depth - 1)

    def distance(a, b):
        if a[0] == b[0]:
            return abs(a[1] - b[1])
        return abs(a[0] - b[0]) + min(a[1] + b[1], 2 * depth - a[1] - b[1])

    pickups, deliveries, requirements = [depot], [depot], [fleet]
    for _ in range(tasks):
        pickup, delivery = point(), point()
        while delivery == pickup:
            delivery = point()
        pickups.append(pickup)
        deliveries.append(delivery)
        requirements.append(rng.randint(1, 2))
    pickups.append(depot)
    deliveries.append(depot)
    requirements.append(fleet)
    processing = [distance(p, d) for p, d in zip(pickups, deliveries)]
    travel = [[distance(d, p) if i != j else 0 for j, p in enumerate(pickups)]
              for i, d in enumerate(deliveries)]
    return Instance(name, fleet, requirements, processing, travel)


def write_atomic(path, write):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                            prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            write(handle)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    write_atomic(path, lambda handle: json.dump(data, handle, indent=2, allow_nan=False))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def code_sha256():
    digest = sha256()
    root = Path(__file__).resolve().parent
    files = [Path(__file__), *root.joinpath("pdpcr").glob("*.py"),
             *root.joinpath("vendor", "battery_warehouse").glob("*.py")]
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_tsr(instance, capacity, initial, seconds, seed):
    result = solve(instance, capacity, RECHARGE_TIME, seed, seconds,
                   shared_initial=initial, improved=True)
    return {"instance": instance.name, "seed": seed,
            "method": "battery_tsr_destroy_repair", **result}


def gap_percent(makespan, reference):
    if makespan is None or reference is None or reference <= 0:
        return None
    return 100 * (makespan - reference) / reference


def write_csv(path, rows):
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    if rows:
        write_atomic(path, write)


def write_summaries(out, names, seeds):
    cases, seed_rows = [], []
    for name in names:
        folder = out / "cases" / name
        mip_file = folder / "gurobi.json"
        if not mip_file.exists():
            continue
        mip = read_json(mip_file)
        checkpoint = next((p for p in mip["checkpoints"] if p["time"] == CHECKPOINT), {})
        optimal = mip["makespan"] if mip["optimal"] else None
        reference = optimal if optimal is not None else mip["bound"]
        scores = []
        for seed in seeds:
            tsr_file = folder / f"tsr_seed_{seed}.json"
            if not tsr_file.exists():
                continue
            tsr = read_json(tsr_file)
            makespan = tsr["makespan"]
            if reference is not None and makespan < reference - 1e-5:
                raise ValueError(f"{name}: the verified TSR score is below the MIP lower bound")
            scores.append(makespan)
            seed_rows.append(dict(instance=name, seed=seed, initial=tsr["initial"],
                                  makespan=makespan, recharges=tsr["recharges"],
                                  cpu_s=tsr["cpu_s"], wall_s=tsr["wall_s"],
                                  iterations=tsr["iterations"],
                                  gap_to_mip_reference_pct=gap_percent(makespan, reference)))
        score_mean = mean(scores) if scores else None
        score_best = min(scores) if scores else None
        cases.append(dict(
            instance=name, tasks=CASE_SPECS[name][0], capacity=mip["capacity"],
            recharge_time=mip["recharge_time"], initial=mip["initial_makespan"],
            gurobi_status=mip["message"], gurobi_optimal=mip["optimal"],
            gurobi_makespan=mip["makespan"], gurobi_bound=mip["bound"],
            gurobi_gap_pct=100 * mip["gap"] if mip["gap"] is not None else None,
            gurobi_runtime_s=mip["time"], gurobi_at_120s=checkpoint.get("obj"),
            gurobi_bound_at_120s=checkpoint.get("bound"), tsr_runs=len(scores),
            tsr_mean=score_mean, tsr_best=score_best, tsr_std=stdev(scores) if len(scores) > 1 else None,
            reference=reference, reference_type="optimal" if optimal is not None else "lower_bound",
            tsr_mean_gap_pct=gap_percent(score_mean, reference),
            tsr_best_gap_pct=gap_percent(score_best, reference),
        ))
    write_csv(out / "summary.csv", cases)
    write_csv(out / "tsr_runs.csv", seed_rows)


def run_case(args, name, executor, names):
    folder = args.out / "cases" / name
    folder.mkdir(parents=True, exist_ok=True)
    instance = make_instance(name)
    capacity = floor(1.2 * minimum_capacity(instance))
    initial = greedy(instance)
    inst = to_vendor(instance, capacity, RECHARGE_TIME)
    repaired = initial_flow(instance, inst, initial)
    _, evaluation, starting_routes = ts_battery.finalize(inst, repaired)
    initial_makespan = verify_routes(instance, capacity, RECHARGE_TIME, starting_routes)["makespan"]
    if not isclose(evaluation.cmax, initial_makespan, abs_tol=1e-7):
        raise ValueError(f"{name}: incompatible initial schedule evaluations")
    write_json(folder / "instance.json", vars(instance))

    mip_file = folder / "gurobi.json"
    if not mip_file.exists():
        print(f"{name} | Gurobi start, limit {args.gurobi_seconds:g} wall s", flush=True)
        mip = solve_exact(instance, capacity, RECHARGE_TIME, upper_bound=initial_makespan,
                          time_limit=args.gurobi_seconds, solver="gurobi", seed=0,
                          checkpoints=(CHECKPOINT,) if args.gurobi_seconds >= CHECKPOINT else (),
                          mip_start_routes=starting_routes)
        write_json(mip_file, {**mip, "instance": name, "capacity": capacity,
                             "recharge_time": RECHARGE_TIME, "initial_makespan": initial_makespan})
        print(f"{name} | Gurobi {mip['message']}, makespan={mip['makespan']}, "
              f"bound={mip['bound']}", flush=True)
        write_summaries(args.out, names, args.seeds)
    else:
        print(f"{name} | using saved Gurobi result", flush=True)

    pending = [seed for seed in args.seeds if not (folder / f"tsr_seed_{seed}.json").exists()]
    if pending:
        print(f"{name} | improved TSR starts, seeds={pending}, limit {args.tsr_seconds:g} CPU s",
              flush=True)
    futures = {executor.submit(run_tsr, instance, capacity, initial, args.tsr_seconds, seed): seed
               for seed in pending}
    for future in as_completed(futures):
        seed = futures[future]
        record = future.result()
        if not isclose(record["initial"], initial_makespan, abs_tol=1e-7):
            raise ValueError(f"{name}: TSR did not start from the shared initial makespan")
        write_json(folder / f"tsr_seed_{seed}.json", record)
        print(f"{name} | improved TSR seed {seed}, makespan={record['makespan']}",
              flush=True)
        write_summaries(args.out, names, args.seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--n", nargs="+", type=int, choices=(6, 8, 10))
    selection.add_argument("--cases", nargs="+", choices=tuple(CASE_SPECS))
    parser.add_argument("--gurobi-seconds", type=float, default=600)
    parser.add_argument("--tsr-seconds", type=float, default=120)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--workers", type=int, default=1, help="Parallel TSR seeds per case.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if any(not isfinite(t) or t <= 0 for t in (args.gurobi_seconds, args.tsr_seconds)):
        parser.error("Both time limits must be finite and positive")
    if args.workers < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Specify a positive worker count and unique seeds")
    if args.cases and len(args.cases) != len(set(args.cases)):
        parser.error("Case IDs must be unique")
    names = args.cases or [name for name, (n, _) in CASE_SPECS.items() if not args.n or n in args.n]

    import gurobipy as gp

    # Spawn before starting the first solver environment on platforms using fork.
    from multiprocessing import get_context

    args.out.mkdir(parents=True, exist_ok=True)
    config_file = args.out / "config.json"
    config = dict(cases=names, gurobi_seconds=args.gurobi_seconds, gurobi_threads=1,
                  gurobi_seed=0, gurobi_version=list(gp.gurobi.version()),
                  tsr_seconds=args.tsr_seconds, tsr_workers=args.workers, seeds=args.seeds,
                  recharge_time=RECHARGE_TIME, code_sha256=code_sha256())
    if config_file.exists():
        if read_json(config_file) != config:
            parser.error("Output directory has a different benchmark configuration")
    else:
        if any(args.out.iterdir()):
            parser.error("Choose a new output directory or an existing benchmark directory")
        write_json(config_file, config)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        for name in names:
            run_case(args, name, executor, names)
    write_summaries(args.out, names, args.seeds)
    print(f"Saved results for {len(names)} cases in {args.out}", flush=True)


if __name__ == "__main__":
    main()
