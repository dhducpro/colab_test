"""Shared TSR loop. Search never receives scores from checkpoint polishing."""
import random
from math import inf, isclose
from time import process_time

from pdpcr import core
from pdpcr.battery import to_vendor, verify_routes
from pdpcr.battery_moves import destroy_repair_candidates
from vendor.battery_warehouse import ts_battery as ts

METHODS = ("Sequential", "Integrated")
I1, I2, BETA = 300, 600, 0.30
EPS = 1e-9


def order_only(routes):
    return [[j for j, kind in route] for route in routes]


def initial_routes(ins):
    """One deterministic team/order for both methods, including robot IDs."""
    flow = core.greedy(ins)
    sol = ts.empty(ins.n)
    for i, j in zip(*flow.nonzero()):
        ts.add(sol, int(i), int(j), "N", int(flow[i, j]))
    from types import SimpleNamespace
    return ts.direct_routes(SimpleNamespace(n=ins.n, m=ins.robots), sol,
                            core.evaluate(ins, flow).order)


def initial_state(inst, direct):
    # Preserve each robot's exact task sequence even on the battery-aware side.
    sol, routes = ts.empty(inst.n), []
    sink = inst.n + 1
    for route in direct:
        i, used, path = 0, 0., []
        for j, _ in route:
            kind = "N"
            if inst.integrated:
                following = used + inst.t[i][j] + inst.c[j]
                if j != sink and following + inst.t[j][sink] > inst.Q + EPS:
                    kind = "R"
                    following = inst.t[0][j] + inst.c[j]
                used = following
            ts.add(sol, i, j, kind, 1)
            path.append((j, kind))
            i = j
        routes.append(path)
    return sol, ts.evaluate(inst, sol), routes


def candidates(inst, sol, ev, rng, move_rng, tabu_cuts):
    n = inst.n
    cuts = list(range(1, n + 2))
    rng.shuffle(cuts)
    for cut in [z for z in cuts if z not in tabu_cuts][:max(3, n // 15)]:
        yield ts.redistribute(inst, sol, ev, cut, rng), ("rd", cut)
    yield from ts.reroute_moves(inst, sol, ev, rng, max(6, n // 5))
    yield from ts.reverse_moves(inst, sol, ev, rng, max(3, n // 15))
    if inst.integrated:
        yield from ts.toggle_moves(inst, sol, ev, rng, max(3, n // 10))
    old = {(i, j) for i, row in enumerate(sol[0]) for j, _ in row}
    for trial in destroy_repair_candidates(inst, sol, ev, move_rng, max(3, n // 12), inf):
        new = {(i, j) for i, row in enumerate(trial[0]) for j, _ in row}
        yield trial, ("dr", tuple(new - old), tuple(sorted(old - new)))


def search(ins, method, seed, q, theta, iterations, start, progress=None):
    """Return immutable-by-convention records of all incumbent changes.

    The elapsed time includes common start construction. At a CPU cutoff the last
    fully available incumbent is used, even if the cutoff is mid-iteration.
    """
    if method not in METHODS or iterations < 1:
        raise ValueError("Bad method or iteration count")
    rng, move_rng = random.Random(seed), random.Random(seed)
    direct = initial_routes(ins)
    inst = to_vendor(ins, q, theta)
    inst.integrated = method == "Integrated"
    if not inst.integrated:
        inst.Q, inst.theta = inf, 0.0
    state = initial_state(inst, direct)
    check = verify_routes(ins, inst.Q, inst.theta, state[2])
    if not isclose(check["makespan"], state[1].cmax, abs_tol=1e-7):
        raise ValueError("Initial schedule mismatch")
    best = state
    history = [(process_time() - start, 0, best[1].cmax, best[2])]
    arcs, cuts = [], []
    tenure, cut_tenure = max(3, ins.n // 8), max(2, ins.n // 15)
    since_best = since_local = 0
    local = best[1].cmax
    restarts, resets = 0, 0

    def record(current, iteration):
        nonlocal best, since_best
        if current[1].cmax < best[1].cmax - EPS:
            best, since_best = current, 0
            history.append((process_time() - start, iteration, best[1].cmax, best[2]))

    for iteration in range(1, iterations + 1):
        sol, ev, _ = state
        scored = []
        neighbors = list(candidates(inst, sol, ev, rng, move_rng, cuts))
        for trial, info in neighbors:
            fin = ts.finalize(inst, trial)
            if fin is None or fin[0] == sol:
                continue
            if (info[0] != "rd" and any(a in arcs for a in info[1])
                    and fin[1].cmax >= best[1].cmax - EPS):
                continue
            scored.append((fin[1].cmax, rng.random(), info, fin))
        if scored:
            scored.sort(key=lambda x: x[:2])
            choice = scored[0]
            if choice[0] >= ev.cmax and choice[2][0] == "rd" and rng.random() >= BETA:
                choice = next((x for x in scored if x[2][0] != "rd"), choice)
            _, _, info, state = choice
            if info[0] == "rd":
                cuts = (cuts + [info[1]])[-cut_tenure:]
            else:
                arcs = (arcs + list(info[2]))[-tenure:]
            since_best += 1
            record(state, iteration)
            if state[1].cmax < local - EPS:
                local, since_local = state[1].cmax, 0
            else:
                since_local += 1
        if not scored or since_best >= I2:
            # A fresh start, including when all sampled neighbors are forbidden.
            state = ts.construct(inst, rng, True)
            record(state, iteration)
            arcs, cuts, since_best, since_local = [], [], 0, 0
            local = state[1].cmax
            restarts += 1
        elif since_local >= I1:
            state = best
            local, since_local = best[1].cmax, 0
            resets += 1
        if progress and iteration % 25 == 0:
            progress(iteration, process_time() - start)
    return history, {"resets": resets, "restarts": restarts}


def snapshot(history, cutoff):
    """No information from a later incumbent can reach a checkpoint."""
    for rec in reversed(history):
        if rec[0] <= cutoff:
            return rec
    raise RuntimeError("No initial solution within the search budget")

