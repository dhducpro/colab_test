"""Three solvers for exactly the same cooperative-robot battery model.

Calvo-adapted is our specialization of Algorithms 1--2 of Calvo & Capitan
(T-RO 2025), not their original software. ALNS is a study implementation,
not a reproduction of Li et al. All methods share feasibility primitives.
"""
from collections import Counter
from dataclasses import dataclass
from math import exp, log
import random
from time import process_time

from pdpcr.battery import verify_routes
from pdpcr.battery_moves import (
    _bypass, _energy_by_arc, _split, _best_split_set,
    destroy_repair_candidates,
)
from vendor.battery_warehouse import ts_battery as ts
from tsr_reference import I1, I2, BETA

METHODS = ("Calvo-adapted", "TSR", "ALNS")
EPS = 1e-9


@dataclass
class Result:
    state: tuple
    iterations: int
    trace: list
    stats: dict


def state_from_routes(inst, routes):
    sol = ts.empty(inst.n)
    for route in routes:
        prev = 0
        for task, kind in route:
            ts.add(sol, prev, task, kind, 1)
            prev = task
    ev = ts.evaluate(inst, sol)
    if ev is None:
        raise ValueError("Cyclic robot schedule")
    return sol, ev, [[tuple(step) for step in row] for row in routes]


def calvo_adapted(inst):
    """Deterministic append-only coalition constructor.

    Fixed coalitions, indivisible tasks, identical robots, no deadlines and
    zero idle-energy use specialize the source paper. Arrival-time ordering
    selects the coalition. With zero idle-energy, waiting cannot trigger an
    additional recharge, so the coalition stabilization loop is unnecessary.
    Our makespan includes all final returns to the depot.
    """
    m, sink = inst.m, inst.n + 1
    last, ready, used = [0] * m, [0.] * m, [0.] * m
    routes = [[] for _ in range(m)]
    pending = set(range(1, sink))
    while pending:
        current = max(ready[k] + inst.t[last[k]][sink] for k in range(m))
        alternatives = []
        for task in sorted(pending):
            choices = []
            for k in range(m):
                direct = used[k] + inst.t[last[k]][task] + inst.c[task]
                charge = direct + inst.t[task][sink] > inst.Q + EPS
                if charge:
                    if last[k] == 0 or used[k] + inst.t[last[k]][sink] > inst.Q + EPS:
                        raise ValueError("Invalid energy reserve in constructor")
                    travel = inst.t[last[k]][sink] + inst.theta + inst.t[0][task]
                else:
                    travel = inst.t[last[k]][task]
                choices.append((ready[k] + travel, k, "R" if charge else "N", travel))
            chosen = sorted(choices)[:inst.r[task]]
            start = max(x[0] for x in chosen)
            end = start + inst.c[task]
            ids = {x[1] for x in chosen}
            completion = max([end + inst.t[task][sink]] +
                             [ready[k] + inst.t[last[k]][sink] for k in range(m) if k not in ids])
            wait = sum(start - x[0] for x in chosen)
            # Source lexicographic rule after omitting absent deadline/fragment terms.
            rank = (completion - current, wait, -inst.c[task],
                    -inst.r[task] / m, sum(x[3] for x in chosen), task)
            alternatives.append((rank, task, chosen, start))
        _, task, chosen, start = min(alternatives, key=lambda x: x[0])
        for _, k, kind, _ in chosen:
            used[k] = ((inst.t[0][task] if kind == "R" else
                        used[k] + inst.t[last[k]][task]) + inst.c[task])
            ready[k], last[k] = start + inst.c[task], task
            routes[k].append((task, kind))
        pending.remove(task)
    for row in routes:
        row.append((sink, "N"))
    return state_from_routes(inst, routes)


def _tsr_candidates(inst, sol, ev, rng, move_rng, cuts_tabu, deadline):
    cuts = list(range(1, inst.n + 2))
    rng.shuffle(cuts)
    for cut in [z for z in cuts if z not in cuts_tabu][:max(3, inst.n // 15)]:
        if process_time() >= deadline:
            return
        yield ts.redistribute(inst, sol, ev, cut, rng), ("rd", cut)
    if process_time() >= deadline:
        return
    yield from ts.reroute_moves(inst, sol, ev, rng, max(6, inst.n // 5))
    yield from ts.reverse_moves(inst, sol, ev, rng, max(3, inst.n // 15))
    yield from ts.toggle_moves(inst, sol, ev, rng, max(3, inst.n // 10))
    old = {(i, j) for i, row in enumerate(sol[0]) for j, _ in row}
    for trial in destroy_repair_candidates(inst, sol, ev, move_rng,
                                            max(3, inst.n // 12), deadline):
        new = {(i, j) for i, row in enumerate(trial[0]) for j, _ in row}
        yield trial, ("dr", tuple(new - old), tuple(sorted(old - new)))


def solve_tsr(inst, initial, seed, deadline, clock_start, max_iterations=0, progress=None):
    """Existing integrated TSR neighborhoods, with a CPU stopping rule."""
    rng, move_rng = random.Random(seed), random.Random(seed)
    state = best = initial
    trace = [(process_time() - clock_start, 0, best[1].cmax)]
    arcs, cuts = [], []
    tenure, cut_tenure = max(3, inst.n // 8), max(2, inst.n // 15)
    since_best = since_local = restarts = resets = iteration = 0
    local = best[1].cmax
    while process_time() < deadline and (not max_iterations or iteration < max_iterations):
        iteration += 1
        sol, ev, _ = state
        scored = []
        for trial, info in _tsr_candidates(inst, sol, ev, rng, move_rng, cuts, deadline):
            if process_time() >= deadline:
                break
            fin = ts.finalize(inst, trial)
            if process_time() >= deadline:
                break
            if fin is None or fin[0] == sol:
                continue
            if (info[0] != "rd" and any(a in arcs for a in info[1])
                    and fin[1].cmax >= best[1].cmax - EPS):
                continue
            scored.append((fin[1].cmax, rng.random(), info, fin))
        if process_time() >= deadline:
            break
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
            if state[1].cmax < best[1].cmax - EPS:
                best, since_best = state, 0
                trace.append((process_time() - clock_start, iteration, best[1].cmax))
            if state[1].cmax < local - EPS:
                local, since_local = state[1].cmax, 0
            else:
                since_local += 1
        if not scored or since_best >= I2:
            fresh = ts.construct(inst, rng, True)
            if process_time() >= deadline:
                break
            state = fresh
            if state[1].cmax < best[1].cmax - EPS:
                best = state
                trace.append((process_time() - clock_start, iteration, best[1].cmax))
            arcs, cuts, since_best, since_local = [], [], 0, 0
            local = state[1].cmax
            restarts += 1
        elif since_local >= I1:
            state, local, since_local = best, best[1].cmax, 0
            resets += 1
        if progress:
            progress(iteration, best[1].cmax)
    return Result(best, iteration, trace, dict(restarts=restarts, resets=resets))


def insertion_options(inst, residual, task, rng, deadline, limit=3):
    """Joint coalition insertions at topological cuts; shared energy kernel.

    Unlike the TSR destroy selection, ALNS uses arbitrary multi-task removals.
    The common insertion primitive exposes up to three complete candidates
    for greedy/regret-2 repair. Only complete (possibly still partial-task)
    typed flows are returned; final task coverage is checked independently.
    """
    if process_time() >= deadline:
        return []
    result = ts.finalize(inst, residual)
    if result is None:
        return []
    residual, ev, routes = result
    energy = _energy_by_arc(inst, routes)
    outgoing, incoming = residual
    order = [v for v in ev.order if v in (0, inst.n + 1) or outgoing[v]]
    crossing, ranked, seen = {}, [], set()
    for tail in order[:-1]:
        if process_time() >= deadline:
            return []
        for predecessor, kind in incoming[tail]:
            crossing.pop((predecessor, tail, kind), None)
        for head, kind in outgoing[tail]:
            arc = tail, head, kind
            crossing[arc] = [split for used in energy[arc]
                             if (split := _split(inst, ev, task, *arc, used)) is not None]
        selected = _best_split_set([s for group in crossing.values() for s in group], inst.r[task])
        if selected is None:
            continue
        estimate, chosen = selected
        key = tuple(sorted((s.tail, s.head, s.kind, s.to_task, s.from_task) for s in chosen))
        if key not in seen:
            ranked.append((estimate, rng.random(), chosen))
            seen.add(key)
    candidates = []
    for _, _, chosen in sorted(ranked, key=lambda x: x[:2])[:limit]:
        if process_time() >= deadline:
            return []
        trial = ts.copy(residual)
        for s in chosen:
            ts.add(trial, s.tail, s.head, s.kind, -1)
            ts.add(trial, s.tail, task, s.to_task, 1)
            ts.add(trial, task, s.head, s.from_task, 1)
        finished = ts.finalize(inst, trial)
        if finished is not None:
            candidates.append(finished)
    if process_time() >= deadline:
        return []
    return sorted(candidates, key=lambda x: x[1].cmax)


def destroy_tasks(inst, state, operator, count, rng):
    sol, ev, _ = state
    tasks = list(range(1, inst.n + 1))
    count = min(count, len(tasks))
    if operator == "random":
        removed = rng.sample(tasks, count)
    elif operator == "worst":
        # Synchronized idle time and charging detours incident to each task.
        score = {}
        critical = {j for i, j, _ in ev.crit} | {i for i, j, _ in ev.crit}
        for j in tasks:
            lag = sum(units * max(0., ev.z[j] - ev.z[i] - ts.dur(inst, i, j, kd))
                      for (i, kd), units in sol[1][j].items())
            detour = sum(units * max(0., ts.dur(inst, i, j, kd) - ts.dur(inst, i, j, "N"))
                         for (i, kd), units in sol[1][j].items())
            score[j] = lag + detour + (inst.c[j] if j in critical else 0.)
        removed = sorted(tasks, key=lambda j: -(score[j] * rng.uniform(.8, 1.2)))[:count]
    else:
        charged = {v for i, row in enumerate(sol[0]) for (j, kd) in row if kd == "R"
                   for v in (i, j) if 0 < v <= inst.n}
        anchor = rng.choice(sorted(charged) if operator == "charging" and charged else tasks)
        distance_scale = max(1., sum(inst.c[1:-1]) / inst.n)
        removed = sorted(tasks, key=lambda j: (
            inst.t[anchor][j] + inst.t[j][anchor] +
            distance_scale * abs(inst.r[anchor] - inst.r[j]) +
            .1 * abs(ev.z[anchor] - ev.z[j])) * rng.uniform(.8, 1.2))[:count]
    residual = ts.copy(sol)
    rng.shuffle(removed)
    for task in removed:
        residual = _bypass(residual, task, inst.n + 1, rng)
    return residual, removed


def repair_tasks(inst, residual, missing, operator, rng, deadline):
    pending = list(missing)
    while pending:
        if process_time() >= deadline:
            return None
        ranked = []
        for task in pending:
            choices = insertion_options(inst, ts.copy(residual), task, rng, deadline)
            if not choices:
                return None
            cost = choices[0][1].cmax
            # An absent second position is prioritized as a constrained insertion.
            regret = choices[1][1].cmax - cost if len(choices) > 1 else max(1., cost)
            key = (cost, rng.random()) if operator == "greedy" else (-regret, cost, rng.random())
            ranked.append((key, task, choices[0]))
        _, task, candidate = min(ranked, key=lambda x: x[0])
        residual = candidate[0]
        pending.remove(task)
    return ts.finalize(inst, residual)


def _weighted(rng, weights):
    return rng.choices(range(len(weights)), weights=weights, k=1)[0]


def solve_alns(inst, initial, seed, deadline, clock_start, max_iterations=0, progress=None):
    rng = random.Random(seed)
    state = best = initial
    trace = [(process_time() - clock_start, 0, best[1].cmax)]
    destroys = ("random", "worst", "related", "charging")
    repairs = ("greedy", "regret2")
    weights_d, weights_r = [1.] * len(destroys), [1.] * len(repairs)
    scores_d, scores_r = [0.] * len(destroys), [0.] * len(repairs)
    counts_d, counts_r = [0] * len(destroys), [0] * len(repairs)
    uses, accepted, failed, iteration, updates = Counter(), 0, 0, 0, 0
    initial_temp = max(1e-6, -.05 * best[1].cmax / log(.5))
    search_start = process_time()
    while process_time() < deadline and (not max_iterations or iteration < max_iterations):
        iteration += 1
        d, r = _weighted(rng, weights_d), _weighted(rng, weights_r)
        uses[destroys[d] + "/" + repairs[r]] += 1
        counts_d[d] += 1
        counts_r[r] += 1
        lo, hi = max(1, inst.n // 20), max(2, inst.n // 5)
        partial, missing = destroy_tasks(inst, state, destroys[d], rng.randint(lo, hi), rng)
        candidate = repair_tasks(inst, partial, missing, repairs[r], rng, deadline)
        if process_time() >= deadline:
            break
        reward = 0.
        if candidate is None:
            failed += 1
        else:
            delta = candidate[1].cmax - state[1].cmax
            fraction = min(1., (process_time() - search_start) / max(1e-9, deadline - search_start))
            temp = initial_temp * .001 ** fraction
            take = delta <= EPS or rng.random() < exp(-min(700., delta / max(1e-9, temp)))
            if take:
                accepted += 1
                reward = 5. if delta < -EPS else 1.
                state = candidate
                if state[1].cmax < best[1].cmax - EPS:
                    best, reward = state, 10.
                    trace.append((process_time() - clock_start, iteration, best[1].cmax))
        scores_d[d] += reward
        scores_r[r] += reward
        if iteration % 25 == 0:
            for weights, scores, counts in ((weights_d, scores_d, counts_d),
                                             (weights_r, scores_r, counts_r)):
                for k in range(len(weights)):
                    if counts[k]:
                        weights[k] = max(.1, .8 * weights[k] + .2 * scores[k] / counts[k])
                    scores[k], counts[k] = 0., 0
            updates += 1
        if progress:
            progress(iteration, best[1].cmax)
    return Result(best, iteration, trace, dict(
        accepted=accepted, failed_repairs=failed, weight_updates=updates,
        destroy_weights=dict(zip(destroys, weights_d)),
        repair_weights=dict(zip(repairs, weights_r)), operator_uses=dict(uses)))
