"""Population GA with an independent battery-feasible cooperative decoder.

This is a study implementation, not a reproduction of a published GA or the
older battery-free project GA. It shares objective/verification primitives,
but does not call TSR/ALNS moves, destroy/repair or tabu search.
"""
from dataclasses import dataclass
import random
from time import process_time

from methods import EPS, Result, state_from_routes


@dataclass(frozen=True)
class Genome:
    order: tuple
    teams: tuple
    charges: tuple
    adaptive: tuple = ()


def encode(inst, state):
    """Represent the common initial schedule exactly, including robot IDs."""
    teams, charges = [[] for _ in range(inst.n)], [0] * inst.n
    for robot, route in enumerate(state[2]):
        for task, kind in route[:-1]:
            teams[task - 1].append(robot)
            if kind == "R":
                charges[task - 1] |= 1 << robot
    order = tuple(j for j in state[1].order if 1 <= j <= inst.n)
    return Genome(order, tuple(tuple(t) for t in teams), tuple(charges), (False,) * inst.n)


def decode(inst, genome, deadline=float("inf")):
    """Append whole teams in priority order; insert mandatory/full recharges.

    A single global task permutation makes the robot precedence graph acyclic.
    Energy always includes the reserve needed to return to the depot. Optional
    recharge genes permit charging before the reserve rule forces it. A team
    gene can be literal or a preference: in adaptive mode, select the earliest
    arriving robots with a modest preference for the inherited team. This
    permits useful task-order changes without forcing the old assignments.
    Team members start each joint transport at their latest arrival time.
    """
    if (len(genome.order) != inst.n or set(genome.order) != set(range(1, inst.n + 1))
            or len(genome.teams) != inst.n or len(genome.charges) != inst.n
            or (genome.adaptive and len(genome.adaptive) != inst.n)):
        raise ValueError("Invalid task genes")
    routes = [[] for _ in range(inst.m)]
    last, ready, used = [0] * inst.m, [0.] * inst.m, [0.] * inst.m
    sink = inst.n + 1
    for task in genome.order:
        if process_time() >= deadline:
            return None
        team = genome.teams[task - 1]
        if (len(team) != inst.r[task] or len(set(team)) != len(team)
                or any(k < 0 or k >= inst.m for k in team)):
            raise ValueError("Invalid coalition genes")
        adaptive = bool(genome.adaptive and genome.adaptive[task - 1])
        arrivals = []
        for k in (range(inst.m) if adaptive else team):
            energy = used[k] + inst.t[last[k]][task] + inst.c[task]
            mandatory = energy + inst.t[task][sink] > inst.Q + EPS
            optional = last[k] != 0 and bool(genome.charges[task - 1] & (1 << k))
            charge = mandatory or optional
            if charge:
                if last[k] == 0 or used[k] + inst.t[last[k]][sink] > inst.Q + EPS:
                    raise ValueError("Invalid energy reserve")
                energy = inst.t[0][task] + inst.c[task]
                travel = inst.t[last[k]][sink] + inst.theta + inst.t[0][task]
            else:
                travel = inst.t[last[k]][task]
            if energy + inst.t[task][sink] > inst.Q + EPS:
                raise ValueError("Battery cannot serve a single task and return")
            arrivals.append((ready[k] + travel, k, energy, "R" if charge else "N"))
        if adaptive:
            arrivals.sort(key=lambda x: (x[0] + (.25 * inst.c[task] if x[1] not in team else 0.),
                                         x[0], x[1]))
            arrivals = arrivals[:inst.r[task]]
        start = max(x[0] for x in arrivals)
        for _, k, energy, kind in arrivals:
            ready[k], last[k], used[k] = start + inst.c[task], task, energy
            routes[k].append((task, kind))
    for row in routes:
        row.append((sink, "N"))
    if process_time() >= deadline:
        return None
    state = state_from_routes(inst, routes)
    return state if process_time() < deadline else None


def crossover(a, b, rng):
    """Ordered crossover for task priorities; uniform whole-team inheritance."""
    n = len(a.order)
    if n < 2:
        order = a.order
    else:
        lo, hi = sorted(rng.sample(range(n + 1), 2))
        segment = a.order[lo:hi]
        inherited = set(segment)
        remaining = [j for j in b.order[hi:] + b.order[:hi] if j not in inherited]
        child = [None] * n
        child[lo:hi] = segment
        for pos, task in zip(list(range(hi, n)) + list(range(lo)), remaining):
            child[pos] = task
        order = tuple(child)
    parents = [a if rng.random() < .5 else b for _ in range(n)]
    return Genome(order, tuple(p.teams[j] for j, p in enumerate(parents)),
                  tuple(p.charges[j] for j, p in enumerate(parents)),
                  tuple(bool(p.adaptive and p.adaptive[j]) for j, p in enumerate(parents)))


def mutate(inst, genome, rng):
    """Sparse priority, coalition, optional-charge or decoder-mode mutation."""
    order, teams, charges = list(genome.order), list(genome.teams), list(genome.charges)
    adaptive = list(genome.adaptive or (False,) * inst.n)
    operator = rng.randrange(4)
    if operator == 0 and inst.n > 1:
        a, b = rng.sample(range(inst.n), 2)
        if rng.random() < .5:
            order[a], order[b] = order[b], order[a]
        else:
            order.insert(b, order.pop(a))
    elif operator == 1:
        task = rng.randrange(inst.n)
        team = list(teams[task])
        unused = [k for k in range(inst.m) if k not in team]
        if unused:
            team[rng.randrange(len(team))] = rng.choice(unused)
            teams[task] = tuple(sorted(team))
            charges[task] &= sum(1 << k for k in team)
    elif operator == 2:
        task = rng.randrange(inst.n)
        charges[task] ^= 1 << rng.choice(teams[task])
    else:
        task = rng.randrange(inst.n)
        adaptive[task] = not adaptive[task]
    return Genome(tuple(order), tuple(teams), tuple(charges), tuple(adaptive))


def random_genome(inst, rng):
    order = list(range(1, inst.n + 1))
    rng.shuffle(order)
    teams = tuple(tuple(sorted(rng.sample(range(inst.m), inst.r[j]))) for j in range(1, inst.n + 1))
    charges = tuple(sum(1 << k for k in team if rng.random() < .02) for team in teams)
    return Genome(tuple(order), teams, charges, (True,) * inst.n)


def solve_ga(inst, initial, seed, deadline, clock_start, max_iterations=0, progress=None):
    """Generational GA: population 32, two elites, tournament 3, OX .9.

    Initial encoding and all population creation/evaluation consume the same
    caller CPU budget as the search. Every accepted best is fully feasible.
    Incomplete initialization/generations retain their completed improvements.
    """
    rng = random.Random(seed)
    best, iteration = initial, 0
    trace = [(process_time() - clock_start, 0, best[1].cmax)]
    base = encode(inst, initial)
    population = [(base, initial)]
    evaluations, crossovers, mutations, duplicates, generations = 0, 0, 0, 0, 0

    def evaluate(genome):
        nonlocal best, evaluations
        state = decode(inst, genome, deadline)
        if state is None:
            return None
        evaluations += 1
        if state[1].cmax < best[1].cmax - EPS:
            best = state
            trace.append((process_time() - clock_start, iteration, best[1].cmax))
        return genome, state

    seen, attempts = {base}, 0
    while len(population) < 32 and attempts < 640 and process_time() < deadline:
        attempts += 1
        if attempts % 4 == 0:
            genome = random_genome(inst, rng)
        else:
            genome = base
            if attempts % 2 == 0:
                genome = Genome(base.order, base.teams, base.charges, (True,) * inst.n)
            for _ in range(rng.randint(1, max(2, inst.n // 10))):
                genome = mutate(inst, genome, rng)
        if genome in seen:
            duplicates += 1
            continue
        seen.add(genome)
        evaluated = evaluate(genome)
        if evaluated is not None:
            population.append(evaluated)
    initial_population = len(population)
    while process_time() < deadline and (not max_iterations or iteration < max_iterations):
        iteration += 1
        population.sort(key=lambda x: x[1][1].cmax)
        next_population = population[:2]
        seen = {x[0] for x in next_population}
        attempts = 0
        while len(next_population) < 32 and attempts < 640 and process_time() < deadline:
            attempts += 1
            a = min(rng.choices(population, k=3), key=lambda x: x[1][1].cmax)[0]
            b = min(rng.choices(population, k=3), key=lambda x: x[1][1].cmax)[0]
            if rng.random() < .9:
                child = crossover(a, b, rng)
                crossovers += 1
            else:
                child = a
            if rng.random() < .4 or child in seen:
                child = mutate(inst, child, rng)
                mutations += 1
            if child in seen:
                duplicates += 1
                continue
            seen.add(child)
            evaluated = evaluate(child)
            if evaluated is not None:
                next_population.append(evaluated)
        population = next_population
        generations += int(len(population) == 32)
        if progress:
            progress(iteration, best[1].cmax)
    return Result(best, iteration, trace, dict(
        population_size=32, initial_population=initial_population,
        completed_generations=generations, evaluations=evaluations,
        crossovers=crossovers, mutations=mutations, duplicate_skips=duplicates,
        crossover_rate=.9, mutation_rate=.4, elites=2, tournament_size=3,
        variant="cooperative-battery-priority-team-charge-ga"))
