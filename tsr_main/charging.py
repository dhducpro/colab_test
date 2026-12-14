"""Depot-charge placement with each robot's task sequence fixed.

Energy is spent only on travel and service, at unit rate. Waiting is free.
There is no limit on simultaneous depot visits. A route entry (j, "R")
indicates a full recharge on the way to task j. Positions and robot IDs
never change. This is a bounded local search, not an optimality certificate.
"""

from math import isfinite, isnan
from time import process_time

from pdpcr.battery import verify_routes
from vendor.battery_warehouse.ts_battery import ENERGY_TOLERANCE


def _greedy(ins, route, q):
    """Recharge before the first task that would leave too little to return."""
    t, c, sink = ins.travel, ins.processing, ins.sink
    used, prev = 0, 0
    plan = []
    for j, _ in route[:-1]:
        used += t[prev][j]
        used += c[j]
        charge = used + t[j][sink] > q + ENERGY_TOLERANCE
        if charge:
            used = t[0][j] + c[j]
            if used + t[j][sink] > q + ENERGY_TOLERANCE:
                raise ValueError(f"Battery too small for task {j} and return to depot")
        plan.append((j, "R" if charge else "N"))
        prev = j
    plan.append((sink, "N"))
    return plan


def _split(ins, route, q, theta, deadline):
    """Feasible trips [a,b) and a shortest-duration split ignoring waits.

    Each DP arc covers one full trip from the depot back to the depot.
    A new trip after the first adds exactly one charge. Other robots'
    schedules enter only when comparing complete solutions.
    """
    t, c, sink = ins.travel, ins.processing, ins.sink
    n = len(route) - 1
    feasible = [set() for _ in range(n)]
    cost = [(float("inf"), 0)] * (n + 1)
    cost[0] = (0, 0)
    parent = [0] * (n + 1)
    for a in range(n):
        if process_time() >= deadline:
            return None
        used, prev = 0, 0
        for b in range(a + 1, n + 1):
            j = route[b - 1][0]
            used += t[prev][j]
            used += c[j]
            trip = used + t[j][sink]
            if trip > q + ENERGY_TOLERANCE:
                # Travel via a further task cannot shorten a return to the depot.
                break
            feasible[a].add(b)
            value = (cost[a][0] + trip + (theta if a else 0), cost[a][1] + 1)
            if value < cost[b]:
                cost[b], parent[b] = value, a
            prev = j
    stops = set()
    while n and parent[n]:
        n = parent[n]
        stops.add(n)
    return feasible, stops


def _neighbors(feasible, stops):
    """Enumerate energy-feasible edits of the current trip boundaries."""
    n = len(feasible)
    cuts = [0, *sorted(stops), n]
    for a, old, b in zip(cuts, cuts[1:], cuts[2:]):
        rest = stops - {old}
        if b in feasible[a]:
            yield rest                                  # drop
        for k in range(a + 1, b):
            if k != old and k in feasible[a] and b in feasible[k]:
                yield rest | {k}                        # relocate
    for a, b in zip(cuts, cuts[1:]):
        for k in range(a + 1, b):
            if k in feasible[a] and b in feasible[k]:
                yield stops | {k}                       # add
    # A single added stop cannot improve a metric route in isolation.
    # Splitting a costly detour into two can hide both charges in team waits.
    for a, old, b in zip(cuts, cuts[1:], cuts[2:]):
        for k in range(a + 1, old):
            if k not in feasible[a]:
                continue
            for h in range(old + 1, b):
                if h in feasible[k] and b in feasible[h]:
                    yield (stops - {old}) | {k, h}


def _place(route, stops):
    return [(task, "R" if k in stops else "N")
            for k, (task, _) in enumerate(route)]


def _score(ins, q, theta, routes):
    # This replay uses the latest arrival of all robots at each shared task.
    # Secondary criteria allow progress along equal-makespan plateaus.
    result = verify_routes(ins, q, theta, routes)
    return result["makespan"], result["recharges"], sum(result["starts"])


def optimize(ins, routes, q, theta, deadline):
    """Return new lists of (task, kind) tuples, preserving fixed robot teams.

    deadline is an absolute time.process_time() value. An existing feasible
    input is retained as an incumbent. For an uncharged input the mandatory
    linear feasibility pass runs even if the deadline has already elapsed.
    Reserve time for that pass and the caller's independent final verification.
    """
    if not isfinite(q) or q <= 0 or not isfinite(theta) or theta < 0 or isnan(deadline):
        raise ValueError("Expected finite positive q, nonnegative theta and a CPU deadline")
    original = [[(j, kind) for j, kind in row] for row in routes]
    for row in original:
        if (not row or row[-1] != (ins.sink, "N") or row[0][1] != "N"
                or any(not 1 <= j < ins.sink or kind not in ("N", "R")
                       for j, kind in row[:-1])):
            raise ValueError("Each robot needs a valid ordered route and a direct final return")
    try:
        score = _score(ins, q, theta, original)
    except ValueError:
        # The sequential search ignores battery constraints. A fresh split
        # repairs missing charges. Replay still rejects invalid teams/cycles.
        score = None
    best = original
    if score is not None and (not score[1] or process_time() >= deadline):
        return best
    greedy = [_greedy(ins, row, q) for row in original]
    value = _score(ins, q, theta, greedy)
    if score is None or (value < score and process_time() < deadline):
        best, score = greedy, value
    if not score[1] or process_time() >= deadline:
        return best

    options, independent = [], []
    for row in original:
        split = _split(ins, row, q, theta, deadline)
        if split is None:
            return best
        options.append(split)
        independent.append(_place(row, split[1]))
    if process_time() >= deadline:
        return best
    value = _score(ins, q, theta, independent)
    if process_time() >= deadline:
        return best
    if value < score:
        best, score = independent, value

    # Coordinate descent. Every edit is evaluated on the whole synchronized
    # schedule, and every accepted solution is already independently feasible.
    improved = True
    while improved and score[1]:
        improved = False
        for r, (feasible, dp_stops) in enumerate(options):
            if process_time() >= deadline:
                return best
            row = best[r]
            stops = {k for k, (_, kind) in enumerate(row) if kind == "R"}
            if not stops:
                continue
            trial = best.copy()
            for changed in _proposals(feasible, stops, dp_stops):
                if process_time() >= deadline:
                    return best
                trial[r] = _place(row, changed)
                value = _score(ins, q, theta, trial)
                if process_time() >= deadline:
                    return best
                if value < score:
                    best, score = trial.copy(), value
                    improved = True
    return best


def _proposals(feasible, stops, dp_stops):
    if dp_stops != stops:
        yield dp_stops
    for other in _neighbors(feasible, stops):
        if other != dp_stops:
            yield other
