"""Battery extension for the shared PDP-CR instance and benchmark."""

from collections import Counter, deque
from math import isclose, isfinite
from time import perf_counter, process_time
from types import SimpleNamespace

from pdpcr import core
from vendor.battery_warehouse import ts_battery


def minimum_capacity(instance):
    """Energy needed for the longest individual depot-task-depot trip."""
    return max(instance.travel[0][j] + instance.processing[j]
               + instance.travel[j][instance.sink] for j in range(1, instance.n + 1))


def to_vendor(instance, capacity, recharge_time):
    """Use the same time and distance units, with unit travel speed."""
    if not isfinite(capacity) or capacity <= 0:
        raise ValueError("Battery capacity must be finite and positive")
    if not isfinite(recharge_time) or recharge_time < 0:
        raise ValueError("Recharge time must be finite and nonnegative")
    eps = ts_battery.ENERGY_TOLERANCE
    minimum = minimum_capacity(instance)
    if capacity + eps < minimum:
        raise ValueError(f"Battery capacity {capacity:g} is below single-task minimum {minimum:g}")
    t, c, sink = instance.travel, instance.processing, instance.sink
    if abs(t[0][sink]) > eps:
        raise ValueError("The start and return depots must be the same location")
    for i in range(1, sink):
        for j in range(1, sink):
            if (t[0][j] > t[0][i] + c[i] + t[i][j] + eps
                    or t[i][sink] > t[i][j] + c[j] + t[j][sink] + eps
                    or t[i][j] > t[i][sink] + t[0][j] + eps):
                raise ValueError("Distances violate the depot triangle inequalities")
    return SimpleNamespace(n=instance.n, m=instance.robots, r=instance.requirements,
                           c=c, t=t, Q=capacity, theta=recharge_time)


def initial_flow(instance, inst, shared_initial):
    """Derive a common feasible battery start from the old greedy flow."""
    flow = core.checked_flow(instance, shared_initial)
    typed = ts_battery.empty(inst.n)
    rows, cols = flow.nonzero()
    for i, j in zip(rows.tolist(), cols.tolist()):
        ts_battery.add(typed, i, j, "N", int(flow[i, j]))
    if ts_battery.finalize(inst, typed) is None:
        raise ValueError("Cyclic initial PDP-CR flow")
    return typed


def verify_routes(instance, capacity, recharge_time, routes):
    """Check energy, robot counts, and earliest synchronized times independently."""
    if len(routes) != instance.robots:
        raise ValueError("Expected one route for each robot, including idle robots")
    sink, t, c = instance.sink, instance.travel, instance.processing
    counts = Counter()
    arrivals = [dict() for _ in range(instance.size)]
    indegree = [0] * instance.size
    recharges = 0
    max_trip_energy = 0.0
    for route in routes:
        if not route or tuple(route[-1]) != (sink, "N"):
            raise ValueError("Each route must end with a direct return to the depot")
        used, prev, visited = 0.0, 0, set()
        for j, kind in route:
            if not 1 <= j <= sink or j in visited:
                raise ValueError("Repeated or unknown task in robot route")
            visited.add(j)
            if kind == "R" and 0 < prev < sink and j < sink:
                energy_at_depot = used + t[prev][sink]
                if energy_at_depot > capacity + ts_battery.ENERGY_TOLERANCE:
                    raise ValueError("Insufficient battery to reach the depot for charging")
                max_trip_energy = max(max_trip_energy, energy_at_depot)
                recharges += 1
                duration = t[prev][sink] + recharge_time + t[0][j]
                used = t[0][j]
            elif kind == "N" and prev < sink:
                duration = t[prev][j]
                used += duration
            else:
                raise ValueError("Invalid recharge or depot placement")
            used += c[j]
            if used > capacity + ts_battery.ENERGY_TOLERANCE:
                raise ValueError("Battery capacity exceeded")
            if j not in arrivals[prev]:
                indegree[j] += 1
            arrivals[prev][j] = max(arrivals[prev].get(j, 0.0), duration)
            counts[j] += 1
            prev = j
        max_trip_energy = max(max_trip_energy, used)
    if [counts[j] for j in range(1, sink + 1)] != instance.requirements[1:]:
        raise ValueError("Robot routes do not cover all simultaneous task requirements")

    ready = deque([0])
    starts = [0.0] * instance.size
    visited_count = 0
    while ready:
        i = ready.popleft()
        visited_count += 1
        for j, duration in arrivals[i].items():
            starts[j] = max(starts[j], starts[i] + c[i] + duration)
            indegree[j] -= 1
            if indegree[j] == 0:
                ready.append(j)
    if visited_count != instance.size:
        raise ValueError("Robot routes imply a cyclic synchronization graph")
    return dict(makespan=starts[sink], starts=starts, recharges=recharges,
                max_trip_energy=max_trip_energy)


def solve(instance, capacity, recharge_time, seed, seconds, *,
          shared_initial=None, improved=False, max_iterations=None):
    """Run the battery TSR or its in-loop destroy-and-repair variant."""
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("Search time must be finite and positive")
    inst = to_vendor(instance, capacity, recharge_time)
    if shared_initial is None:
        shared_initial = core.greedy(instance)
    initial = initial_flow(instance, inst, shared_initial)
    starting = ts_battery.evaluate(inst, initial).cmax
    extra_moves = None
    if improved:
        from pdpcr.battery_moves import destroy_repair_candidates

        def extra_moves(inst, sol, ev, rng, deadline):
            return destroy_repair_candidates(inst, sol, ev, rng, max(3, inst.n // 12), deadline)

    trace, diagnostics = [(0.0, starting)], {}
    cpu, wall = process_time(), perf_counter()
    _, evaluation, routes, iterations = ts_battery.tabu_search(
        inst, seconds, seed, beta=0.3, max_iter=max_iterations, trace=trace,
        initial=initial, extra_moves=extra_moves, diagnostics=diagnostics)
    cpu, wall = process_time() - cpu, perf_counter() - wall
    replay = verify_routes(instance, capacity, recharge_time, routes)
    if not isclose(replay["makespan"], evaluation.cmax, rel_tol=1e-12, abs_tol=1e-7):
        raise ValueError("Battery TSR makespan differs from independent route verification")
    if evaluation.cmax > starting + 1e-7:
        raise ValueError("Battery TSR returned a worse solution than its common start")
    return dict(initial=starting, routes=routes, iterations=iterations, trace=trace,
                cpu_s=cpu, wall_s=wall, statistics=diagnostics, **replay)
