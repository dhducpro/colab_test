"""Small-instance MIP reference for full, fixed-time charging at the depot."""

from math import inf, isclose, isfinite
from numbers import Integral
from types import SimpleNamespace

from vendor.battery_warehouse import mip_battery

from .battery import to_vendor, verify_routes


def _integer_energy_data(instance, capacity, recharge_time):
    adapted = to_vendor(instance, capacity, recharge_time)
    travel = adapted.t
    processing = adapted.c
    values = [adapted.Q, *processing, *(v for row in travel for v in row)]
    if any(value != int(value) for value in values):
        raise ValueError("The state-indexed MIP needs integer energy data and capacity.")

    return SimpleNamespace(
        n=adapted.n, m=adapted.m, r=adapted.r, c=[int(value) for value in processing],
        t=[[int(value) for value in row] for row in travel], Q=int(adapted.Q), theta=adapted.theta,
    )


def _prevent_zero_duration_cycles(instance, builder, variables):
    zero_arcs = []
    sink = instance.n + 1
    for key, active in variables.items():
        if not isinstance(key, tuple) or key[0] not in {"xN", "xR"}:
            continue
        kind, i, j = key
        travel = instance.t[i][j] if kind == "xN" else (
            instance.t[i][sink] + instance.theta + instance.t[0][j]
        )
        if instance.c[i] + travel == 0:
            zero_arcs.append((i, j, active))
    nodes = sorted({node for i, j, _ in zero_arcs for node in (i, j)})
    rank = {node: builder.var(0, len(nodes) - 1) for node in nodes}
    for i, j, active in zero_arcs:
        builder.con({rank[j]: 1, rank[i]: -1, active: -len(nodes)}, 1 - len(nodes), inf)


def _mip_start(inst, variables, routes, replay):
    """Encode verified routes as an integer-state flow for a Gurobi MIP start."""
    sink = inst.n + 1
    values = dict.fromkeys(variables.values(), 0)
    values[variables["Cmax"]] = replay["makespan"]
    for j in range(1, sink):
        values[variables["z", j]] = replay["starts"][j]
    for route in routes:
        previous, arrival_energy = 0, 0
        for j, kind in route:
            if previous == 0:
                values[variables["idle" if j == sink else ("h0", j)]] += 1
                arrival_energy = inst.t[0][j]
            elif j == sink:
                values[variables["hS", previous, arrival_energy]] += 1
            else:
                values[variables["h" + kind, previous, j, arrival_energy]] += 1
                values[variables["x" + kind, previous, j]] = 1
                arrival_energy = (inst.t[0][j] if kind == "R" else
                                  arrival_energy + inst.c[previous] + inst.t[previous][j])
            previous = j
    return values


def solve_exact(instance, capacity, recharge_time, upper_bound=None, time_limit=60.0, *,
                solver="highs", seed=0, checkpoints=(), mip_start_routes=None):
    """Solve and replay the PDF's full-recharge model with unlimited depot chargers.

    The model uses one state for each integer energy level. ``upper_bound`` is
    an optional makespan cutoff. The default serial task schedule supplies a
    feasible upper bound. A verified incumbent may be returned at the time limit.
    Gurobi uses one thread and reports incumbent and bound observations at the
    requested wall-clock checkpoints. It can start from verified battery routes.
    """
    if solver not in {"highs", "gurobi"}:
        raise ValueError("Expected solver='highs' or solver='gurobi'.")
    if not isfinite(time_limit) or time_limit <= 0:
        raise ValueError("The MIP time limit must be positive and finite.")
    checkpoints = tuple(float(point) for point in checkpoints)
    if any(not isfinite(point) or point < 0 for point in checkpoints):
        raise ValueError("MIP checkpoints must be finite nonnegative seconds.")
    if solver == "highs" and (checkpoints or mip_start_routes is not None):
        raise ValueError("MIP checkpoints and starting routes require solver='gurobi'.")
    if solver == "gurobi" and (not isinstance(seed, Integral) or not 0 <= seed <= 2_000_000_000):
        raise ValueError("Gurobi seed must be an integer from 0 to 2,000,000,000.")
    adapted = _integer_energy_data(instance, capacity, recharge_time)
    sink = adapted.n + 1
    trip_lengths = [adapted.t[0][j] + adapted.c[j] + adapted.t[j][sink]
                    for j in range(1, sink)]
    start_replay = (None if mip_start_routes is None else
                    verify_routes(instance, capacity, recharge_time, mip_start_routes))
    if upper_bound is None and start_replay is not None:
        upper_bound = start_replay["makespan"]
    elif upper_bound is None:
        upper_bound = sum(trip_lengths) + adapted.theta * (adapted.n - 1)
    if not isfinite(upper_bound) or upper_bound < max(trip_lengths):
        raise ValueError("The makespan cutoff must be finite and cover the longest single task trip.")
    if start_replay is not None and start_replay["makespan"] > upper_bound:
        raise ValueError("The MIP starting routes exceed the makespan cutoff.")

    builder, variables = mip_battery.build(adapted, upper_bound)
    _prevent_zero_duration_cycles(adapted, builder, variables)
    if solver == "gurobi":
        from .gurobi_mip import solve_gurobi

        start = (None if start_replay is None else
                 _mip_start(adapted, variables, mip_start_routes, start_replay))
        summary, x, optimal = solve_gurobi(builder, time_limit, int(seed), checkpoints, start)
    else:
        summary, result = builder.solve(time_limit=time_limit, mip_rel_gap=0.0)
        x, optimal = result.x, result.status == 0
    routes = None
    replay = {"makespan": None, "recharges": None}
    if x is not None:
        routes = mip_battery.decode_routes(adapted, variables, x)
        replay = verify_routes(instance, capacity, recharge_time, routes)
        agrees = isclose(replay["makespan"], summary["obj"], rel_tol=1e-7, abs_tol=1e-6)
        # An unfinished Gurobi solve may report slack in its continuous Cmax
        # variable. Independently replaying the same routes gives their earliest schedule.
        if not agrees and (solver == "highs" or optimal or replay["makespan"] > summary["obj"]):
            raise RuntimeError("Replayed makespan differs from the MIP incumbent.")
    return {**summary, "optimal": optimal and routes is not None,
            "routes": routes, **replay}
