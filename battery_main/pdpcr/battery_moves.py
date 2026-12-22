"""Destroy and repair synchronized tasks in the depot-recharge TSR."""

from collections import defaultdict
from dataclasses import dataclass
from time import process_time

from vendor.battery_warehouse import ts_battery as battery


@dataclass(frozen=True, slots=True)
class Split:
    tail: int
    head: int
    kind: str
    to_task: str
    from_task: str
    arrival: float
    continuation: float


def _bypass(solution, task, sink, rng):
    residual = battery.copy(solution)
    incoming = list(solution[1][task].items())
    outgoing = list(solution[0][task].items())
    predecessors = [(tail, kind) for (tail, kind), units in incoming for _ in range(units)]
    successors = [(head, kind) for (head, kind), units in outgoing for _ in range(units)]
    if len(predecessors) != len(successors):
        raise ValueError(f"Unbalanced robot flow at task {task}")
    for (tail, kind), units in incoming:
        battery.add(residual, tail, task, kind, -units)
    for (head, kind), units in outgoing:
        battery.add(residual, task, head, kind, -units)
    rng.shuffle(predecessors)
    rng.shuffle(successors)
    for (tail, in_kind), (head, out_kind) in zip(predecessors, successors):
        kind = "R" if "R" in (in_kind, out_kind) else "N"
        battery.add(residual, tail, head, battery.legal(tail, head, kind, sink), 1)
    return residual


def _energy_by_arc(inst, routes):
    consumption = defaultdict(list)
    sink = inst.n + 1
    for route in routes:
        tail, used = 0, 0.0
        for head, kind in route:
            consumption[tail, head, kind].append(used)
            if head == sink:
                break
            used = inst.t[0][head] if kind == "R" else used + inst.t[tail][head]
            used += inst.c[head]
            tail = head
    return consumption


def _split(inst, ev, task, tail, head, kind, used):
    sink = inst.n + 1
    if not inst.integrated:
        # No energy, depot leg or charge timing may influence a sequential insertion.
        return Split(tail, head, kind, "N", "N",
                     ev.z[tail] + battery.dur(inst, tail, task, "N"),
                     battery.dur(inst, task, head, "N") + ev.tau[head])
    capacity = inst.Q + battery.ENERGY_TOLERANCE
    direct_after = used + inst.t[tail][task] + inst.c[task]
    charged_after = inst.t[0][task] + inst.c[task]
    need_after = inst.t[task][head] + inst.c[head] + inst.t[head][sink]
    if head == sink:
        need_after = inst.t[task][sink]

    plans = []
    if kind == "N" and direct_after + need_after <= capacity:
        plans.append(("N", "N"))
    if head != sink and direct_after + inst.t[task][sink] <= capacity:
        plans.append(("N", "R"))
    if tail and charged_after + need_after <= capacity:
        plans.append(("R", "N"))
    if tail and head != sink and not plans:
        plans.append(("R", "R"))

    best = None
    best_key = None
    for before, after in plans:
        arrival = ev.z[tail] + battery.dur(inst, tail, task, before)
        continuation = battery.dur(inst, task, head, after) + ev.tau[head]
        key = (arrival + continuation, (before, after).count("R"), arrival)
        if best_key is None or key < best_key:
            best = Split(tail, head, kind, before, after, arrival, continuation)
            best_key = key
    return best


def _best_split_set(splits, units):
    """Minimize latest arrival plus longest continuation among the chosen units."""
    if len(splits) < units:
        return None
    ordered = sorted(splits, key=lambda item: item.arrival)
    best = None
    for count in range(units, len(ordered) + 1):
        if count < len(ordered) and ordered[count - 1].arrival == ordered[count].arrival:
            continue
        chosen = sorted(ordered[:count], key=lambda item: item.continuation)[:units]
        value = max(item.arrival for item in chosen) + chosen[-1].continuation
        if best is None or value < best[0]:
            best = value, chosen
    return best


def _reinsert(inst, residual, task, rng, deadline, excluded_signatures=()):
    if process_time() >= deadline:
        return None
    finalized = battery.finalize(inst, residual)
    if finalized is None:
        return None
    residual, ev, routes = finalized
    energy = _energy_by_arc(inst, routes) if inst.integrated else None
    out, incoming = residual
    order = [node for node in ev.order if node in (0, inst.n + 1) or out[node]]
    crossing = {}
    ranked = []
    seen = set()

    # Each crossing unit can be split at this topological cut without creating a cycle.
    for tail in order[:-1]:
        if process_time() >= deadline:
            return None
        for predecessor, kind in incoming[tail]:
            crossing.pop((predecessor, tail, kind))
        for head, kind in out[tail]:
            arc = tail, head, kind
            crossing[arc] = [split for used in (energy[arc] if inst.integrated else [0] * out[tail][head, kind])
                             if (split := _split(inst, ev, task, *arc, used)) is not None]
        result = _best_split_set([split for group in crossing.values() for split in group],
                                 inst.r[task])
        if result is None:
            continue
        value, chosen = result
        key = tuple(sorted((x.tail, x.head, x.kind, x.to_task, x.from_task) for x in chosen))
        if key not in seen:
            seen.add(key)
            ranked.append((value, rng.random(), chosen))

    # The cut estimate ranks candidates. The common battery repair and longest-path
    # evaluator decide which complete candidate to return, including downstream shifts.
    best = None
    for _, _, chosen in sorted(ranked, key=lambda item: item[:2])[:3]:
        if process_time() >= deadline:
            break
        trial = battery.copy(residual)
        for split in chosen:
            battery.add(trial, split.tail, split.head, split.kind, -1)
            battery.add(trial, split.tail, task, split.to_task, 1)
            battery.add(trial, task, split.head, split.from_task, 1)
        finalized = battery.finalize(inst, trial)
        if (finalized is not None
                and _signature(finalized[0]) not in excluded_signatures
                and (best is None or finalized[1].cmax < best[1].cmax)):
            best = finalized
    return best


def _signature(solution):
    return tuple(tuple(sorted(row.items())) for row in solution[0])


def destroy_repair_candidates(inst, solution, evaluation, rng, max_candidates, deadline,
                              *, allow_pairs=True):
    """Generate at most max_candidates changed, fully restored typed flows."""
    sink = inst.n + 1
    critical = sorted({node for i, j, _ in evaluation.crit for node in (i, j)
                       if 0 < node < sink})
    charge_critical = sorted({node for i, j, kind in evaluation.crit for node in (i, j)
                              if kind == "R" and 0 < node < sink})
    if not critical:
        return
    seen = {_signature(solution)}
    for attempt in range(max_candidates):
        if process_time() >= deadline:
            break
        focus = charge_critical if charge_critical and attempt % 3 != 2 else critical
        first = rng.choice(focus)
        residual = _bypass(solution, first, sink, rng)
        if allow_pairs and inst.n > 1 and attempt % 2 == 1:
            adjacent = sorted({node for row in (solution[0][first], solution[1][first])
                               for node, _ in row if 0 < node < sink})
            others = adjacent or [node for node in critical if node != first]
            second = rng.choice(others or [node for node in range(1, sink) if node != first])
            residual = _bypass(residual, second, sink, rng)
            if rng.random() < 0.5:
                first, second = second, first
            partial = _reinsert(inst, residual, first, rng, deadline)
            if partial is None:
                continue
            residual, first = partial[0], second
        finalized = _reinsert(inst, residual, first, rng, deadline, seen)
        if finalized is None:
            continue
        candidate = finalized[0]
        signature = _signature(candidate)
        if signature not in seen:
            seen.add(signature)
            yield candidate
