"""Exact MIP for the PDP-CR with batteries recharged at the depot (full recharge, constant
duration theta, unlimited chargers), solved with HiGHS.

Energy: consumption equals distance (travel and processing), waiting is free, capacity Q.
A recharge between tasks i and j is a trip d_i -> depot -> p_j of duration
t[i][sink] + theta + t[0][j]; the robot arrives at p_j having consumed t[0][j].

Robots stay anonymous: every unit of flow carries the consumption a of its robot on arrival
at a task (integer data). State (k, a) = robots arriving at task k with consumption a, with
a in [t0k, Q - c_k - t_k,sink] (the robot must be able to process k and return).
"""
from collections import defaultdict

import numpy as np

from .mip_models import Builder


def levels(inst, k):
    sink = inst.n + 1
    return range(inst.t[0][k], inst.Q - inst.c[k] - inst.t[k][sink] + 1)


def build(inst, UB, energy_cut=True):
    n, m, r, c, t, Q, th = inst.n, inst.m, inst.r, inst.c, inst.t, inst.Q, inst.theta
    sink = n + 1
    N = range(1, n + 1)
    B = Builder()
    V = {}                                    # name -> variable index (for decoding)
    Cmax = B.var(0, UB, cost=1.0); V["Cmax"] = Cmax
    z = {k: B.var(t[0][k], UB - c[k] - t[k][sink]) for k in N}
    for k in N:
        V["z", k] = z[k]
    h0 = {k: B.var(0, min(m, r[k]), integer=True) for k in N}        # source -> k
    idle = B.var(0, m, integer=True)
    hN, hR, hS = {}, {}, {}                   # normal, recharge, sink, indexed by departure state
    arrive = defaultdict(dict)                # (k, a) -> {var: 1}
    depart = defaultdict(dict)
    for k in N:
        arrive[k, t[0][k]][h0[k]] = 1
        V["h0", k] = h0[k]
    for i in N:
        for a in levels(inst, i):
            lam = a + c[i]                    # consumption when leaving d_i
            for k in N:
                if k == i:
                    continue
                u = min(r[i], r[k])
                b = lam + t[i][k]             # consumption on arrival at p_k
                if t[0][k] <= b <= Q - c[k] - t[k][sink]:
                    v = B.var(0, u, integer=True); hN[i, k, a] = v
                    depart[i, a][v] = 1; arrive[k, b][v] = 1
                v = B.var(0, u, integer=True); hR[i, k, a] = v     # always energy-feasible
                depart[i, a][v] = 1; arrive[k, t[0][k]][v] = 1
            v = B.var(0, r[i], integer=True); hS[i, a] = v
            depart[i, a][v] = 1
    for key in set(arrive) | set(depart):    # conservation of robots in every state
        coefs = defaultdict(float)
        for v, a in arrive.get(key, {}).items():
            coefs[v] += a
        for v, a in depart.get(key, {}).items():
            coefs[v] -= a
        B.con(dict(coefs), 0, 0)
    for k in N:                               # r_k robots arrive at task k
        coefs = defaultdict(float)
        for a in levels(inst, k):
            for v, w in arrive.get((k, a), {}).items():
                coefs[v] += w
        B.con(dict(coefs), r[k], r[k])
    B.con({**{h0[k]: 1 for k in N}, idle: 1}, m, m)
    # aggregated arc flows, binary arc indicators, precedence constraints
    F, G = defaultdict(dict), defaultdict(dict)
    for (i, k, a), v in hN.items():
        F[i, k][v] = 1
    for (i, k, a), v in hR.items():
        G[i, k][v] = 1
    zmax = {i: UB - c[i] - t[i][sink] for i in N}
    for kind, agg in (("N", F), ("R", G)):
        for (i, k), coefs in agg.items():
            u = min(r[i], r[k])
            x = B.var(0, 1, integer=True); V["x" + kind, i, k] = x
            B.con({**coefs, x: -1}, 0, np.inf)                  # flow >= x
            B.con({**coefs, x: -u}, -np.inf, 0)                 # flow <= u x
            d = c[i] + (t[i][k] if kind == "N" else t[i][sink] + th + t[0][k])
            M = zmax[i] + d - t[0][k]
            if M > 0:
                B.con({z[k]: 1, z[i]: -1, x: -M}, d - M, np.inf)
            else:
                B.con({z[k]: 1, z[i]: -1}, d, np.inf)
    for k in N:                               # makespan
        B.con({Cmax: 1, z[k]: -1}, c[k] + t[k][sink], np.inf)
    # robot-time: processing + travel + recharges <= m Cmax
    coefs = {Cmax: m}
    for k in N:
        coefs[h0[k]] = coefs.get(h0[k], 0) - t[0][k]
    for (i, k, a), v in hN.items():
        coefs[v] = -t[i][k]
    for (i, k, a), v in hR.items():
        coefs[v] = -(t[i][sink] + th + t[0][k])
    for (i, a), v in hS.items():
        coefs[v] = -t[i][sink]
    B.con(coefs, sum(r[k] * c[k] for k in N), np.inf)
    if energy_cut:
        # each robot makes (1 + its recharges) trips of at most Q energy:
        # total energy <= Q * (m + number of recharges)
        e = {}
        for k in N:
            e[h0[k]] = t[0][k]
        for (i, k, a), v in hN.items():
            e[v] = t[i][k]
        for (i, k, a), v in hR.items():
            e[v] = t[i][sink] + t[0][k] - Q
        for (i, a), v in hS.items():
            e[v] = t[i][sink]
        B.con(e, -np.inf, Q * m - sum(r[k] * c[k] for k in N))
    V.update({("hN",) + key: v for key, v in hN.items()})
    V.update({("hR",) + key: v for key, v in hR.items()})
    V.update({("hS",) + key: v for key, v in hS.items()})
    V["idle"] = idle
    return B, V


def decode_routes(inst, V, x):
    """Decompose the level-indexed flow into m robot routes [(node, kind), ...]."""
    n, t, c = inst.n, inst.t, inst.c
    val = lambda v: int(round(x[v]))
    rem = {key: val(v) for key, v in V.items() if isinstance(key, tuple) and key[0] in ("hN", "hR", "hS")}
    routes = []
    for k in range(1, n + 1):
        for _ in range(val(V["h0", k])):
            routes.append([(k, "N")])
    for _ in range(val(V["idle"])):
        routes.append([(n + 1, "N")])
    for route in routes:
        node, a = route[-1][0], None
        if node == n + 1:
            continue
        a = t[0][node]
        while True:
            nxt = None
            for key, cnt in rem.items():
                if cnt > 0 and key[1] == node and key[-1] == a:
                    nxt = key; break
            assert nxt is not None, "decomposition failed"
            rem[nxt] -= 1
            if nxt[0] == "hS":
                route.append((n + 1, "N")); break
            k = nxt[2]
            if nxt[0] == "hN":
                route.append((k, "N")); a = a + c[node] + t[node][k]
            else:
                route.append((k, "R")); a = t[0][k]
            node = k
    assert all(v == 0 for v in rem.values())
    return routes


def verify_routes(inst, routes):
    """Independent check: requirements, energy per trip, schedule; returns the makespan."""
    n, m, r, c, t, Q, th = inst.n, inst.m, inst.r, inst.c, inst.t, inst.Q, inst.theta
    sink = n + 1
    assert len(routes) == m
    count = defaultdict(int)
    arcs = defaultdict(int)
    for route in routes:
        prev, used = 0, 0
        for (k, kind) in route:
            if k == sink:
                used += t[prev][sink]
                assert used <= Q + 1e-9, "energy violated before returning"
                arcs[prev, sink, "N"] += 1
                break
            if kind == "R":
                assert used + t[prev][sink] <= Q + 1e-9, "energy violated before recharging"
                used = t[0][k]
            else:
                used += t[prev][k]
            used += c[k]
            assert used <= Q + 1e-9, "energy violated during a task"
            count[k] += 1
            arcs[prev, k, kind] += 1
            prev = k
    assert all(count[k] == r[k] for k in range(1, n + 1)), "requirements"
    # earliest-start schedule of the flow graph with arc kinds
    succ = defaultdict(list)
    indeg = defaultdict(int)
    for (i, k, kind) in arcs:
        succ[i].append((k, kind)); indeg[k] += 1
    z = defaultdict(float)
    order, stack = [], [0]
    while stack:
        v = stack.pop(); order.append(v)
        for (w, kind) in succ[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                stack.append(w)
    assert len(order) == n + 2, "cycle"
    for v in order:
        for (w, kind) in succ[v]:
            d = c[v] + (t[v][w] if kind == "N" else t[v][sink] + th + t[0][w])
            z[w] = max(z[w], z[v] + d)
    return z[sink]
