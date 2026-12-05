"""Two exact MIP formulations of the PDP-CR on parallel-aisle grids, solved with HiGHS.

Model A: flow-based big-M model of Nguyen et al. (constraints (1)-(12)), with bounds
         z_j in [t_0j, UB - c_j - t_j,sink] and arc-specific big-M values.
Model B: time-expanded robot flow on the corridor graph of the warehouse
         (task points, aisle ends, depot), task arcs carrying exactly r_j robots.
Both use the same upper bound UB (makespan of a heuristic solution).
"""
import heapq
import time
from collections import defaultdict

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix

class Builder:
    def __init__(self):
        self.lb, self.ub, self.cost, self.integ = [], [], [], []
        self.rows, self.rlo, self.rhi = [], [], []

    def var(self, lb, ub, cost=0.0, integer=False):
        self.lb.append(lb); self.ub.append(ub); self.cost.append(cost); self.integ.append(1 if integer else 0)
        return len(self.lb) - 1

    def con(self, coefs, lo, hi):
        self.rows.append(coefs); self.rlo.append(lo); self.rhi.append(hi)

    def solve(self, relax=False, time_limit=60.0, mip_rel_gap=None):
        nv = len(self.lb)
        data, ri, ci = [], [], []
        for r, coefs in enumerate(self.rows):
            for v, a in coefs.items():
                if a != 0:
                    data.append(a); ri.append(r); ci.append(v)
        A = csr_matrix((data, (ri, ci)), shape=(len(self.rows), nv))
        integ = np.zeros(nv) if relax else np.array(self.integ)
        t0 = time.time()
        options = dict(time_limit=time_limit, disp=False)
        if mip_rel_gap is not None:
            options["mip_rel_gap"] = mip_rel_gap
        res = milp(c=np.array(self.cost), integrality=integ, bounds=Bounds(self.lb, self.ub),
                   constraints=LinearConstraint(A, self.rlo, self.rhi),
                   options=options)
        el = time.time() - t0
        out = dict(status=int(res.status), message=res.message, time=round(el, 2),
                   obj=None if res.x is None else float(res.fun), nvars=nv, nrows=len(self.rows),
                   nint=int(sum(self.integ)))
        if not relax:
            out["bound"] = getattr(res, "mip_dual_bound", None)
            out["gap"] = getattr(res, "mip_gap", None)
        return out, res


def model_A(inst, UB, strengthen=False):
    """Big-M flow model of the starting paper (strengthen=True adds valid inequalities)."""
    n, m, r, c, t = inst.n, inst.m, inst.r, inst.c, inst.t
    B = Builder()
    sink = n + 1
    z = {}
    z[0] = B.var(0, 0)
    for j in range(1, n + 1):
        z[j] = B.var(t[0][j], UB - c[j] - t[j][sink])
    z[sink] = B.var(0, UB, cost=1.0)
    x, f = {}, {}
    for i in range(0, n + 1):
        for j in range(1, n + 2):
            if i == j:
                continue
            u = min(r[i], r[j])
            x[i, j] = B.var(0, 1, integer=True)
            f[i, j] = B.var(0, u, integer=True)
            B.con({f[i, j]: 1, x[i, j]: -1}, 0, np.inf)          # f >= x
            B.con({f[i, j]: 1, x[i, j]: -u}, -np.inf, 0)         # f <= u x
            zi_max = 0 if i == 0 else UB - c[i] - t[i][sink]
            zj_min = 0 if j == sink else t[0][j]
            M = zi_max + c[i] + t[i][j] - zj_min
            if M > 0:   # z_j - z_i - M x_ij >= c_i + t_ij - M
                B.con({z[j]: 1, z[i]: -1, x[i, j]: -M}, c[i] + t[i][j] - M, np.inf)
            else:
                B.con({z[j]: 1, z[i]: -1}, c[i] + t[i][j], np.inf)
    if strengthen:
        for j in range(1, n + 1):          # robots of j must still reach the sink
            B.con({z[sink]: 1, z[j]: -1}, c[j] + t[j][sink], np.inf)
        coefs = {z[sink]: m}               # workload: sum of robot path lengths <= m * Cmax
        for (i, j), v in f.items():
            coefs[v] = coefs.get(v, 0) - t[i][j]
        B.con(coefs, sum(r[j] * c[j] for j in range(1, n + 1)), np.inf)
    B.con({f[0, j]: 1 for j in range(1, n + 2)}, m, m)
    B.con({f[i, sink]: 1 for i in range(0, n + 1)}, m, m)
    for j in range(1, n + 1):
        B.con({f[i, j]: 1 for i in range(0, n + 1) if i != j}, r[j], r[j])
        B.con({f[j, k]: 1 for k in range(1, n + 2) if k != j}, r[j], r[j])
    return B


def corridor_graph(inst, A_aisles, Y, spacing):
    """Corridor graph of a parallel-aisle warehouse: task cells, aisle ends, depot."""
    cells = {inst.depot}
    for p in inst.P + inst.D:
        cells.add(tuple(p))
    xs = [spacing * a for a in range(A_aisles)]
    for x in xs:
        cells.add((x, 0)); cells.add((x, Y))
    edges = defaultdict(dict)

    def add(a, b, l):
        if a != b:
            edges[a][b] = l; edges[b][a] = l

    for x in xs:
        col = sorted(y for (cx, y) in cells if cx == x)
        for y1, y2 in zip(col, col[1:]):
            add((x, y1), (x, y2), y2 - y1)
    for x1, x2 in zip(xs, xs[1:]):
        add((x1, 0), (x2, 0), x2 - x1)
        add((x1, Y), (x2, Y), x2 - x1)
    return sorted(cells), edges


def dijkstra(edges, s):
    d = {s: 0}
    pq = [(0, s)]
    while pq:
        dv, v = heapq.heappop(pq)
        if dv > d[v]:
            continue
        for w, l in edges[v].items():
            if dv + l < d.get(w, 1e18):
                d[w] = dv + l
                heapq.heappush(pq, (dv + l, w))
    return d


def model_B(inst, UB, A_aisles, Y, spacing, strengthen=False):
    """Time-expanded robot flow on the corridor graph."""
    n, m, r, c, t = inst.n, inst.m, inst.r, inst.c, inst.t
    cells, edges = corridor_graph(inst, A_aisles, Y, spacing)
    dep = inst.depot
    dist_dep = dijkstra(edges, dep)
    # check that the corridor graph reproduces the instance distances exactly
    for i in range(0, n + 1):
        di = dijkstra(edges, tuple(inst.loc_d[i]))
        for j in range(1, n + 2):
            if i != j and not (i == 0 and j == n + 1):
                assert di[tuple(inst.loc_p[j])] == t[i][j], ("distance mismatch", i, j)
    T = int(UB)
    B = Builder()
    Cmax = B.var(0, T, cost=1.0)
    inflow = defaultdict(dict)   # (v, time) -> {var: coef}
    outflow = defaultdict(dict)
    away = {}                    # var -> robot-time spent away from the depot

    def ok(v, time_):            # reachable from the depot and able to return by T
        return dist_dep[v] <= time_ and time_ + dist_dep[v] <= T

    for v in cells:
        for tt in range(T):
            if ok(v, tt) and ok(v, tt + 1):
                w = B.var(0, m, integer=True)
                outflow[v, tt][w] = 1; inflow[v, tt + 1][w] = 1
                if v != dep:
                    away[w] = 1
        for wv, l in edges[v].items():
            for tt in range(T - l + 1):
                if ok(v, tt) and ok(wv, tt + l):
                    a = B.var(0, m, integer=True)
                    outflow[v, tt][a] = 1; inflow[wv, tt + l][a] = 1
                    away[a] = l
    sink = n + 1
    for j in range(1, n + 1):
        pj, dj = tuple(inst.loc_p[j]), tuple(inst.loc_d[j])
        ys = {}
        for tt in range(t[0][j], T - c[j] - t[j][sink] + 1):
            y = B.var(0, 1, integer=True)
            ys[tt] = y
            outflow[pj, tt][y] = r[j]
            inflow[dj, tt + c[j]][y] = r[j]
            away[y] = r[j] * c[j]
        B.con({y: 1 for y in ys.values()}, 1, 1)
        coefs = {Cmax: 1}
        for tt, y in ys.items():
            coefs[y] = -(tt + c[j] + t[j][sink])
        B.con(coefs, 0, np.inf)
    if strengthen:   # every robot is away from the depot only within [0, Cmax]
        coefs = {v: -a for v, a in away.items()}
        coefs[Cmax] = m
        B.con(coefs, 0, np.inf)
    keys = set(inflow) | set(outflow)
    for key in keys:
        v, tt = key
        coefs = defaultdict(float)
        for var, a in outflow.get(key, {}).items():
            coefs[var] += a
        for var, a in inflow.get(key, {}).items():
            coefs[var] -= a
        supply = 0
        if key == (dep, 0):
            supply = m          # out - in = m
        if key == (dep, T):
            supply = -m         # out - in = -m (all robots back at T)
        B.con(dict(coefs), supply, supply)
    if (dep, T) not in keys:
        raise ValueError("depot at T unreachable")
    return B, len(cells), sum(len(e) for e in edges.values()) // 2, T
