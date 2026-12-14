"""Tabu search for the PDP-CR with depot recharging (full recharge, constant duration).

A solution is a flow graph with two arc kinds: 'N' (direct) and 'R' (via the depot, with a
recharge). out[i][(j, kind)] = inn[j][(i, kind)] = number of robots.
Every candidate is made energy-feasible by repair(): in topological order, the robots that
arrive at a task are assigned to its outgoing units (least-used robot to the most demanding
unit); a direct unit that the assigned robot cannot complete becomes a recharge unit.
Energy does not depend on times, so the repair is purely structural.
"""
from collections import deque, defaultdict

ENERGY_TOLERANCE = 1e-9

# ---------------------------------------------------------------- solutions
def empty(n):
    return [dict() for _ in range(n + 2)], [dict() for _ in range(n + 2)]


def copy(sol):
    return [d.copy() for d in sol[0]], [d.copy() for d in sol[1]]


def add(sol, i, j, kind, q):
    out, inn = sol
    v = out[i].get((j, kind), 0) + q
    assert v >= 0
    if v == 0:
        out[i].pop((j, kind), None); inn[j].pop((i, kind), None)
    else:
        out[i][(j, kind)] = v; inn[j][(i, kind)] = v


def dur(inst, i, j, kind):
    sink = inst.n + 1
    if kind == "N":
        return inst.c[i] + inst.t[i][j]
    tab = getattr(inst, "durR", None)        # recharge durations of the current solution
    if tab is not None and (i, j) in tab:
        return tab[i, j]
    return inst.c[i] + inst.t[i][sink] + inst.theta + inst.t[0][j]


class Ev:
    pass


def evaluate(inst, sol):
    out, inn = sol
    N2 = inst.n + 2
    preds = [set(i for (i, _) in inn[v]) for v in range(N2)]
    succs = [set(j for (j, _) in out[v]) for v in range(N2)]
    indeg = [len(preds[v]) for v in range(N2)]
    q = deque(v for v in range(N2) if indeg[v] == 0)
    order = []
    while q:
        v = q.popleft(); order.append(v)
        for w in succs[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                q.append(w)
    if len(order) < N2:
        return None
    z = [0] * N2
    for v in order:
        for (w, kind) in out[v]:
            z[w] = max(z[w], z[v] + dur(inst, v, w, kind))
    tau = [0] * N2
    for v in reversed(order):
        tau[v] = max([dur(inst, v, w, kind) + tau[w] for (w, kind) in out[v]], default=0)
    e = Ev()
    e.order, e.z, e.tau, e.cmax = order, z, tau, z[inst.n + 1]
    e.pos = [0] * N2
    for k, v in enumerate(order):
        e.pos[v] = k
    e.crit = [(v, w, kind) for v in order for (w, kind) in out[v]
              if abs(z[v] + dur(inst, v, w, kind) + tau[w] - e.cmax) < 1e-9]
    return e


def direct_routes(inst, sol, order):
    """Decompose the direct flow by ID only, without consulting battery levels."""
    routes = [[] for _ in range(inst.m)]
    at = defaultdict(list)
    at[0] = list(range(inst.m))
    for i in order:
        if i == inst.n + 1:
            continue
        ids = iter(sorted(at[i]))
        for (j, kind), count in sorted(sol[0][i].items()):
            if kind != "N":
                raise ValueError("Recharge arc in sequential route search")
            for _ in range(count):
                k = next(ids)
                routes[k].append((j, "N"))
                at[j].append(k)
    return routes


def repair(inst, sol, order):
    """Make the flow graph energy-feasible (in place); returns the robot routes."""
    if not inst.integrated:
        return direct_routes(inst, sol, order)
    n, c, t, Q = inst.n, inst.c, inst.t, inst.Q
    sink = n + 1
    out = sol[0]
    arrive = defaultdict(list)       # node -> [(consumption on arrival, robot id)]
    routes = [[] for _ in range(inst.m)]
    rid = 0
    for (k, kind), f in sorted(out[0].items()):
        if k == sink:
            continue
        for _ in range(f):
            arrive[k].append((t[0][k], rid)); routes[rid].append((k, "N")); rid += 1
    for v in order:
        if v in (0, sink):
            continue
        robots = sorted(arrive[v])
        units = []
        for (k, kind), f in out[v].items():
            need = t[v][sink] if (k == sink or kind == "R") else t[v][k] + c[k] + t[k][sink]
            units += [(need, k, kind)] * f
        # direct units first, most demanding first; recharge and sink units, which are
        # always feasible, receive the most-used robots
        units.sort(key=lambda u: (u[1] == sink or u[2] == "R", -u[0]))
        for (a, robot), (need, k, kind) in zip(robots, units):
            lam = a + c[v]
            if k == sink:
                routes[robot].append((sink, "N")); continue
            if kind == "N" and lam + need > Q + ENERGY_TOLERANCE:
                add(sol, v, k, "N", -1); add(sol, v, k, "R", 1); kind = "R"
            arrive[k].append((lam + t[v][k] if kind == "N" else t[0][k], robot))
            routes[robot].append((k, kind))
    for (k, kind), f in out[0].items():
        if k == sink:
            for _ in range(f):
                routes[rid].append((sink, "N")); rid += 1
    return routes


def finalize(inst, sol):
    """Repair energy and evaluate; returns (sol, ev, routes) or None if cyclic."""
    e = evaluate(inst, sol)
    if e is None:
        return None
    routes = repair(inst, sol, e.order)
    return sol, evaluate(inst, sol), routes


# ------------------------------------------------------------- construction
def construct(inst, rng, randomize):
    """Battery-aware list scheduling; a robot recharges when it could not otherwise
    process the task and return."""
    n, m, r, c, t, Q, th = inst.n, inst.m, inst.r, inst.c, inst.t, inst.Q, inst.theta
    sink = n + 1
    keys = {j: (-r[j], rng.random() if randomize else 0, j) for j in range(1, n + 1)}
    if randomize and rng.random() < 0.5:
        keys = {j: (rng.random(),) for j in range(1, n + 1)}
    sol = empty(n)
    last, rel, used = [0] * m, [0] * m, [0] * m
    for j in sorted(range(1, n + 1), key=lambda j: keys[j]):
        opts = []
        for k in range(m):
            if not inst.integrated or used[k] + t[last[k]][j] + c[j] + t[j][sink] <= Q + ENERGY_TOLERANCE:
                opts.append((rel[k] + t[last[k]][j], k, "N"))
            else:
                opts.append((rel[k] + (t[last[k]][sink] + th if last[k] else 0) + t[0][j], k, "R"))
        opts.sort(key=lambda o: (o[0], rng.random()))
        chosen = opts[:r[j]]
        zj = max(o[0] for o in chosen)
        for (_, k, kind) in chosen:
            if last[k] == 0:
                kind = "N"
            add(sol, last[k], j, kind, 1)
            used[k] = (t[last[k]][j] if kind == "N" else t[0][j]) + (used[k] if kind == "N" else 0) + c[j]
            last[k], rel[k] = j, zj + c[j]
    for k in range(m):
        add(sol, last[k], sink, "N", 1)
    return finalize(inst, sol)


# -------------------------------------------------------------------- moves
def legal(i, j, kind, sink):
    return "N" if (i == 0 or j == sink) else kind


def reroute_moves(inst, sol, ev, rng, k):
    sink = inst.n + 1
    i, j, ki = max(ev.crit, key=lambda a: (dur(inst, *a), rng.random()))
    arcs = [(u, v, kv) for u in range(inst.n + 1) for (v, kv) in sol[0][u]
            if u not in (i, j) and v not in (i, j)]
    rng.shuffle(arcs)
    res = []
    for (u, v, kv) in arcs[:k]:
        q = min(sol[0][i][(j, ki)], sol[0][u][(v, kv)])
        s = copy(sol)
        add(s, i, j, ki, -q); add(s, u, v, kv, -q)
        add(s, i, v, legal(i, v, ki, sink), q); add(s, u, j, legal(u, j, kv, sink), q)
        res.append((s, ("rr", ((i, v), (u, j)), ((i, j), (u, v)))))
    return res


def reverse_moves(inst, sol, ev, rng, k):
    n, sink = inst.n, inst.n + 1
    res = []
    crit = [a for a in ev.crit if a[0] != 0 and a[1] != sink]
    rng.shuffle(crit)
    for (a, b, kab) in crit[:k]:
        s = copy(sol)
        out, inn = s
        q = out[a][(b, kab)]
        preds = sorted(inn[a].items(), key=lambda x: ev.z[x[0][0]] + dur(inst, x[0][0], a, x[0][1]))
        succs = sorted(out[b].items(), key=lambda x: inst.t[b][x[0][0]])
        if any(u == b for (u, _), _ in preds) or any(w == a for (w, _), _ in succs):
            continue
        add(s, a, b, kab, -q); add(s, b, a, "N", q)
        rem = q
        for (u, ku), f in preds:
            if rem == 0:
                break
            d = min(f, rem); add(s, u, a, ku, -d); add(s, u, b, legal(u, b, ku, sink), d); rem -= d
        if rem:
            continue
        rem = q
        for (w, kw), f in succs:
            if rem == 0:
                break
            d = min(f, rem); add(s, b, w, kw, -d); add(s, a, w, legal(a, w, kw, sink), d); rem -= d
        if rem:
            continue
        res.append((s, ("rv", ((b, a),), ((a, b),))))
    return res


def redistribute(inst, sol, ev, zeta, rng):
    """Algorithm 3 of Nguyen et al. with parallel direct/recharge arcs across the cut."""
    sink = inst.n + 1
    s = copy(sol)
    out, inn = s
    kinds = ("N", "R") if inst.integrated else ("N",)
    left = set(ev.order[:zeta])
    right = [v for v in ev.order[zeta:]]
    delta = lambda i, j, kind: ev.z[i] + dur(inst, i, j, kind) + ev.tau[j]
    theta = ev.cmax
    while True:
        cross = [(i, j, kd) for i in left for (j, kd) in out[i] if j not in left]
        amax = [a for a in cross if delta(*a) >= theta - 1e-9]
        if not amax:
            theta = max(delta(*a) for a in cross); continue
        a0, b0, k0 = rng.choice(amax)
        moved = False
        while out[a0].get((b0, k0), 0) > 0:
            par_l, par_r = {a0: None}, {}
            dq, found = deque([a0]), None
            def incr_ok(i, j, kd):
                tot = out[i].get((j, "N"), 0) + out[i].get((j, "R"), 0)
                return delta(i, j, kd) < theta - 1e-9 and tot < min(inst.r[i], inst.r[j])
            while dq and found is None:
                i = dq.popleft()
                if i != a0:
                    for kd in kinds:
                        if legal(i, b0, kd, sink) == kd and incr_ok(i, b0, kd):
                            found = (i, kd); break
                    if found:
                        break
                for j in right:
                    if j == b0 or j in par_r:
                        continue
                    for kd in kinds:
                        if legal(i, j, kd, sink) == kd and incr_ok(i, j, kd):
                            par_r[j] = (i, kd)
                            for (i2, k2) in inn[j]:
                                if i2 in left and i2 not in par_l:
                                    par_l[i2] = (j, k2); dq.append(i2)
                            break
            if found is None:
                break
            i, kd = found
            incs, decs, cur = [(i, b0, kd)], [], i
            while cur != a0:
                j, k2 = par_l[cur]; decs.append((cur, j, k2))
                p, kp = par_r[j]; incs.append((p, j, kp)); cur = p
            d = out[a0][(b0, k0)]
            for (x, y, kk) in decs:
                d = min(d, out[x][(y, kk)])
            add(s, a0, b0, k0, -d)
            for (x, y, kk) in decs:
                add(s, x, y, kk, -d)
            for (x, y, kk) in incs:
                add(s, x, y, kk, d)
            moved = True
        if out[a0].get((b0, k0), 0) > 0:
            break
        cross = [(i, j, kd) for i in left for (j, kd) in out[i] if j not in left]
        theta = min(theta, max(delta(*a) for a in cross))
    return s


def toggle_moves(inst, sol, ev, rng, k):
    """Remove recharges (critical ones first) or add a recharge on a non-critical arc."""
    sink = inst.n + 1
    crit = set(ev.crit)
    rech = [(i, j) for i in range(1, inst.n + 1) for (j, kd) in sol[0][i] if kd == "R"]
    rech.sort(key=lambda a: ((a[0], a[1], "R") not in crit, rng.random()))
    norm = [(i, j) for i in range(1, inst.n + 1) for (j, kd) in sol[0][i]
            if kd == "N" and j != sink and (i, j, "N") not in crit]
    rng.shuffle(norm)
    res = []
    for (i, j) in rech[:k]:
        s = copy(sol); add(s, i, j, "R", -1); add(s, i, j, "N", 1); res.append((s, ("tg", ((i, j),), ((i, j),))))
    for (i, j) in norm[:k]:
        s = copy(sol); add(s, i, j, "N", -1); add(s, i, j, "R", 1); res.append((s, ("tg", ((i, j),), ((i, j),))))
    return res
