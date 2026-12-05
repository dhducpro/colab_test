"""Translate the shared battery MIP builder to Gurobi's Python API."""

from math import isfinite


def _finite_result(value, infinity):
    value = float(value)
    return value if isfinite(value) and abs(value) < infinity else None


def _append_progress(history, elapsed, obj, bound):
    if history and (history[-1]["obj"], history[-1]["bound"]) == (obj, bound):
        return
    history.append({"time": float(elapsed), "obj": obj, "bound": bound})


def _summarize_checkpoints(history, checkpoints):
    results = []
    points = iter(history)
    point = next(points, None)
    last_obj, last_bound = None, None
    for cutoff in sorted(set(checkpoints)):
        while point is not None and point["time"] <= cutoff:
            last_obj, last_bound = point["obj"], point["bound"]
            point = next(points, None)
        results.append({"time": cutoff, "obj": last_obj, "bound": last_bound})
    return results


def _progress_callback(grb, history):
    callback = grb.Callback
    best_obj, best_bound = None, None

    def record(model, where):
        nonlocal best_obj, best_bound
        if where == callback.MIPSOL:
            obj = min(model.cbGet(callback.MIPSOL_OBJBST),
                      model.cbGet(callback.MIPSOL_OBJ))
            bound = model.cbGet(callback.MIPSOL_OBJBND)
        elif where == callback.MIP:
            obj = model.cbGet(callback.MIP_OBJBST)
            bound = model.cbGet(callback.MIP_OBJBND)
        else:
            return
        obj = _finite_result(obj, grb.INFINITY)
        bound = _finite_result(bound, grb.INFINITY)
        if obj is not None and (best_obj is None or obj < best_obj - 1e-9):
            best_obj = obj
        if bound is not None and (best_bound is None or bound > best_bound + 1e-9):
            best_bound = bound
        if (best_obj is not None or best_bound is not None) and (
            not history or (best_obj, best_bound) != (history[-1]["obj"], history[-1]["bound"])
        ):
            _append_progress(history, model.cbGet(callback.RUNTIME), best_obj, best_bound)

    return record


def _populate_model(model, builder, gp):
    grb = gp.GRB
    variables = []
    for lower, upper, cost, integral in zip(builder.lb, builder.ub, builder.cost, builder.integ):
        kind = grb.CONTINUOUS
        if integral:
            kind = grb.BINARY if lower == 0 and upper == 1 else grb.INTEGER
        variables.append(model.addVar(
            lb=lower if isfinite(lower) else -grb.INFINITY,
            ub=upper if isfinite(upper) else grb.INFINITY,
            obj=cost,
            vtype=kind,
        ))
    for row, lower, upper in zip(builder.rows, builder.rlo, builder.rhi):
        terms = [(coef, variables[index]) for index, coef in row.items() if coef]
        expr = gp.LinExpr([coef for coef, _ in terms], [var for _, var in terms])
        if lower == upper:
            model.addLConstr(expr, grb.EQUAL, lower)
        else:
            if isfinite(lower):
                model.addLConstr(expr, grb.GREATER_EQUAL, lower)
            if isfinite(upper):
                model.addLConstr(expr, grb.LESS_EQUAL, upper)
    return variables


def solve_gurobi(builder, time_limit, seed, checkpoints, start=None):
    """Return solver statistics, primal values and an optimality flag."""
    try:
        import gurobipy as gp
    except ImportError as error:
        raise RuntimeError("Install gurobipy and configure a Gurobi license to use solver='gurobi'.") from error

    grb = gp.GRB
    history = []
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as model:
            model.Params.TimeLimit = time_limit
            model.Params.Threads = 1
            model.Params.Seed = seed
            model.Params.MIPGap = 0.0
            model.Params.MIPGapAbs = 0.0
            variables = _populate_model(model, builder, gp)
            if start is not None:
                model.update()
                for index, value in start.items():
                    variables[index].Start = value
            model.optimize(_progress_callback(grb, history))

            status = int(model.Status)
            optimal = status == grb.OPTIMAL
            message = next((name for name in dir(grb.Status)
                            if name.isupper() and getattr(grb.Status, name) == status),
                           str(status))
            has_incumbent = model.SolCount > 0
            x = model.getAttr(grb.Attr.X, variables) if has_incumbent else None
            obj = float(model.ObjVal) if has_incumbent else None
            try:
                bound = _finite_result(model.ObjBound, grb.INFINITY)
            except (AttributeError, gp.GurobiError):
                bound = None
            if bound is None and history:
                bound = history[-1]["bound"]
            gap = None
            if optimal:
                gap = 0.0
            elif has_incumbent:
                gap = _finite_result(model.MIPGap, grb.INFINITY)
            runtime = float(model.Runtime)
            if obj is not None or bound is not None:
                _append_progress(history, runtime, obj, bound)
            summary = dict(
                solver="gurobi", status=status, message=message, time=runtime,
                obj=obj, bound=bound, gap=gap, nvars=len(variables),
                nrows=int(model.NumConstrs), nint=int(sum(builder.integ)),
                seed=seed, threads=1, history=history,
                checkpoints=_summarize_checkpoints(history, checkpoints),
                mip_start_provided=start is not None,
            )
    return summary, x, optimal
