"""CSV summaries of matched Sequential (s) and Integrated (i) runs.

Runs and pairs include partial progress. The other tables require exactly five
distinct matched seeds per instance. Positive gain and a win favor Integrated.
Standard deviations are sample SDs. Blank gains indicate a zero baseline.
CPU comparisons use total_cpu_s (search + final), excluding snapshots.
"""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev
from tempfile import NamedTemporaryFile


_METHODS = ("Sequential", "Integrated")
_KEY = ("instance", "n", "scale")
_RUN = ("method", "seed", "initial_hash", "iterations", "search_cpu_s",
        "final_cpu_s", "total_cpu_s", "job_cpu_s", "wall_s")
_METRICS = ("makespan", "wait", "recharges")
_COSTS = ("iterations", "search_cpu_s", "final_cpu_s", "total_cpu_s")
_PAIR_METRICS = _METRICS + _COSTS
_MEANS = ("mean", "wait", "recharges") + _COSTS
_SCORES = ("mean", "sd", "wait", "recharges")
_OUTCOME = ("gain_pct", "outcome")


def _both(fields):
    return tuple(prefix + k for k in fields for prefix in ("s_", "i_"))


def _scale(n):
    if 52 <= n <= 55:
        return "52-55"
    if 103 <= n <= 107:
        return "103-107"
    return "other"


def _compare(s, i):
    tied = math.isclose(s, i, rel_tol=1e-9, abs_tol=1e-7)
    return {"gain_pct": 100 * (s - i) / s if s else None,
            "outcome": "tie" if tied else "win" if i < s else "loss"}


def _stats(pairs, budget=None):
    """Compute the gain from two means, rather than averaging seed ratios."""
    stats = {"pairs": len(pairs)}
    for pos, prefix in enumerate(("s_", "i_")):
        runs = [pair[pos] for pair in pairs]
        if budget is None:
            values = runs
            for k in _COSTS:
                stats[prefix + k] = fmean(r[k] for r in runs)
        else:
            values = [r["checkpoints"][budget] for r in runs]
        scores = [v["makespan"] for v in values]
        stats[prefix + "mean"] = fmean(scores)
        stats[prefix + "sd"] = stdev(scores)
        for k in ("wait", "recharges"):
            stats[prefix + k] = fmean(v[k] for v in values)
    return {**stats, **_compare(stats["s_mean"], stats["i_mean"])}


def _aggregate(scale, instances):
    gains = [r["gain_pct"] for r in instances if r["gain_pct"] is not None]
    return {
        "scale": scale, "instances": len(instances),
        "pairs": sum(r["pairs"] for r in instances),
        **{k: fmean(r[k] for r in instances) for k in _both(_MEANS)},
        "gains": len(gains), "mean_gain_pct": fmean(gains) if gains else None,
        "wins": sum(r["outcome"] == "win" for r in instances),
        "ties": sum(r["outcome"] == "tie" for r in instances),
        "losses": sum(r["outcome"] == "loss" for r in instances),
    }


def _write(path, columns, rows):
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix="." + path.name,
                            encoding="utf-8", newline="", delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            writer = csv.DictWriter(tmp, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
            tmp.close()
            temp_path.replace(path)
        finally:
            tmp.close()
            temp_path.unlink(missing_ok=True)


def export(rows, out: Path) -> None:
    """Replace five CSVs from a snapshot of validated results, in any order.

    Repeated identical records are harmless. Conflicting records for one
    (instance, seed, method) fail before writing, to prevent cherry-picking.
    Only checkpoint budgets present in all ten records of a complete set
    contribute to checkpoints.csv. Empty tables keep their column headers.
    """
    groups = defaultdict(dict)
    for row in rows:
        key = (row["seed"], row["method"])
        if row["method"] not in _METHODS:
            raise ValueError(f"Unknown method {row['method']!r}")
        group = groups[row["instance"]]
        if key in group:
            if row != group[key]["source"]:
                raise ValueError(f"Conflicting runs for {row['instance']} {key}")
            continue
        group[key] = {
            "source": row, "instance": row["instance"], "n": row["n"],
            "scale": _scale(row["n"]), **{k: row[k] for k in _RUN},
            **{k: row["final"][k] for k in (*_METRICS, "max_trip_energy")},
            "checkpoints": {int(t): v for t, v in row.get("checkpoints", {}).items() if v},
        }

    runs, paired, instances, checkpoints = [], [], [], []
    for name, group in sorted(groups.items()):
        ns = {r["n"] for r in group.values()}
        if len(ns) != 1:
            raise ValueError(f"Inconsistent task counts for {name}")
        n = ns.pop()
        info = {"instance": name, "n": n, "scale": _scale(n)}
        matched = {}
        for seed in sorted({s for s, _ in group}):
            s, i = (group.get((seed, method)) for method in _METHODS)
            if s and i and s["initial_hash"] and s["initial_hash"] == i["initial_hash"]:
                matched[seed] = (s, i)
        complete = len(matched) == 5
        for seed, method in sorted(group):
            r = group[seed, method]
            runs.append({k: v for k, v in r.items() if k not in ("source", "checkpoints")})
            runs[-1].update(paired=int(seed in matched), complete=int(complete and seed in matched))
        for seed, (s, i) in matched.items():
            paired.append({
                **info, "seed": seed, "initial_hash": s["initial_hash"], "complete": int(complete),
                **{prefix + k: r[k] for prefix, r in (("s_", s), ("i_", i)) for k in _PAIR_METRICS},
                **_compare(s["makespan"], i["makespan"]),
            })
        if not complete:
            continue
        pairs = list(matched.values())
        instances.append({**info, **_stats(pairs)})
        budgets = set.intersection(*(set(r["checkpoints"]) for pair in pairs for r in pair))
        for budget in sorted(budgets):
            checkpoints.append({**info, "budget_s": budget, **_stats(pairs, budget)})

    summary = []
    for scale in ("52-55", "103-107", "other", "all"):
        subset = [r for r in instances if scale == "all" or r["scale"] == scale]
        if subset:
            summary.append(_aggregate(scale, subset))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "runs.csv", _KEY + _RUN + _METRICS + ("max_trip_energy", "paired", "complete"), runs)
    _write(out / "paired.csv", _KEY + ("seed", "initial_hash", "complete")
           + _both(_PAIR_METRICS) + _OUTCOME, paired)
    _write(out / "instances.csv", _KEY + ("pairs",) + _both(_SCORES + _COSTS) + _OUTCOME, instances)
    _write(out / "checkpoints.csv", _KEY + ("budget_s", "pairs") + _both(_SCORES) + _OUTCOME, checkpoints)
    _write(out / "summary.csv", ("scale", "instances", "pairs") + _both(_MEANS)
           + ("gains", "mean_gain_pct", "wins", "ties", "losses"), summary)
