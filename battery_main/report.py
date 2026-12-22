"""Reports distinguish complete experiments from rolling partial progress."""
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean, stdev
from tempfile import NamedTemporaryFile

from methods import METHODS


def write_csv(path, columns, rows):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                            prefix="partial-", suffix=".tmp", delete=False) as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        tmp = Path(fh.name)
    tmp.replace(path)


def export(records, out, seeds):
    out = Path(out)
    groups = defaultdict(dict)
    runs, traces, anytime = [], [], []
    for r in sorted(records, key=lambda x: (x["instance"], x["method"], x["seed"])):
        key = r["method"], r["seed"]
        if key in groups[r["instance"]]:
            raise ValueError("Duplicate result")
        groups[r["instance"]][key] = r
        runs.append(dict(instance=r["instance"], n=r["n"], method=r["method"], seed=r["seed"],
                         initial_hash=r["initial_hash"], makespan=r["final"]["makespan"],
                         initial_makespan=r["initial"]["makespan"],
                         before_polish=r["before_polish"], wait=r["final"]["wait"],
                         recharges=r["final"]["recharges"], total_energy=r["final"]["total_energy"],
                         budget_s=r["budget_s"], iterations=r["iterations"],
                         construction_cpu_s=r["construction_cpu_s"], search_cpu_s=r["search_cpu_s"],
                         polish_cpu_s=r["polish_cpu_s"], solver_cpu_s=r["solver_cpu_s"],
                         verification_cpu_s=r["verification_cpu_s"], wall_s=r["wall_s"],
                         cpu=r["environment"]["cpu"]))
        traces.extend(dict(instance=r["instance"], method=r["method"], seed=r["seed"],
                           cpu_s=t, iteration=i, best_makespan=z) for t, i, z in r["trace"])
        checkpoints = sorted({float(r["budget_s"]),
                              *(t for t in (30, 60, 120, 300, 600, 720) if t <= r["budget_s"])})
        for checkpoint in checkpoints:
            available = [z for t, _, z in r["trace"] if t <= checkpoint]
            anytime.append(dict(instance=r["instance"], method=r["method"], seed=r["seed"],
                                cpu_s=checkpoint, best_makespan=available[-1] if available else "",
                                solver_finished=int(r["solver_cpu_s"] <= checkpoint)))
    partial, complete, paired = [], [], []
    for name, group in sorted(groups.items()):
        required = {(m, s) for m in METHODS for s in ([0] if m == "Calvo-adapted" else seeds)}
        done = set(group) == required
        if len({x["initial_hash"] for x in group.values()}) != 1:
            raise ValueError(f"Unmatched initial schedules: {name}")
        for method in METHODS:
            subset = [r for (m, _), r in group.items() if m == method]
            if not subset:
                continue
            scores = [r["final"]["makespan"] for r in subset]
            row = dict(instance=name, n=subset[0]["n"], method=method, runs=len(subset),
                       expected_runs=1 if method == "Calvo-adapted" else len(seeds),
                       complete=int(done), mean=fmean(scores), best=min(scores), worst=max(scores),
                       sd=stdev(scores) if len(scores)>1 else "",
                       wait=fmean(r["final"]["wait"] for r in subset),
                       recharges=fmean(r["final"]["recharges"] for r in subset),
                       total_energy=fmean(r["final"]["total_energy"] for r in subset),
                       cpu_s=fmean(r["solver_cpu_s"] for r in subset))
            partial.append(row)
            if done:
                complete.append(row)
        for seed in seeds:
            for reference in ("ALNS", "GA"):
                if ("TSR", seed) in group and (reference, seed) in group:
                    t, a = group["TSR", seed], group[reference, seed]
                    paired.append(dict(instance=name, seed=seed, reference=reference,
                                       complete=int(done), tsr=t["final"]["makespan"],
                                       reference_makespan=a["final"]["makespan"],
                                       initial_hash=t["initial_hash"],
                                       gain_pct=100*(a["final"]["makespan"]-t["final"]["makespan"])
                                       /a["final"]["makespan"]))
    main_table = []
    names = sorted({r["instance"] for r in complete})
    for name in names:
        rows = {r["method"]: r for r in complete if r["instance"] == name}
        row = dict(instance=name, n=rows["TSR"]["n"])
        for method, label in (("Calvo-adapted", "calvo"), ("TSR", "tsr"), ("ALNS", "alns"), ("GA", "ga")):
            row.update({label + "_" + k: rows[method][k] for k in ("mean", "sd", "best", "cpu_s")})
        for label in ("calvo", "alns", "ga"):
            row["tsr_gain_vs_" + label + "_pct"] = 100*(row[label+"_mean"]-row["tsr_mean"])/row[label+"_mean"]
        main_table.append(row)
    summary, comparisons = [], []
    for scale, predicate in (("52-55", lambda n: 52 <= n <= 55),
                             ("103-107", lambda n: 103 <= n <= 107), ("all", lambda n: True)):
        for method in METHODS:
            rows = [r for r in complete if r["method"] == method and predicate(r["n"])]
            if rows:
                summary.append(dict(scale=scale, method=method, instances=len(rows),
                                    mean=fmean(r["mean"] for r in rows),
                                    wait=fmean(r["wait"] for r in rows),
                                    recharges=fmean(r["recharges"] for r in rows),
                                    cpu_s=fmean(r["cpu_s"] for r in rows)))
        tsr = {r["instance"]: r for r in complete if r["method"] == "TSR" and predicate(r["n"])}
        for reference in ("Calvo-adapted", "ALNS", "GA"):
            rows = [r for r in complete if r["method"] == reference and r["instance"] in tsr]
            if not rows:
                continue
            gains = [100*(r["mean"]-tsr[r["instance"]]["mean"])/r["mean"] for r in rows]
            ties = sum(isclose(r["mean"], tsr[r["instance"]]["mean"], rel_tol=1e-9, abs_tol=1e-7)
                       for r in rows)
            wins = sum(tsr[r["instance"]]["mean"] < r["mean"] - 1e-7 for r in rows)
            comparisons.append(dict(scale=scale, reference=reference, instances=len(rows),
                                    mean_gain_pct=fmean(gains), wins=wins, ties=ties,
                                    losses=len(rows)-wins-ties))
    specs = [
        ("runs.csv", ("instance","n","method","seed","initial_hash","initial_makespan","before_polish",
                      "makespan","wait","recharges","total_energy","budget_s","iterations",
                      "construction_cpu_s","search_cpu_s","polish_cpu_s","solver_cpu_s",
                      "verification_cpu_s","wall_s","cpu"), runs),
        ("partial_instances.csv", ("instance","n","method","runs","expected_runs","complete","mean",
                                   "sd","best","worst","wait","recharges","total_energy","cpu_s"), partial),
        ("instances.csv", ("instance","n","method","runs","expected_runs","complete","mean",
                          "sd","best","worst","wait","recharges","total_energy","cpu_s"), complete),
        ("main_table.csv", ("instance","n","calvo_mean","calvo_sd","calvo_best","calvo_cpu_s",
                            "tsr_mean","tsr_sd","tsr_best","tsr_cpu_s","alns_mean","alns_sd",
                            "alns_best","alns_cpu_s","ga_mean","ga_sd","ga_best","ga_cpu_s",
                            "tsr_gain_vs_calvo_pct","tsr_gain_vs_alns_pct","tsr_gain_vs_ga_pct"), main_table),
        ("summary.csv", ("scale","method","instances","mean","wait","recharges","cpu_s"), summary),
        ("comparisons.csv", ("scale","reference","instances","mean_gain_pct","wins","ties","losses"), comparisons),
        ("paired.csv", ("instance","seed","reference","complete","tsr","reference_makespan",
                        "initial_hash","gain_pct"), paired),
        ("trace.csv", ("instance","method","seed","cpu_s","iteration","best_makespan"), traces),
        ("anytime.csv", ("instance","method","seed","cpu_s","best_makespan","solver_finished"), anytime),
    ]
    for filename, columns, rows in specs:
        write_csv(out / filename, columns, rows)
