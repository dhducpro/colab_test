# IJCAI 2027 candidate campaign — cooperative pickup and delivery with batteries

Open [Run_IJCAI_Robot.ipynb](https://colab.research.google.com/github/dhducpro/colab_test/blob/main/robot_ijcai/Run_IJCAI_Robot.ipynb), select **CPU**, mount the intended Drive account, and use Run all.
The default is the full campaign, 120 CPU seconds for main, sequential, ablation and sensitivity runs; 300 CPU seconds for scalability and the fixed non-pilot long-budget check; 30 CPU seconds for small exact-benchmark heuristic runs; 3600 wall seconds per integer-state MILP, up to eight single-thread workers. The Colab notebook defaults to Gurobi using the size-limited license bundled with gurobipy; no WLS or separate license file is required for the planned small MILPs. HiGHS remains an explicit alternative. The local CLI defaults to Gurobi. No Gurobi is used by the heuristic searches.

## Research questions and run plan

| Study | Methods | Design |
|---|---|---|
| Main | TSR, ALNS, GA, Proposed | 30 original cases × 5 seeds |
| Integrated vs sequential | Proposed, Sequential | 30 cases × 5 seeds; reuses Proposed above |
| Ablation | TSR, Joint, Sync, Proposed | 12 cases × 3 matched seeds; 120-second jobs; reuse matched TSR and Proposed rows from main |
| Battery | Sequential, Proposed | 6 cases × 3 Q/Qmin levels (1.05, 1.15, 1.6) × 3 seeds |
| Cooperation | TSR, Proposed | 6 cases × 20%, 50%, 80% cooperative tasks × 3 seeds |
| Scale | TSR, Proposed | 3 families × 200 or 300 tasks × 3 seeds |
| Long-budget check | TSR, ALNS, GA, Proposed | 6 fixed non-pilot cases (lc103, lr103, lrc103, lc1_2_2, lr1_2_2, lrc1_2_2) × 5 matched seeds; 300 CPU seconds, descriptive only |
| Exact | Gurobi, TSR, Proposed | 12 integer aisle cases (6, 8, 10 tasks); heuristic 3 seeds × 30 CPU seconds; MILP 3600 wall seconds, one thread |

After deduplication there are **1230 heuristic runs + 12 MILP runs = 1242**. Budget: 1002 × 120 s + 156 × 300 s + 72 × 30 s = 47 CPU-hours; 12 MILPs × 3600 s = up to 12 serial solver hours. With eight genuinely available workers, ideal allocated time is 17.875 hours if all budgets are used and nothing can be reused. The notebook automatically checks the existing `PDPCR_Battery_Main_GA_120s_v1` folder on Drive; up to 450 verified baseline runs (15 CPU-hours) can be imported, reducing ideal allocated time to 16 hours including serial MILP. Manifest and code/data hashes must match exactly; each saved job must pass checksum, route/trace validation, deterministic common initialization, and CPU model/Python/NumPy/platform checks. Incompatible, missing or corrupted jobs are rerun individually; originals are never modified. Imported rows retain provenance and progress.json reports reused count. Pilot mode runs a subset of the full plan; smoke is separate.

## Algorithm

Proposed = original TSR + Joint + Sync. Joint enumerates locally feasible pre/post recharge choices per crossing unit at each DAG cut and uses an exact threshold sweep to minimize the **surrogate** maximum arrival plus maximum continuation, selecting distinct units. Retain previously present recharge on at least one split leg; evaluate up to three distinct cuts after common repair. This is not an exact solver for global makespan. Sync uses coalition waiting, recharge detour and downstream critical slack for task selection, alternating with critical selection. Both ablations preserve the original search loop and time limits. No claim of superiority or literature novelty is made before results and review.

Sequential strips charges from the common Calvo-adapted feasible start, optimizes the route graph without battery information or charge toggles, and then fixes the resulting per-robot sequences while optimizing feasible recharge placement. Both it and integrated search count construction and final charging refinement within their budget. It preserves the common feasible initial schedule as a fallback if the sequential candidate is worse; the raw repaired score and fallback flag are saved. Sequential intermediate uncharged scores are NOT included in feasible anytime curves.

All original cases, fixed teams and baseline algorithms come from battery_main (unchanged). Main GA and ALNS are adapted implementations, not claims of external author reproduction. Synthetic cooperation subsets are nested across levels with fixed random per-task demand, changing only requirements; battery levels use the original tasks unchanged. Large stress cases concatenate task lists from same-family Li–Lim adaptations with depot alignment; report them as synthetic, not original benchmark instances. Small integer aisle cases match the prior small-MIP generator.

Exact: the existing state-indexed integer-energy MILP, with a common Calvo-adapted feasible makespan cutoff and Gurobi warm start. HiGHS uses the same cutoff without a warm start. MILP runs are serial to avoid concurrent WLS sessions. The 12 configured small MILPs have been checked against the bundled license limits: 404–1557 variables and 176–518 linear constraints, below the 2000-variable / 2000-linear-constraint limits. The actual Gurobi smoke test runs before the full campaign. For larger models a full-size license may be required; set the environment or a license file in the notebook, never embed credentials. Explicitly choose a separate output directory if changing solver; no automatic fallback or mixed-solver comparisons. Bound gaps are labelled lower-bound gaps unless optimality is proved. MIP times are solver wall, not comparable CPU limits. Construction/verification time outside MILP solver limit is recorded. Local tests used HiGHS because no Gurobi package/license was available; Gurobi path reuses the existing tested API and must be verified in Colab.

## Output and scientific reporting

- manifest.json: hashes and complete immutable run plan, exact solver; all completed job JSONs have checksums and route replay.
- runs.csv: raw per-seed outcomes, common initial hash, CPU, hardware, fallback flag.
- trace.csv / anytime.csv: valid feasible incumbent history of integrated methods, with budget and group labels; checkpoints at 10, 30, 60, 120, 300, 600 seconds where applicable. Separate anytime figures for the main and long-budget groups use matching case/seed cohorts across checkpoints.
- instance_summary.csv / comparisons.csv: complete matched seeds, per-instance makespan means and improvements, waiting, energy, recharges.
- paired_tests.csv: paired instance-level Wilcoxon on gains, Holm adjustment within group, bootstrap descriptive CIs; non-pilot main subset separated. No inferential p-values on correlated sensitivity/scale settings. Partial campaigns must not be described as complete.
- milp.csv / exact_gaps.csv: solver status, bounds, verified makespan, gaps and reference type.
- pilot_results.csv: exploratory results, not a substitute for full evaluation.
- figures/: PNG and PDF of descriptive results from complete matched groups.

Run one runtime per output folder. An interrupted writer lease expires after five minutes. Re-running full with the same code/config resumes checked jobs. Use a new folder if the configuration or code changed. No data is written back to source folders. The notebook prints progress and persists the console log. The goal is stronger evidence for submission, not a guarantee of acceptance.

## Use your local Gurobi license instead of Colab WLS
In Colab select EXACT_SOLVER = "gurobi", MODE = "heuristic". This performs all 1230 heuristic jobs without importing Gurobi. On your licensed computer clone the same revision and run:
```sh
python -B robot_ijcai/experiment.py --mode exact --solver gurobi --out ./robot_exact --workers 1
```
Use identical seconds/solver settings as the Colab run. Upload the entire robot_exact folder to Drive, set EXACT_SOURCE to that folder in the Colab notebook, and set MODE to "summary". Manifest, source code hash, checksums and routes are validated before copying exact jobs; heuristic results remain unchanged. For the simplest Colab workflow without a separate license, leave Gurobi and full mode as defaults; choose HiGHS explicitly if the bundled Gurobi license fails in your runtime. Do not copy license credentials to GitHub.

## Local checks
```sh
python -B robot_ijcai/test_search.py
python -B robot_ijcai/experiment.py --mode smoke --solver highs --out /tmp/robot_ijcai --workers 4
python -B robot_ijcai/experiment.py --mode full --solver gurobi --out ./new_results --workers 8
python -B robot_ijcai/figures.py --out ./new_results
```
