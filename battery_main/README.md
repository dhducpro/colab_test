# Main comparison: cooperative robot pickup and delivery with batteries

[Open the Colab notebook](https://colab.research.google.com/github/dhducpro/colab_test/blob/main/PDPCR_Battery_Main_Comparison.ipynb).

The notebook defaults to **full**, 120 CPU seconds (2 minutes) per search run, five seeds,
and up to eight single-thread worker processes. Select CPU and choose **Run all**.
It mounts the Google Drive account you select. Results are saved in
`MyDrive/PDPCR_Battery_Main_GA_120s_v1/`. Run one runtime per output folder.

Five seeds give a CPU allowance of 10 minutes per search method per instance.
TSR, ALNS and GA together allow 30 CPU minutes per instance, or 15 CPU hours
for all 30 instances, plus Calvo-adapted. These are CPU budget ceilings,
not elapsed Colab times. Three methods x five seeds x 120 seconds = 1,800
CPU seconds per instance. The private initial population of GA is timed too.

## What is compared

| Label | Implementation | Runs per instance |
|---|---|---:|
| Calvo-adapted | Deterministic task-priority/coalition constructor specialized from Calvo & Capitan, Algorithms 1--2 | 1 |
| TSR | Battery-aware reroute, reverse, redistribute, charge toggles and critical-task destroy/repair, with tabu memory and restarts | 5 |
| ALNS | Four removal operators (random, worst, related, charging-related); greedy and regret-2 insertion; adaptive weights and simulated-annealing acceptance | 5 |
| GA | Population search over task priorities, robot coalitions and optional recharges; independent feasible decoder | 5 |

Full campaign: **30 instances x (1 + 5 + 5 + 5) = 480 runs**. Six representative
instances (`lc102`, `lr102`, `lrc102`, `lc1_2_1`, `lr1_2_1`, `lrc1_2_1`) run
first with seed 0 for all methods (24 runs). Full mode then completes the
remaining 456 runs. Pilot stops after those 24 and can resume in full mode.
Smoke runs four separate short checks in the `smoke` subfolder.

All methods solve the same model: ten identical robots; task-specific fixed
coalition sizes of 1--5 robots; synchronized pickup and joint transportation;
full recharge only at a common depot; unlimited simultaneous recharges; zero
energy consumption while waiting; energy at unit rate for travel and transport;
makespan measured when the last robot returns to the depot. Capacity is
`1.15 * Q_min`, where `Q_min` is the largest single-task depot--pickup--delivery--depot
energy requirement. Recharge duration is 15 **model time units**, not necessarily minutes.

The thirty fixed inputs and their provenance are in `inputs.json`. They are
Li--Lim adaptations with 52--55 or 103--107 pickup-delivery tasks (not Li--Lim
node counts); original time windows are not imposed. Robot requirements were
generated once and are reused, not redrawn for each algorithm seed.

## CPU protocol and fairness

- This experiment stops search by **CPU time**, with no 5,000-iteration limit.
- TSR and ALNS start from exactly the same feasible Calvo-adapted schedule.
  GA retains the exact same schedule as its first population member; its other
  individuals are generated privately inside its own CPU allowance.
  Common construction is performed and timed inside every run. The complete
  typed per-robot initialization is hashed and checked across methods/seeds.
- A run reserves 10% of its CPU limit (at most 60 seconds) for a common
  fixed-route charging-refinement heuristic. All methods receive this identical
  refinement, retaining their original feasible incumbent if it is better.
- The Calvo-adapted method is an append-only constructor and may finish much
  earlier than the allowance. It is **not** repeated and relabeled as five seeds.
  `initial_makespan` records its raw result, while the final Calvo-adapted result
  also includes the common charging refinement.
- `solver_cpu_s` includes construction, search and final charge refinement.
  Data loading, independent final replay and result-file I/O are outside this
  clock and reported separately where applicable. Actual CPU and wall times are saved.
- Candidate computations completing beyond the search cutoff do not update
  the incumbent. An over-budget solver run is rejected, not counted in summaries.
- No method uses another method's search result. The ALNS and TSR share the
  energy-feasibility, longest-path evaluation and joint-insertion primitives.
  They differ in search framework, destroy policies, removal scale, acceptance
  and memory. Thus this comparison is not a claim of completely independent
  implementations of all problem-specific primitives. GA uses an independent
  priority/team/charge decoder, OX crossover and its own mutations; it does not
  invoke the TSR/ALNS insertion, destroy/repair or local-search moves.
- Report gains from **per-instance mean makespans**, then average the ratios with
  equal instance weights. Seeds are repeated algorithm runs, not independent
  benchmark instances. A lower makespan is better; positive TSR gain is better for TSR.

## Calvo adaptation: scope and attribution

Reference: A. Calvo and J. Capitan, *Heterogeneous Multirobot Task Allocation for
Long-Endurance Missions in Dynamic Scenarios*, IEEE Transactions on Robotics 41
(2025), 6494--6513, DOI [10.1109/TRO.2025.3626651](https://doi.org/10.1109/TRO.2025.3626651),
[author manuscript](https://arxiv.org/abs/2411.02062).

This is our readable specialization of Algorithms 1--2, **not the authors'
original implementation or an exact reproduction of their full problem**.
It selects the earliest feasible coalition for each pending task, then chooses
a task lexicographically by increment in makespan, added synchronized waiting,
descending processing time, descending required-fleet fraction and travel time.
Ties use task/robot ID. Pre-recharge is inserted when direct travel, task execution
and the subsequent depot return would exceed the battery capacity.

Adaptations: task transitions are delivery-to-pickup; all robots have the same
capabilities; coalition size is fixed; tasks cannot be fragmented or relayed;
there are no task deadlines; idle energy is zero; and final depot returns enter
the makespan. Zero idle energy means the paper's waiting-induced battery update
cannot trigger further pre-recharges, so coalition stabilization reduces to
one earliest-arrival selection. The paper's absent deadline/fragment terms are
omitted. These differences must be stated in a manuscript using these results.

## ALNS scope and parameters

This ALNS is implemented for this study's cooperative battery model. It is
**not a reproduction** of Li et al.'s AGV algorithm: their transportation model
and charging-resource assumptions differ. Their paper is a relevant methodological
reference, not the label of this implementation:
Y. Li, B. Ren, X. Wen, S.-H. Chung, IJPR (2025),
[DOI 10.1080/00207543.2025.2462670](https://doi.org/10.1080/00207543.2025.2462670).

Each iteration removes approximately 5--20% of tasks (at least one). Whole
cooperative tasks are removed, preserving balanced robot flow. Relatedness uses
travel proximity, coalition-size difference and schedule proximity; the worst
operator uses incident synchronized idle time/charging detours; charging removal
is anchored at a recharge-adjacent task. Joint insertion considers topological
cuts, all crossing robot-flow units and feasible pre/post charging choices.
Up to three complete insertions are assessed per task; regret-2 compares the
best two available insertions. These insertion candidates are heuristic, not
globally optimal coalition/insertion solutions.

Operator weights start at 1, update every 25 iterations with reaction 0.2 and
floor 0.1. Rewards are 10 for a global best, 5 for an improving accepted move,
1 for another accepted move, and 0 otherwise. Initial temperature accepts a
5% worsening with probability 0.5 and decreases geometrically to 0.001 of that
value over the CPU search period. Parameters are fixed here; no claim of
benchmark-specific tuning or state-of-the-art superiority is made.

TSR retains the previous integrated method's neighborhoods and 300/600
reset/restart thresholds, beta=0.3 and size-dependent tabu tenures. Changes from
the earlier experiment are the shared Calvo initialization and CPU stopping.

## GA scope and parameters

This is a GA implemented for this cooperative battery model, not a reproduction
of a named published GA and not the previous battery-free GA. A chromosome has:
(1) a permutation of tasks, (2) a fixed-size preferred coalition of distinct robot IDs
for each task, (3) optional full-recharge bits, and (4) a fixed/adaptive
team-decoding bit per task.
An independent list-scheduling decoder appends tasks in the global priority
order. Fixed mode uses the encoded team exactly, preserving the shared initial
schedule. Adaptive mode selects the required number of robots by earliest
arrival plus a preference penalty of 0.25 times the task processing duration
for robots outside the encoded team. This permits task-order changes without
forcing the previous assignments. The decoder synchronizes each coalition at
its latest arrival, inserts mandatory
recharges including the final-return energy reserve, and permits gene-selected
pre-emptive recharges. A common task order prevents precedence cycles.

The population has 32 individuals, including the exact shared Calvo initial
schedule. Three quarters of initialization attempts perturb that schedule, mixing fixed
and adaptive decoding; one quarter samples task orders and teams with adaptive
decoding. Generations retain two elites,
select parents with tournament size 3, apply ordered crossover with probability
0.9, inherit complete task coalition/charge/mode genes uniformly, and mutate with
probability 0.4 (also mutating duplicate children). Mutations change a priority
by swap/insertion, replace one preferred coalition member, toggle an optional recharge, or toggle
the task's decoder mode.
Duplicate offspring are skipped, with a finite retry cap. There is no TSR local
search embedded in GA. The best feasible solution is retained even when the CPU
cutoff interrupts initialization or a generation. Population creation, decoding
and offspring evaluation all count toward the per-run limit. The same final
fixed-route charging refinement is then applied to every method.

Parameters are specified defaults, not benchmark-tuned settings. Correctness
checks do not establish competitive performance; assess the actual campaign
before making algorithm-superiority claims.

## Outputs and resuming

| File | Contents |
|---|---|
| `manifest.json` | Configuration, exact run plan and SHA-256 source/input hashes |
| `jobs/*.json` | Validated initial/final robot routes, pickup times, trace, CPU, operators and environment |
| `runs.csv` | Every completed individual run, including raw construction and post-refinement results |
| `partial_instances.csv` | Rolling progress; counts explicitly show incomplete seed sets |
| `main_table.csv` | One row per fully completed instance: all four methods and TSR gains |
| `instances.csv` | Per-method mean, sample SD, best, worst, waiting, recharges, energy and CPU |
| `summary.csv` | Equal-instance summaries by scale and method |
| `comparisons.csv` | Instance-mean TSR gains and wins/ties/losses against each baseline |
| `paired.csv` | Matched TSR--ALNS and TSR--GA seed pairs; constructor is not pseudoreplicated |
| `trace.csv` | Feasible best-so-far improvement events with actual CPU timestamps |
| `anytime.csv` | Best feasible makespan available by 30/60/120 seconds (and larger checkpoints if the budget is increased); a completed solver retains its result |

Only instances with **all planned seeds and all four methods** enter the main
tables. The pilot's exploratory results appear in the partial table.
Re-running the notebook with unchanged configuration/source replays and validates
saved solutions and runs only missing jobs. Changes to code, input or budget
require a new output folder. After an abrupt interruption, a writer lease may
need up to five minutes to expire. Do not manually merge output folders.
Resuming on a different CPU model is recorded and flagged in the console.

## Local execution

Python >=3.10 and NumPy are sufficient for the runner. Colab uses pandas and
matplotlib only to display results. From this folder:

```sh
python -B -m unittest discover -v
python -u run.py --mode smoke --workers 2 --out ../results/battery_main
python -u run.py --mode full --seconds 120 --seeds 5 --workers 8 --out ../results/battery_main
python -u run.py --mode summary --out ../results/battery_main
```

The main comparison does not require Gurobi, CPLEX or an ALNS Python package.
It does not reuse the old Sequential/Integrated results, which have a different
initialization/stopping protocol. Exact MIP verification remains a separate
small-instance study, requiring the same current heuristic version if combined
with this campaign in a paper.
