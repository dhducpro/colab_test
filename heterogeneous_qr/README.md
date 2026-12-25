# Heterogeneous QR Stackelberg — full benchmark

Open [Run_Full_QR_Benchmark.ipynb in Colab](https://colab.research.google.com/github/dhducpro/colab_test/blob/main/heterogeneous_qr/Run_Full_QR_Benchmark.ipynb) and select **Run all**. CPU runtime is sufficient; a GPU is not required. The notebook mounts Google Drive and checkpoints every method/instance separately in `MyDrive/QR_IJCAI2027_full_v1`. Run the same notebook again to resume without repeating saved runs. Use a fresh folder if changing numerical settings.

## Design

360 paired instances: 4 target counts (20, 50, 100, 200) × 3 type counts (2, 3, 4) × 3 log-sensitivity spreads (0, 0.35, 0.85) × 2 budget bands × 5 seeds. Five packing constraints on random half-target subsets, defender penalty/reward draws treated as positive numbers in [1,400]/[600,1000], baseline follower preferences uniformly in [-5,5]. Payoffs scaled by 1000 for numerical stability. No outside option, consistent with the current draft's experiments. The sensitivity range (base uniform [0.5,2], independent log multipliers), type mixture weights (Dirichlet(2)), budget bands, seeds and omission of outside option are explicit choices for this extension, not a claim of exact replication of Pham et al. (IJCAI 2026, DOI 10.24963/ijcai.2026/392). Each seed's primitives are reused across spread/budget variants.

Four methods (common 120-second **wall-clock allowance per method**, one CPU thread per worker):
- **SLSQP:** 20 starts on original heterogeneous objective, analytic gradient.
- **HOM-SLSQP:** same starts and constraints, weighted mean sensitivity by target. Evaluate final allocation on the true heterogeneous objective, NOT surrogate objective. At spread zero the two methods coincide.
- **DIRECT-CONVEX:** numerical curvature test and mapping, adaptive search in the T-dimensional payoff space; fixed-level convex subproblems solved by SLSQP with analytic first derivatives (general mappings integrated/interpolated numerically).
- **LP-GRID:** same adaptive payoff-space search with a 30-interval LP approximation and Jensen recovery, HiGHS.

The last two methods are applicable only when the structural condition passes. A failed test is recorded as `not_convexifiable`, not as solver timeout, infeasibility of the original model, or missing data. **These are numerical implementations**, not the finite-precision FPTAS proof or the original Pham B&B. Direct solver infeasibility decisions and upper bounds are numerical, NOT certified; LP-GRID does not report an original-model upper bound. All returned allocations are checked/evaluated on original data. Gap in summaries is to best observed feasible value, not global optimality gap. No claim of global optimality or exact paper replication.

The full experiment creates 1,440 method/instance result files, including skips. The deterministic structural precheck identified 224/360 instances satisfying the general test (22 satisfying only the general test, not constant curvature); thus 1,168 optimization runs are expected (720 SLSQP/model baseline + 448 direct/LP), and 272 skips. Nominal upper budget 48 worker-hours without skips, about 38.9 worker-hours with this coverage, plus preprocessing/checkpoint overhead. Actual run time can be substantially lower because local solvers finish early; 4 parallel workers correspond to about 9.7 hours of allowance after skips (not a guaranteed deadline). CPU time is logged separately. Time limit is checked between solver calls/iterations; a call may overrun slightly.

## Outputs
- `results.csv`: one row per method/instance, status, actual objective, CPU/wall time, constraints, search calls.
- `paired_results.csv`: true value, gap to best observed, gain relative to HOM-SLSQP.
- `summary.csv`: aggregated per size/type/spread/budget/method.
- `structure_summary.csv`: coverage of min exponential, best constant-curvature, and general condition.
- `status_counts.csv`: timeout/skip/error counts.
- `runs/*.json`: individual checkpoints, allocations, and type payoffs.
- `config.json`: immutable run settings.

Run outside Colab: `python benchmark.py --output /path/to/results --workers 4`. Dependencies NumPy, SciPy, pandas. Resume uses the same output path, and changing settings other than workers requires a new folder. Failed runs are retained for audit; to retry after reviewing a failure, move that specific JSON outside the runs folder.
