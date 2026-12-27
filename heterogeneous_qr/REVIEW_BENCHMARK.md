# IJCAI 2027 — RQ3 paired certification benchmark (v2)

Open [Colab](https://colab.research.google.com/github/dhducpro/colab_test/blob/main/heterogeneous_qr/Run_IJCAI_Review_Full.ipynb) and run all cells. Uses the unchanged original benchmark generator and saved QR_IJCAI2027_full_v1 SLSQP allocations; no SLSQP reruns. Saves into the NEW Drive folder QR_IJCAI2027_review_v2 with atomic checkpoints. Resume with identical settings. Check errors in status_counts.csv; delete only a failed checkpoint if a diagnosed transient error needs retry.

## Experimental design
- 360 instances × 2 methods, 720 records. Frozen, exactly repaired original SLSQP incumbent: both methods certify the same lower bound.
- **Convex:** exact rational structural test + derivative-sign bracketing of concave transformed scalar subproblems.
- **Generic:** same LP dual multiplier proposals and utility-box search, but independent interval subdivision of each scalar summand; uses interval derivative signs only on individual intervals, with no global convexity assumption. At most 64 scalar splits per call. Unresolved subintervals retain upper bounds. Applicable outside the convexifiable class.
- Both methods: common 120-second wall-clock cap per instance, 0.1% target gap, interval arithmetic, 30-interval multiplier grid. No pruning based only on LP status. Outside-class convex cases receive a trivial upper bound and are not counted in paired accuracy comparisons.
- independent_ub: upper bound after separate type-maximization searches, before joint adaptive subdivision. Compare to final bound as secondary ablation.
- Outputs: certificates.csv (all rows), status_counts.csv, summary.csv, matched.csv, matched_summary.csv. Compare matched eligible cases, separately report generic coverage outside that class. A timeout is not proof of failure or optimality. The finite-precision FPTAS is a distinct theoretical algorithm, not this adaptive implementation.
- Maximum CPU-equivalent allowance: 24 hours if all 720 records consume 120 seconds; about 19.5 hours if 224/360 convex cases are eligible and all eligible runs time out. With 8 usable cores approximately 2.5–3 hours ignoring overhead, 4 cores around 5–6 hours. Actual time depends on early stopping, Colab resources, and Drive latency.

Validated bounds treat generated binary64 constants as exact and depend on correctness of outward interval arithmetic. They are not mechanically verified proofs.

Local smoke tests on three generated m=20 instances (5 s/method) passed bound consistency checks; two were eligible, one outside the class. These checks are not the full benchmark or an independent proof of optimality.
