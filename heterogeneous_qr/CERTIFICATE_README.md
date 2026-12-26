# SLSQP + convex certification (v1)

[Run full certification on Colab](https://colab.research.google.com/github/dhducpro/colab_test/blob/main/heterogeneous_qr/Run_Full_QR_Certificate.ipynb).

This reuses the original SLSQP allocations from `QR_IJCAI2027_full_v1/runs`. It does not rerun SLSQP. The new default is a 0.1% relative optimality-gap target, 120 seconds per instance. Checkpoints go to `QR_IJCAI2027_certified_v1`. This script requires the original v1 instance generator and exact saved allocations. It assumes the original benchmark's no-outside-option specification.

## Justification

For a proposed payoff vector theta, normalize each original residual by a positive scale:
H_t(x;theta) = sum_j exp(r_jt-d_jt*x_j) (a_j*x_j+b_j-theta_t) / scale_t.
Any feasible x with F_t(x)>=theta_t satisfies H_t>=0. For any nonnegative multipliers mu and lambda, define
B(theta)=lambda^T C + sum_j max_{0<=y<=1} [sum_t mu_t h_jt(y;theta)/scale_t - (lambda^T A)_j y].
If a level vector is feasible, B(theta)>=0. Therefore an independently validated upper enclosure of B(theta) strictly below zero proves infeasibility.

The curvature condition is tested using exact rational arithmetic on the binary64 input coefficients. Under that condition each scalar summand is concave after the manuscript's coordinate change. Its derivative in the original coordinate has the same sign as the derivative in the transformed coordinate. The code proposes root brackets, checks signs with outward interval arithmetic, and encloses each maximum; if either sign is uncertain it expands the bracket towards the corresponding endpoint. LP dual multipliers are only proposals; neither a negative LP optimum nor a solver status is sufficient to prune a box. No assumption of exact LP optimality is necessary for this bound. The search maintains utility boxes with convex-certified pruning and valid upper objective bounds. Time limits retain unresolved boxes. Initial and improved allocations are repaired and checked exactly for the resource constraints, and objective lower bounds are computed with outward interval arithmetic.

The guarantee applies to the represented binary64 coefficients (treated as exact real constants), depends on the mathematical curvature characterization and correctness of the interval arithmetic implementation, and is not a mechanically verified proof of the manuscript. The implementation is a practical adaptive certificate, not the complete theoretical FPTAS. Cases outside the characterized class receive only the trivial payoff upper bound; they must not be counted as unsuccessful certified searches.

## Files

- `certify.py`: exact structural test, LP candidate dual, validated scalar enclosures, adaptive payoff-space search.
- `full_certificate.py`: load saved results, resume, export.
- `Run_Full_QR_Certificate.ipynb`: run all on Colab.
- Output `certificates.csv`: initial SLSQP lower bound, final lower bound, validated upper bound, SLSQP and final gaps, runtime and status.
- Output `summary.csv`: aggregate by m/T/spread; `status_counts.csv`: status counts.

The target relative gap is (UB-LB)/UB <= 0.001, which implies LB>=0.999 F*. The SLSQP-specific metric uses a conservative interval lower bound on the repaired original SLSQP allocation, not the hybrid's possibly improved value.
