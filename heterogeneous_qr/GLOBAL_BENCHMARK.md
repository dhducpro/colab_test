# Active global search (v3)

Open Run_IJCAI_Global_Full.ipynb in Colab. It reuses the complete saved v1 SLSQP results at MyDrive/QR_IJCAI2027_full_v1. New results are saved independently in MyDrive/QR_IJCAI2027_global_v3. The frozen v2 run is not modified.

Both methods update the incumbent from LP primal recoveries and maintain validated upper bounds. Convex global uses the exact structure test, common-map recovery (when numerically available), and derivative-sign bracketing. Generic global uses identity recovery and interval scalar subdivision. Only validated bounds permit infeasibility pruning. The finite grid proposes candidates and multipliers; this is not an implementation of the polynomial-time approximation scheme. A time limit can leave an open gap.

120 seconds per method-instance, up to 720 records (24 summed wall-clock worker hours; convex ineligible records stop early). With 224 eligible instances, upper estimate approximately 19.5 summed worker hours before overhead; 8 fully utilized workers about 2.5 hours, 2 workers about 10 hours. Actual runtime depends on early termination, Colab and CPU availability.

Outputs: global_results.csv, matched.csv, matched_summary.csv, status_counts.csv, summary.csv, individual checkpoint JSON. Share these for paper tables. Gain is relative to the validated initial incumbent, not a guarantee of improvement. Compare certificate gaps only for matched eligible instances; report coverage separately. For unchanged settings, rerunning resumes completed records.
