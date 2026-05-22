# Submission Pipeline

- final_submission: `submission_final.csv`
- fast_speed_threshold: 0.926519
- fast_speed_rule_applied_count: 1633

## Submission Summary
| submission                                      | rows  | x_mean   | y_mean   | z_mean   | x_min    | x_max    | y_min     | y_max    | z_min     | z_max    |
| ----------------------------------------------- | ----- | -------- | -------- | -------- | -------- | -------- | --------- | -------- | --------- | -------- |
| submission_recent_velocity_2step.csv            | 10000 | 2.702528 | 0.013901 | 0.123775 | 0.462862 | 6.405431 | -2.59019  | 2.49245  | -1.550389 | 2.430181 |
| submission_extratrees_residual_deeper.csv       | 10000 | 2.702954 | 0.013813 | 0.123825 | 0.467216 | 6.403496 | -2.579362 | 2.490555 | -1.541715 | 2.432324 |
| submission_fast_shrink_tree_vs_baseline_0.5.csv | 10000 | 2.702973 | 0.013847 | 0.123838 | 0.467216 | 6.403496 | -2.584776 | 2.490555 | -1.546052 | 2.432324 |
| submission_final.csv                            | 10000 | 2.702973 | 0.013847 | 0.123838 | 0.467216 | 6.403496 | -2.584776 | 2.490555 | -1.546052 | 2.432324 |

## Prediction Shift Summary
| left                  | right      | mean_distance | median_distance | p95_distance | p99_distance | max_distance |
| --------------------- | ---------- | ------------- | --------------- | ------------ | ------------ | ------------ |
| recent_velocity_2step | extratrees | 0.003879      | 0.002204        | 0.01395      | 0.025586     | 0.054768     |
| extratrees            | ensemble   | 0.00059       | 0.0             | 0.003746     | 0.009757     | 0.027384     |
| recent_velocity_2step | ensemble   | 0.00329       | 0.001978        | 0.011045     | 0.021082     | 0.04975      |
| damped_velocity       | ensemble   | 0.00487       | 0.003961        | 0.010265     | 0.019219     | 0.044844     |
