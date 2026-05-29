# R-Hit@1cm Submission Candidates

## Submission Priority

1. `submission_rhit_best.csv`
2. `submission_rhit_speed_aware.csv`
3. `submission_extratrees_residual_deeper.csv`
4. `submission_recent_velocity_2step.csv`

## Submission Summary
| submission                                | model                                           | rows  | oof_hit_rate_0.01m | oof_mean_error | x_mean   | y_mean   | z_mean   | x_min    | x_max    | y_min     | y_max    | z_min     | z_max    |
| ----------------------------------------- | ----------------------------------------------- | ----- | ------------------ | -------------- | -------- | -------- | -------- | -------- | -------- | --------- | -------- | --------- | -------- |
| submission_rhit_best.csv                  | extratrees_residual_none_leaf3_speed_bin_shrink | 10000 | 0.6127             | 0.012214       | 2.702907 | 0.013856 | 0.123835 | 0.46497  | 6.40221  | -2.584682 | 2.488874 | -1.545302 | 2.433649 |
| submission_rhit_tree_best.csv             | extratrees_residual_none_leaf3_speed_bin_shrink | 10000 | 0.6127             | 0.012214       | 2.702907 | 0.013856 | 0.123835 | 0.46497  | 6.40221  | -2.584682 | 2.488874 | -1.545302 | 2.433649 |
| submission_rhit_speed_aware.csv           | speed_bin_best_tree_baseline_blend              | 10000 | 0.6109             | 0.012281       | 2.70289  | 0.013862 | 0.123829 | 0.465822 | 6.403535 | -2.586617 | 2.490706 | -1.547527 | 2.431895 |
| submission_extratrees_residual_deeper.csv | extratrees_residual_deeper                      | 10000 | 0.5975             | 0.012382       | 2.702954 | 0.013813 | 0.123825 | 0.467216 | 6.403496 | -2.579362 | 2.490555 | -1.541715 | 2.432324 |
| submission_recent_velocity_2step.csv      | baseline_recent_velocity_2step                  | 10000 | 0.5788             | 0.012941       | 2.702528 | 0.013901 | 0.123775 | 0.462862 | 6.405431 | -2.59019  | 2.49245  | -1.550389 | 2.430181 |

## Test Speed Bin Summary
| recent_speed_bin | count |
| ---------------- | ----- |
| 0                | 2089  |
| 1                | 2206  |
| 2                | 2218  |
| 3                | 1854  |
| 4                | 1633  |

## Prediction Shift Summary
| left              | right            | mean_distance | median_distance | p95_distance | p99_distance | max_distance |
| ----------------- | ---------------- | ------------- | --------------- | ------------ | ------------ | ------------ |
| baseline          | rhit_tree_best   | 0.003336      | 0.002154        | 0.010188     | 0.020536     | 0.051588     |
| baseline          | rhit_speed_aware | 0.002558      | 0.001529        | 0.008337     | 0.016793     | 0.038836     |
| rhit_speed_aware  | rhit_tree_best   | 0.001054      | 0.000812        | 0.00259      | 0.005157     | 0.013038     |
| legacy_extratrees | rhit_tree_best   | 0.001516      | 0.000923        | 0.004947     | 0.01073      | 0.027042     |
| legacy_extratrees | rhit_speed_aware | 0.001321      | 0.000341        | 0.005888     | 0.013591     | 0.036695     |
