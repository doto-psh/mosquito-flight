# R-Hit@1cm Analysis

- best_hit_model: `fast_shrink_tree_vs_baseline_0.5`
- best_hit_rate_0.01m: 0.6050
- best_mean_model: `fast_shrink_tree_vs_baseline_0.5`
- best_mean_error: 0.012285 m
- boundary_sample_count: 3005

## Model Hit Summary
| model                            | count | mean_error | std_error | median_error | p90_error | p95_error | p99_error | max_error | hit_rate_0.01m | hit_rate_0.02m | hit_rate_0.03m | hit_rate_0.05m | hit_rate_0.10m | near_hit_count_0.008_0.010m | near_miss_count_0.010_0.015m |
| -------------------------------- | ----- | ---------- | --------- | ------------ | --------- | --------- | --------- | --------- | -------------- | -------------- | -------------- | -------------- | -------------- | --------------------------- | ---------------------------- |
| fast_shrink_tree_vs_baseline_0.5 | 10000 | 0.012285   | 0.015488  | 0.00805      | 0.024925  | 0.040274  | 0.083241  | 0.168476  | 0.605          | 0.8636         | 0.9212         | 0.9644         | 0.9948         | 1073                        | 1932                         |
| extratrees_residual_deeper       | 10000 | 0.012382   | 0.015223  | 0.008152     | 0.025156  | 0.03975   | 0.082177  | 0.167413  | 0.5975         | 0.8584         | 0.9214         | 0.9654         | 0.9953         | 1067                        | 1892                         |
| baseline_recent_velocity_2step   | 10000 | 0.012941   | 0.016992  | 0.008325     | 0.026508  | 0.0448    | 0.093991  | 0.178847  | 0.5788         | 0.8585         | 0.9137         | 0.9571         | 0.9923         | 964                         | 2218                         |
| best_ridge                       | 10000 | 0.013218   | 0.015094  | 0.009123     | 0.025538  | 0.040005  | 0.082917  | 0.167344  | 0.5495         | 0.8529         | 0.9215         | 0.9655         | 0.995          | 1195                        | 2143                         |
| baseline_damped_velocity         | 10000 | 0.013866   | 0.015881  | 0.010087     | 0.02584   | 0.043166  | 0.088552  | 0.169277  | 0.496          | 0.8479         | 0.9188         | 0.9609         | 0.9941         | 936                         | 2371                         |

## Recent Speed Quantile 4
| model                            | recent_speed_quantile | count | mean_error | std_error | median_error | p90_error | p95_error | p99_error | max_error | hit_rate_0.01m | hit_rate_0.02m | hit_rate_0.03m | hit_rate_0.05m | hit_rate_0.10m |
| -------------------------------- | --------------------- | ----- | ---------- | --------- | ------------ | --------- | --------- | --------- | --------- | -------------- | -------------- | -------------- | -------------- | -------------- |
| fast_shrink_tree_vs_baseline_0.5 | 4                     | 2000  | 0.018772   | 0.022791  | 0.01162      | 0.039742  | 0.067307  | 0.125207  | 0.168476  | 0.389          | 0.775          | 0.8585         | 0.921          | 0.9785         |
| baseline_recent_velocity_2step   | 4                     | 2000  | 0.01921    | 0.023972  | 0.011537     | 0.043071  | 0.069396  | 0.130888  | 0.178847  | 0.3855         | 0.773          | 0.85           | 0.916          | 0.9765         |
| extratrees_residual_deeper       | 4                     | 2000  | 0.019257   | 0.021732  | 0.012342     | 0.038879  | 0.062785  | 0.119547  | 0.167413  | 0.3515         | 0.749          | 0.8595         | 0.926          | 0.981          |
| best_ridge                       | 4                     | 2000  | 0.020407   | 0.021258  | 0.013786     | 0.039429  | 0.064522  | 0.12071   | 0.167344  | 0.244          | 0.74           | 0.8595         | 0.926          | 0.981          |
| baseline_damped_velocity         | 4                     | 2000  | 0.022051   | 0.021147  | 0.015286     | 0.04028   | 0.0666    | 0.123656  | 0.169277  | 0.0725         | 0.7255         | 0.8575         | 0.921          | 0.981          |

## Boundary Band Counts
| reference_boundary_band | count |
| ----------------------- | ----- |
| near_miss               | 1932  |
| near_hit                | 1073  |

## Hit/Miss Transitions
| before_model                   | after_model                      | both_hit | hit_to_miss | miss_to_hit | both_miss | net_hit_gain | before_hit_rate_0.01m | after_hit_rate_0.01m |
| ------------------------------ | -------------------------------- | -------- | ----------- | ----------- | --------- | ------------ | --------------------- | -------------------- |
| baseline_recent_velocity_2step | extratrees_residual_deeper       | 5371     | 417         | 604         | 3608      | 187          | 0.5788                | 0.5975               |
| extratrees_residual_deeper     | fast_shrink_tree_vs_baseline_0.5 | 5935     | 40          | 115         | 3910      | 75           | 0.5975                | 0.605                |
| baseline_recent_velocity_2step | fast_shrink_tree_vs_baseline_0.5 | 5468     | 320         | 582         | 3630      | 262          | 0.5788                | 0.605                |
| baseline_damped_velocity       | fast_shrink_tree_vs_baseline_0.5 | 4676     | 284         | 1374        | 3666      | 1090         | 0.496                 | 0.605                |
| best_ridge                     | fast_shrink_tree_vs_baseline_0.5 | 5142     | 353         | 908         | 3597      | 555          | 0.5495                | 0.605                |

## Boundary Feature Summary Preview
| reference_boundary_band | recent_speed_quantile | feature                                    | count | mean      | median    | p10       | p90      |
| ----------------------- | --------------------- | ------------------------------------------ | ----- | --------- | --------- | --------- | -------- |
| clear_hit               | 0                     | ensemble_vs_baseline_distance              | 1569  | 0.001029  | 0.000547  | 0.000258  | 0.002423 |
| clear_hit               | 0                     | last_x                                     | 1569  | 2.615291  | 2.404204  | 1.152704  | 4.458713 |
| clear_hit               | 0                     | last_y                                     | 1569  | -0.004226 | -0.03469  | -1.074904 | 1.053517 |
| clear_hit               | 0                     | last_z                                     | 1569  | 0.092957  | 0.075097  | -0.687294 | 0.867223 |
| clear_hit               | 0                     | min_cos_turn                               | 1569  | 0.755167  | 0.907812  | 0.301178  | 0.990965 |
| clear_hit               | 0                     | recent_accel_3d                            | 1569  | 1.130928  | 0.759376  | 0.274942  | 2.363996 |
| clear_hit               | 0                     | recent_cos_turn                            | 1569  | 0.964097  | 0.995612  | 0.939235  | 0.999458 |
| clear_hit               | 0                     | recent_speed_3d                            | 1569  | 0.217407  | 0.220902  | 0.131577  | 0.300619 |
| clear_hit               | 0                     | target_distance_from_last                  | 1569  | 0.017814  | 0.017358  | 0.011012  | 0.024998 |
| clear_hit               | 0                     | target_distance_from_recent_velocity_2step | 1569  | 0.003488  | 0.002877  | 0.001112  | 0.006759 |
| clear_hit               | 0                     | tree_vs_baseline_distance                  | 1569  | 0.001029  | 0.000547  | 0.000258  | 0.002423 |
| clear_hit               | 0                     | tree_vs_ridge_distance                     | 1569  | 0.003012  | 0.002706  | 0.001226  | 0.005109 |
| clear_hit               | 1                     | ensemble_vs_baseline_distance              | 1235  | 0.001704  | 0.001078  | 0.000371  | 0.00371  |
| clear_hit               | 1                     | last_x                                     | 1235  | 2.74892   | 2.521016  | 1.300048  | 4.506026 |
| clear_hit               | 1                     | last_y                                     | 1235  | -0.001935 | -0.026837 | -1.015587 | 1.017519 |
| clear_hit               | 1                     | last_z                                     | 1235  | 0.109136  | 0.078518  | -0.639305 | 0.909663 |
| clear_hit               | 1                     | min_cos_turn                               | 1235  | 0.756394  | 0.932196  | 0.254498  | 0.989894 |
| clear_hit               | 1                     | recent_accel_3d                            | 1235  | 1.713371  | 1.323731  | 0.53867   | 3.173208 |
| clear_hit               | 1                     | recent_cos_turn                            | 1235  | 0.983502  | 0.995518  | 0.970173  | 0.999357 |
| clear_hit               | 1                     | recent_speed_3d                            | 1235  | 0.411552  | 0.41248   | 0.340113  | 0.480326 |
| clear_hit               | 1                     | target_distance_from_last                  | 1235  | 0.032452  | 0.032594  | 0.025621  | 0.039324 |
| clear_hit               | 1                     | target_distance_from_recent_velocity_2step | 1235  | 0.004706  | 0.004368  | 0.001856  | 0.007727 |
| clear_hit               | 1                     | tree_vs_baseline_distance                  | 1235  | 0.001704  | 0.001078  | 0.000371  | 0.00371  |
| clear_hit               | 1                     | tree_vs_ridge_distance                     | 1235  | 0.003134  | 0.002846  | 0.001351  | 0.005268 |
| clear_hit               | 2                     | ensemble_vs_baseline_distance              | 977   | 0.00247   | 0.0018    | 0.000624  | 0.004871 |
| clear_hit               | 2                     | last_x                                     | 977   | 2.725704  | 2.508017  | 1.328336  | 4.518855 |
| clear_hit               | 2                     | last_y                                     | 977   | -0.006431 | 0.015103  | -0.983249 | 0.914435 |
| clear_hit               | 2                     | last_z                                     | 977   | 0.132964  | 0.085427  | -0.624018 | 0.993737 |
| clear_hit               | 2                     | min_cos_turn                               | 977   | 0.759513  | 0.944924  | 0.301772  | 0.990447 |
| clear_hit               | 2                     | recent_accel_3d                            | 977   | 2.260071  | 1.710567  | 0.743637  | 4.053885 |
| clear_hit               | 2                     | recent_cos_turn                            | 977   | 0.979187  | 0.995745  | 0.97056   | 0.99942  |
| clear_hit               | 2                     | recent_speed_3d                            | 977   | 0.579976  | 0.58086   | 0.512757  | 0.648845 |
| clear_hit               | 2                     | target_distance_from_last                  | 977   | 0.045234  | 0.045424  | 0.038197  | 0.052517 |
| clear_hit               | 2                     | target_distance_from_recent_velocity_2step | 977   | 0.005408  | 0.005095  | 0.002372  | 0.008571 |
| clear_hit               | 2                     | tree_vs_baseline_distance                  | 977   | 0.00247   | 0.0018    | 0.000624  | 0.004871 |
| clear_hit               | 2                     | tree_vs_ridge_distance                     | 977   | 0.003462  | 0.003162  | 0.001633  | 0.005602 |
| clear_hit               | 3                     | ensemble_vs_baseline_distance              | 657   | 0.003474  | 0.002531  | 0.001039  | 0.00627  |
| clear_hit               | 3                     | last_x                                     | 657   | 2.731148  | 2.512703  | 1.386881  | 4.423238 |
| clear_hit               | 3                     | last_y                                     | 657   | -0.005636 | -0.025575 | -0.916762 | 0.961378 |
| clear_hit               | 3                     | last_z                                     | 657   | 0.117755  | 0.054409  | -0.611205 | 0.911639 |
