# Validation Strategy

- n_splits: 5
- split_count: 6
- hit_thresholds_m: 0.01, 0.02, 0.03, 0.05, 0.10

## Overall Baseline Summary
| baseline                   | count | mean_error | std_error | median_error | p95_error | p99_error | max_error | hit_rate_0.01m | hit_rate_0.02m | hit_rate_0.03m | hit_rate_0.05m | hit_rate_0.10m |
| -------------------------- | ----- | ---------- | --------- | ------------ | --------- | --------- | --------- | -------------- | -------------- | -------------- | -------------- | -------------- |
| recent_velocity_2step      | 10000 | 0.012941   | 0.016992  | 0.008325     | 0.0448    | 0.093991  | 0.178847  | 0.5788         | 0.8585         | 0.9137         | 0.9571         | 0.9923         |
| damped_velocity            | 10000 | 0.013866   | 0.015881  | 0.010087     | 0.043166  | 0.088552  | 0.169277  | 0.496          | 0.8479         | 0.9188         | 0.9609         | 0.9941         |
| recent_2step_mean_velocity | 10000 | 0.015201   | 0.019105  | 0.009411     | 0.053484  | 0.101227  | 0.1837    | 0.5267         | 0.8095         | 0.8877         | 0.9436         | 0.9895         |
| recent_3step_mean_velocity | 10000 | 0.017307   | 0.020571  | 0.010742     | 0.059974  | 0.104997  | 0.186209  | 0.4706         | 0.7583         | 0.8562         | 0.9316         | 0.9877         |
| recent_accel_2step         | 10000 | 0.020174   | 0.026244  | 0.011994     | 0.069714  | 0.13995   | 0.290841  | 0.4237         | 0.7115         | 0.8329         | 0.9182         | 0.9758         |
| mean_velocity_2step        | 10000 | 0.025874   | 0.02255   | 0.019383     | 0.070939  | 0.106518  | 0.179087  | 0.2463         | 0.5124         | 0.6909         | 0.8774         | 0.986          |
| last_position              | 10000 | 0.051046   | 0.028024  | 0.046245     | 0.107478  | 0.107799  | 0.107942  | 0.0049         | 0.1347         | 0.2601         | 0.5569         | 0.8928         |

## Random KFold: recent_velocity_2step
| fold | count | mean_error | p95_error | p99_error | hit_rate_0.05m |
| ---- | ----- | ---------- | --------- | --------- | -------------- |
| 0    | 2000  | 0.012726   | 0.048451  | 0.085654  | 0.9525         |
| 1    | 2000  | 0.012534   | 0.041887  | 0.087593  | 0.963          |
| 2    | 2000  | 0.013105   | 0.043544  | 0.098287  | 0.9605         |
| 3    | 2000  | 0.012948   | 0.045987  | 0.098766  | 0.9535         |
| 4    | 2000  | 0.01339    | 0.044803  | 0.096354  | 0.956          |

## Worst Fold Summary: recent_velocity_2step
| split_name                          | worst_mean_fold | worst_mean_error | worst_p95_error | worst_p99_error |
| ----------------------------------- | --------------- | ---------------- | --------------- | --------------- |
| last_x_quantile                     | 4               | 0.013933         | 0.050663        | 0.098755        |
| last_y_quantile                     | 2               | 0.014286         | 0.052168        | 0.105468        |
| last_z_quantile                     | 2               | 0.014193         | 0.0516          | 0.096578        |
| random_kfold                        | 4               | 0.01339          | 0.048451        | 0.098766        |
| recent_speed_quantile               | 4               | 0.01921          | 0.069396        | 0.130888        |
| target_distance_quantile_diagnostic | 4               | 0.017767         | 0.060778        | 0.123876        |

## Split Fold Counts
| split_name                          | fold | count |
| ----------------------------------- | ---- | ----- |
| last_x_quantile                     | 0    | 2000  |
| last_x_quantile                     | 1    | 2000  |
| last_x_quantile                     | 2    | 2000  |
| last_x_quantile                     | 3    | 2000  |
| last_x_quantile                     | 4    | 2000  |
| last_y_quantile                     | 0    | 2000  |
| last_y_quantile                     | 1    | 2000  |
| last_y_quantile                     | 2    | 2000  |
| last_y_quantile                     | 3    | 2000  |
| last_y_quantile                     | 4    | 2000  |
| last_z_quantile                     | 0    | 2000  |
| last_z_quantile                     | 1    | 2000  |
| last_z_quantile                     | 2    | 2000  |
| last_z_quantile                     | 3    | 2000  |
| last_z_quantile                     | 4    | 2000  |
| random_kfold                        | 0    | 2000  |
| random_kfold                        | 1    | 2000  |
| random_kfold                        | 2    | 2000  |
| random_kfold                        | 3    | 2000  |
| random_kfold                        | 4    | 2000  |
| recent_speed_quantile               | 0    | 2000  |
| recent_speed_quantile               | 1    | 2000  |
| recent_speed_quantile               | 2    | 2000  |
| recent_speed_quantile               | 3    | 2000  |
| recent_speed_quantile               | 4    | 2000  |
| target_distance_quantile_diagnostic | 0    | 2000  |
| target_distance_quantile_diagnostic | 1    | 2000  |
| target_distance_quantile_diagnostic | 2    | 2000  |
| target_distance_quantile_diagnostic | 3    | 2000  |
| target_distance_quantile_diagnostic | 4    | 2000  |
