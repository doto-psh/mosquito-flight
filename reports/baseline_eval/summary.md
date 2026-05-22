# Full Baseline Evaluation

- train_samples: 10000
- baseline_count: 7
- damping: 1.8
- best_baseline_by_mean_error: recent_velocity_2step (0.012941 m)

## ID Checks
| check                      | value |
| -------------------------- | ----- |
| train_files                | 10000 |
| label_rows                 | 10000 |
| label_duplicate_ids        | 0     |
| train_files_missing_labels | 0     |
| labels_missing_train_files | 0     |

## Baseline Summary
| baseline                   | count   | mean     | std      | min      | 5%       | 50%      | 95%      | 99%      | max      |
| -------------------------- | ------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- |
| recent_velocity_2step      | 10000.0 | 0.012941 | 0.016992 | 0.00017  | 0.00156  | 0.008325 | 0.0448   | 0.093991 | 0.178847 |
| damped_velocity            | 10000.0 | 0.013866 | 0.015881 | 0.000168 | 0.002012 | 0.010087 | 0.043166 | 0.088552 | 0.169277 |
| recent_2step_mean_velocity | 10000.0 | 0.015201 | 0.019105 | 7.8e-05  | 0.001769 | 0.009411 | 0.053484 | 0.101227 | 0.1837   |
| recent_3step_mean_velocity | 10000.0 | 0.017307 | 0.020571 | 0.000268 | 0.001981 | 0.010742 | 0.059974 | 0.104997 | 0.186209 |
| recent_accel_2step         | 10000.0 | 0.020174 | 0.026244 | 0.000224 | 0.00234  | 0.011994 | 0.069714 | 0.13995  | 0.290841 |
| mean_velocity_2step        | 10000.0 | 0.025874 | 0.02255  | 0.000366 | 0.003593 | 0.019383 | 0.070939 | 0.106518 | 0.179087 |
| last_position              | 10000.0 | 0.051046 | 0.028024 | 0.006517 | 0.013727 | 0.046245 | 0.107478 | 0.107799 | 0.107942 |
