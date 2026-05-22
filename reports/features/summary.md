# Feature Table Generation

- train_shape: 10000 rows x 234 columns
- test_shape: 10000 rows x 219 columns
- output_dir: `artifacts/features`

## Validation Summary
| check                        | value |
| ---------------------------- | ----- |
| split                        | train |
| file_count                   | 10000 |
| expected_id_count            | 10000 |
| missing_expected_ids         | 0     |
| files_without_expected_id    | 0     |
| split                        | test  |
| file_count                   | 10000 |
| expected_id_count            | 10000 |
| missing_expected_ids         | 0     |
| files_without_expected_id    | 0     |
| train_rows                   | 10000 |
| test_rows                    | 10000 |
| train_columns                | 234   |
| test_columns                 | 219   |
| common_feature_columns_match | True  |
| train_target_columns         | 15    |
| test_target_columns          | 0     |
| train_nan_count              | 0     |
| test_nan_count               | 0     |
| train_inf_count              | 0     |
| test_inf_count               | 0     |

## Baseline Reproduction
| baseline              | count | mean     | std      | min     | 5%      | 50%      | 95%    | 99%      | max      |
| --------------------- | ----- | -------- | -------- | ------- | ------- | -------- | ------ | -------- | -------- |
| recent_velocity_2step | 10000 | 0.012941 | 0.016992 | 0.00017 | 0.00156 | 0.008325 | 0.0448 | 0.093991 | 0.178847 |
