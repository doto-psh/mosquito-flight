# Tree-Based Models

- best_model: `extratrees_residual_deeper`
- best_target_type: `target_residual_recent_velocity_2step`
- best_mean_error: 0.012382 m

## CV Summary
| model                             | target_type                           | count | mean_error | std_error | median_error | p95_error | p99_error | max_error | hit_rate_0.01m | hit_rate_0.02m | hit_rate_0.03m | hit_rate_0.05m | hit_rate_0.10m |
| --------------------------------- | ------------------------------------- | ----- | ---------- | --------- | ------------ | --------- | --------- | --------- | -------------- | -------------- | -------------- | -------------- | -------------- |
| extratrees_residual_deeper        | target_residual_recent_velocity_2step | 10000 | 0.012382   | 0.015223  | 0.008152     | 0.03975   | 0.082177  | 0.167413  | 0.5975         | 0.8584         | 0.9214         | 0.9654         | 0.9953         |
| extratrees_residual_regularized   | target_residual_recent_velocity_2step | 10000 | 0.012482   | 0.015357  | 0.008292     | 0.040465  | 0.083148  | 0.16685   | 0.5916         | 0.8605         | 0.9214         | 0.9648         | 0.9951         |
| randomforest_residual_regularized | target_residual_recent_velocity_2step | 10000 | 0.012489   | 0.015366  | 0.008272     | 0.040257  | 0.083217  | 0.166967  | 0.5886         | 0.8577         | 0.9205         | 0.9642         | 0.9955         |
| extratrees_delta_regularized      | target_delta_last                     | 10000 | 0.014173   | 0.015932  | 0.009657     | 0.044826  | 0.082967  | 0.177424  | 0.5157         | 0.8164         | 0.9041         | 0.9598         | 0.9949         |

## Baseline Comparison
| model                          | target_type                           | count | mean_error | std_error | median_error | p95_error | p99_error | max_error | hit_rate_0.01m | hit_rate_0.02m | hit_rate_0.03m | hit_rate_0.05m | hit_rate_0.10m | alpha  | seed |
| ------------------------------ | ------------------------------------- | ----- | ---------- | --------- | ------------ | --------- | --------- | --------- | -------------- | -------------- | -------------- | -------------- | -------------- | ------ | ---- |
| extratrees_residual_deeper     | target_residual_recent_velocity_2step | 10000 | 0.012382   | 0.015223  | 0.008152     | 0.03975   | 0.082177  | 0.167413  | 0.5975         | 0.8584         | 0.9214         | 0.9654         | 0.9953         | nan    | nan  |
| baseline_recent_velocity_2step | baseline                              | 10000 | 0.012941   | 0.016992  | 0.008325     | 0.0448    | 0.093991  | 0.178847  | 0.5788         | 0.8585         | 0.9137         | 0.9571         | 0.9923         | nan    | nan  |
| best_ridge                     | target_residual_recent_velocity_2step | 10000 | 0.013218   | 0.015094  | 0.009123     | 0.040005  | 0.082917  | 0.167344  | 0.5495         | 0.8529         | 0.9215         | 0.9655         | 0.995          | 1000.0 | 42.0 |
| baseline_damped_velocity       | baseline                              | 10000 | 0.013866   | 0.015881  | 0.010087     | 0.043166  | 0.088552  | 0.169277  | 0.496          | 0.8479         | 0.9188         | 0.9609         | 0.9941         | nan    | nan  |

## Best Model Fold Summary
| model                      | target_type                           | fold | count | mean_error | std_error | median_error | p95_error | p99_error | max_error | hit_rate_0.01m | hit_rate_0.02m | hit_rate_0.03m | hit_rate_0.05m | hit_rate_0.10m |
| -------------------------- | ------------------------------------- | ---- | ----- | ---------- | --------- | ------------ | --------- | --------- | --------- | -------------- | -------------- | -------------- | -------------- | -------------- |
| extratrees_residual_deeper | target_residual_recent_velocity_2step | 0    | 2000  | 0.012209   | 0.0148    | 0.007882     | 0.042962  | 0.079173  | 0.154778  | 0.6165         | 0.8605         | 0.9125         | 0.9645         | 0.997          |
| extratrees_residual_deeper | target_residual_recent_velocity_2step | 1    | 2000  | 0.012095   | 0.014153  | 0.008119     | 0.037782  | 0.076422  | 0.158226  | 0.5935         | 0.854          | 0.9275         | 0.9685         | 0.996          |
| extratrees_residual_deeper | target_residual_recent_velocity_2step | 2    | 2000  | 0.012539   | 0.015481  | 0.008215     | 0.037862  | 0.083645  | 0.167413  | 0.5945         | 0.8495         | 0.9215         | 0.9675         | 0.995          |
| extratrees_residual_deeper | target_residual_recent_velocity_2step | 3    | 2000  | 0.012266   | 0.016093  | 0.008099     | 0.040803  | 0.087512  | 0.150809  | 0.603          | 0.8795         | 0.927          | 0.961          | 0.9935         |
| extratrees_residual_deeper | target_residual_recent_velocity_2step | 4    | 2000  | 0.012803   | 0.015521  | 0.008485     | 0.04215   | 0.082184  | 0.162822  | 0.58           | 0.8485         | 0.9185         | 0.9655         | 0.995          |

## Best Model Recent Speed Stress
| model                      | split_name            | fold | count | mean_error | std_error | median_error | p95_error | p99_error | max_error | hit_rate_0.01m | hit_rate_0.02m | hit_rate_0.03m | hit_rate_0.05m | hit_rate_0.10m |
| -------------------------- | --------------------- | ---- | ----- | ---------- | --------- | ------------ | --------- | --------- | --------- | -------------- | -------------- | -------------- | -------------- | -------------- |
| extratrees_residual_deeper | recent_speed_quantile | 0    | 2000  | 0.005897   | 0.007215  | 0.003612     | 0.016827  | 0.03931   | 0.064418  | 0.843          | 0.962          | 0.9815         | 0.9945         | 1.0            |
| extratrees_residual_deeper | recent_speed_quantile | 1    | 2000  | 0.009304   | 0.01006   | 0.006162     | 0.028843  | 0.052748  | 0.097622  | 0.7185         | 0.9105         | 0.951          | 0.986          | 1.0            |
| extratrees_residual_deeper | recent_speed_quantile | 2    | 2000  | 0.011984   | 0.01294   | 0.008136     | 0.037396  | 0.069488  | 0.1026    | 0.607          | 0.867          | 0.9255         | 0.9725         | 0.999          |
| extratrees_residual_deeper | recent_speed_quantile | 3    | 2000  | 0.015469   | 0.016053  | 0.010581     | 0.050667  | 0.084998  | 0.127165  | 0.4675         | 0.8035         | 0.8895         | 0.948          | 0.9965         |
| extratrees_residual_deeper | recent_speed_quantile | 4    | 2000  | 0.019257   | 0.021732  | 0.012342     | 0.062785  | 0.119547  | 0.167413  | 0.3515         | 0.749          | 0.8595         | 0.926          | 0.981          |

## Improvement Summary
| model                      | improved_count | worsened_count | improved_rate | mean_improvement | median_improvement |
| -------------------------- | -------------- | -------------- | ------------- | ---------------- | ------------------ |
| extratrees_residual_deeper | 5636           | 4364           | 0.5636        | 0.000558         | 0.000174           |

## Top Feature Importance
| feature                            | importance |
| ---------------------------------- | ---------- |
| ax_s10                             | 0.032091   |
| dx_s09                             | 0.019779   |
| vx_s09                             | 0.019305   |
| recent_accel_3d                    | 0.016489   |
| min_cos_turn                       | 0.016427   |
| accel_3d_s10                       | 0.016311   |
| dy_s09                             | 0.014874   |
| ay_s10                             | 0.014178   |
| vy_s09                             | 0.013977   |
| rel_x_t08                          | 0.012679   |
| rel_x_t07                          | 0.010511   |
| rel_y_t07                          | 0.00995    |
| rel_y_t08                          | 0.009762   |
| az_s10                             | 0.008225   |
| vz_s09                             | 0.007956   |
| rel_x_t06                          | 0.007874   |
| recent_velocity_2step_delta_x      | 0.007716   |
| dz_s09                             | 0.00761    |
| cos_turn_s07                       | 0.007332   |
| dx_s10                             | 0.00709    |
| vx_s10                             | 0.006886   |
| cos_turn_s06                       | 0.006788   |
| vy_s08                             | 0.006757   |
| dx_s08                             | 0.006687   |
| dy_s08                             | 0.006673   |
| rel_x_t09                          | 0.006639   |
| az_s08                             | 0.006601   |
| rel_y_t06                          | 0.006529   |
| damped_velocity_delta_x            | 0.006464   |
| recent_cos_turn                    | 0.006417   |
| mean_accel_3d                      | 0.006387   |
| mean_cos_turn                      | 0.006237   |
| cos_turn_s10                       | 0.00611    |
| damped_velocity_delta_y            | 0.006055   |
| vx_s08                             | 0.006049   |
| max_accel_3d                       | 0.005973   |
| vy_s10                             | 0.005937   |
| rel_z_t07                          | 0.005843   |
| recent_velocity_2step_delta_y      | 0.005792   |
| dy_s10                             | 0.005782   |
| rel_y_t09                          | 0.005737   |
| ay_s07                             | 0.005603   |
| damped_velocity_distance_from_last | 0.005559   |
| dz_s08                             | 0.00555    |
| accel_3d_s08                       | 0.005523   |
| std_speed_3d                       | 0.005433   |
| speed_3d_s09                       | 0.005382   |
| rel_z_t08                          | 0.005352   |
| ay_s08                             | 0.005259   |
| recent_velocity_2step_pred_y       | 0.005234   |

## Top Errors
| id          | model                      | target_type                           | pred_x   | pred_y    | pred_z    | target_x | target_y  | target_z  | err_x     | err_y     | err_z     | error_3d | baseline_recent_velocity_error_3d | improvement_vs_recent_velocity | recent_speed_3d | last_x   | last_y    | last_z    | target_distance_from_last |
| ----------- | -------------------------- | ------------------------------------- | -------- | --------- | --------- | -------- | --------- | --------- | --------- | --------- | --------- | -------- | --------------------------------- | ------------------------------ | --------------- | -------- | --------- | --------- | ------------------------- |
| TRAIN_05181 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 1.939494 | -0.322864 | 0.138525  | 1.803254 | -0.378798 | 0.058919  | 0.13624   | 0.055934  | 0.079606  | 0.167413 | 0.169662                          | 0.002249                       | 1.343548        | 1.866624 | -0.390669 | 0.115502  | 0.085781                  |
| TRAIN_03230 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 3.59972  | 0.182185  | 0.291194  | 3.48096  | 0.082125  | 0.340133  | 0.11876   | 0.10006   | -0.048939 | 0.162822 | 0.168013                          | 0.00519                        | 1.337971        | 3.52804  | 0.118563  | 0.325424  | 0.061324                  |
| TRAIN_05021 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 1.699489 | -0.177129 | 0.191346  | 1.552422 | -0.23471  | 0.200898  | 0.147067  | 0.057581  | -0.009552 | 0.158226 | 0.175996                          | 0.01777                        | 1.146826        | 1.629576 | -0.199067 | 0.201869  | 0.084995                  |
| TRAIN_06991 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 2.240771 | -0.972314 | -0.263768 | 2.121272 | -1.060828 | -0.313778 | 0.119499  | 0.088514  | 0.05001   | 0.156894 | 0.159774                          | 0.00288                        | 1.348177        | 2.150998 | -0.984128 | -0.303064 | 0.082954                  |
| TRAIN_05399 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 2.791182 | 1.144363  | -0.423329 | 2.729006 | 1.216248  | -0.545488 | 0.062176  | -0.071885 | 0.122159  | 0.154778 | 0.161551                          | 0.006774                       | 1.06422         | 2.734956 | 1.170285  | -0.469995 | 0.088584                  |
| TRAIN_09288 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 1.440775 | -0.137281 | 0.204132  | 1.374682 | -0.271325 | 0.183949  | 0.066093  | 0.134044  | 0.020183  | 0.150809 | 0.166292                          | 0.015483                       | 1.055509        | 1.427958 | -0.203995 | 0.188     | 0.085954                  |
| TRAIN_01732 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 1.890999 | -0.7845   | 0.223441  | 1.977592 | -0.90272  | 0.188923  | -0.086593 | 0.11822   | 0.034518  | 0.150552 | 0.159382                          | 0.00883                        | 1.118214        | 1.933586 | -0.851697 | 0.238992  | 0.083945                  |
| TRAIN_02911 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 4.04178  | -0.399181 | 0.914008  | 3.908804 | -0.354384 | 0.955601  | 0.132976  | -0.044797 | -0.041593 | 0.146353 | 0.158827                          | 0.012474                       | 1.208165        | 3.964665 | -0.414957 | 0.939444  | 0.083968                  |
| TRAIN_01064 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 5.723408 | 0.586373  | -0.253416 | 5.868337 | 0.585083  | -0.2655   | -0.144929 | 0.00129   | 0.012084  | 0.145438 | 0.152659                          | 0.007221                       | 1.347444        | 5.814795 | 0.549765  | -0.253994 | 0.065165                  |
| TRAIN_09797 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 1.17412  | 0.16346   | -0.411206 | 1.28387  | 0.255527  | -0.410641 | -0.10975  | -0.092067 | -0.000565 | 0.143254 | 0.178847                          | 0.035593                       | 1.257378        | 1.232203 | 0.184702  | -0.420236 | 0.088191                  |
| TRAIN_05124 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 1.372999 | 0.526155  | 0.041786  | 1.257896 | 0.443466  | 0.056991  | 0.115103  | 0.082689  | -0.015205 | 0.14254  | 0.145352                          | 0.002813                       | 1.292573        | 1.280521 | 0.484003  | 0.039118  | 0.049745                  |
| TRAIN_07375 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 2.109789 | -0.020591 | -0.137207 | 2.089763 | -0.045191 | -0.00483  | 0.020026  | 0.0246    | -0.132377 | 0.136124 | 0.136265                          | 0.000141                       | 1.326742        | 2.031044 | -0.013525 | -0.078855 | 0.099651                  |
| TRAIN_04844 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 3.402652 | -0.159477 | 0.025441  | 3.533043 | -0.147168 | 0.055526  | -0.130391 | -0.012309 | -0.030085 | 0.134381 | 0.134156                          | -0.000225                      | 0.943955        | 3.47137  | -0.173082 | 0.054849  | 0.0669                    |
| TRAIN_01375 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 2.25913  | 0.658339  | 0.31861   | 2.208678 | 0.535813  | 0.326594  | 0.050452  | 0.122526  | -0.007984 | 0.132747 | 0.136646                          | 0.003899                       | 1.274337        | 2.178427 | 0.622623  | 0.364307  | 0.099365                  |
| TRAIN_02174 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 3.86935  | -0.737956 | 1.002732  | 3.801617 | -0.626596 | 1.00626   | 0.067733  | -0.11136  | -0.003528 | 0.130389 | 0.133131                          | 0.002742                       | 1.304829        | 3.772572 | -0.702878 | 1.023652  | 0.083457                  |
| TRAIN_09366 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 0.804175 | -0.605525 | 0.12391   | 0.79641  | -0.476071 | 0.118781  | 0.007765  | -0.129454 | 0.005129  | 0.129788 | 0.137991                          | 0.008204                       | 1.133021        | 0.845786 | -0.553693 | 0.107125  | 0.092731                  |
| TRAIN_05439 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 2.021909 | -0.593031 | 0.210987  | 1.913824 | -0.658965 | 0.199098  | 0.108085  | 0.065934  | 0.011889  | 0.127165 | 0.1363                            | 0.009135                       | 0.855496        | 1.97275  | -0.623844 | 0.197459  | 0.068618                  |
| TRAIN_08953 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 3.848374 | 0.016599  | 0.234663  | 3.954675 | 0.079742  | 0.257466  | -0.106301 | -0.063143 | -0.022803 | 0.125726 | 0.134257                          | 0.008531                       | 1.078127        | 3.879648 | 0.081521  | 0.269556  | 0.076016                  |
| TRAIN_09201 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 4.876983 | -0.2762   | 0.301812  | 4.8668   | -0.151901 | 0.306238  | 0.010183  | -0.124299 | -0.004426 | 0.124794 | 0.135618                          | 0.010824                       | 1.303706        | 4.803253 | -0.225487 | 0.328828  | 0.099817                  |
| TRAIN_02059 | extratrees_residual_deeper | target_residual_recent_velocity_2step | 2.178019 | -0.10302  | 0.104024  | 2.228782 | -0.206978 | 0.061956  | -0.050763 | 0.103958  | 0.042068  | 0.123101 | 0.132536                          | 0.009435                       | 1.211005        | 2.1863   | -0.182766 | 0.131244  | 0.084804                  |
