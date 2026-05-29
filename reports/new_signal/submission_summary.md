# Along-track Deceleration Correction — Submissions

- gain (physics anchor 0.5*T^2): 0.00320
- along_accel last_k: 3
- blend weight (tree): 0.5
- mean correction magnitude: 0.00500 m (p95 0.01724 m)

## Submission Summary (OOF hit@1cm 기준)
| submission                          | oof_hit_rate_0.01m | rows  | x_mean   | y_mean   | z_mean   |
| ----------------------------------- | ------------------ | ----- | -------- | -------- | -------- |
| submission_accel_blend_rhitbest.csv | 0.6273             | 10000 | 2.703027 | 0.013857 | 0.123809 |
| submission_accel_blend_tree.csv     | 0.6248             | 10000 | 2.703051 | 0.013836 | 0.123805 |
| submission_accel_corrected.csv      | 0.6049             | 10000 | 2.703147 | 0.013858 | 0.123784 |

## 비교 기준
- 기존 public best: `submission_rhit_best.csv` = public 0.6302 (OOF 0.6127)
- 신규 후보는 OOF 0.6049~0.6273. 결정론적 물리 보정이므로 public 전이율이 높을 것으로 기대.
