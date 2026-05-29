# Mosquito Flight Competition Tasks

## Goal

과거 400ms 동안 40ms 간격으로 관측된 11개 3D 좌표를 사용해, 마지막 관측 시점 이후 80ms의 모기 위치를 예측한다.

## Current Status

- [x] 데이터 구조 확인
- [x] 랜덤 샘플 기반 EDA 스크립트 작성
- [x] 판단용 EDA 리포트 생성 스크립트 작성
- [x] 전체 train 기준 baseline 평가
- [x] feature table 생성
- [x] validation strategy 생성
- [x] first ML model 학습
- [x] tree-based models 실험
- [x] ensemble/postprocessing 실험
- [x] submission pipeline 생성
- [x] public leaderboard score 기록: `submission_final.csv` = `0.625`
- [x] R-Hit@1cm 개선 원인 분석
- [x] Hit@1cm-oriented ensemble search
- [x] Hit@1cm-focused model training
- [x] Hit@1cm submission candidates 생성
- [x] R-Hit@1cm 후보 제출 및 검증: `submission_rhit_best.csv` = `0.6302` (현재 best), `submission_rhit_speed_aware.csv` = `0.6278`

## Immediate Improvement Priorities

현재 public score는 `submission_final.csv` 기준 `0.625`이고, 리더보드 상위권은 약 `0.7`이다. 지금까지의 파이프라인은 `R-Hit@1cm`을 일부 계산했지만, 모델 선택과 후처리의 주 기준은 대부분 평균 3D error였다. 따라서 다음 작업은 평균 오차를 더 낮추는 것보다 `d <= 0.01m` 경계 근처의 샘플을 더 많이 안쪽으로 넣는 방향으로 재정렬한다.

우선 개선해야 할 사항:

1. 평가 지표 정렬 부족
   - 기존 best submission은 OOF mean error 기준 best ensemble이다.
   - 공식 평가는 `R-Hit@1cm`이므로, 모든 리포트와 모델 선택 기준을 `hit_rate_0.01m` 중심으로 바꿔야 한다.

2. 1cm 경계 샘플 분석 부족
   - `0.008m ~ 0.015m` error 구간은 후처리로 hit/miss가 바뀔 가능성이 큰 영역이다.
   - 이 구간에서 baseline, Ridge, ExtraTrees, ensemble 중 어떤 후보가 더 자주 맞히는지 확인해야 한다.

3. 속도 구간별 전략 부족
   - fast speed 구간은 평균 error가 가장 큰 stress zone이다.
   - 기존 fast shrink rule은 mean error에는 유리했지만, hit@1cm 기준으로도 최적인지 아직 확인하지 않았다.

4. 앙상블 탐색 기준 오류
   - 기존 grid search는 mean error 최적 후보를 우선했다.
   - 이제는 hit@1cm 최적 후보, mean error 최적 후보, tail 안정성 후보를 분리해서 비교해야 한다.

5. 모델 학습 목적의 불일치
   - ExtraTrees residual model은 현재 가장 강한 단일 모델이지만, hyperparameter 선택도 주로 mean error 중심이었다.
   - `min_samples_leaf`, `max_depth`, `max_features`, smoothing 강도를 hit@1cm 기준으로 다시 탐색해야 한다.

6. 제출 후보 관리 부족
   - public score와 OOF hit@1cm를 함께 저장하는 테이블이 필요하다.
   - 같은 기준으로 여러 제출 후보를 비교해야 public feedback을 다음 실험에 반영할 수 있다.

## Task List

### 1. Full Baseline Evaluation

- [x] train 10,000개 전체 CSV 로딩
- [x] 라벨과 ID 매칭 검증
- [x] baseline 예측 함수 구현
- [x] baseline별 3D error 계산
- [x] 평균, 중앙값, 95%, 99% 분위수 비교
- [x] 결과 CSV 저장

Candidate baselines:

- `last_position`: 마지막 관측 좌표 그대로 사용
- `recent_velocity_2step`: 최근 40ms 이동량을 2 step 외삽
- `mean_velocity_2step`: 전체 400ms 평균 이동량을 2 step 외삽
- `recent_2step_mean_velocity`: 최근 2개 이동량 평균을 2 step 외삽
- `recent_3step_mean_velocity`: 최근 3개 이동량 평균을 2 step 외삽
- `recent_accel_2step`: 최근 속도와 최근 가속도 기반 외삽
- `damped_velocity`: 최근 속도를 약간 줄인 외삽

Expected output:

- `reports/baseline_eval/baseline_summary.csv`
- `reports/baseline_eval/baseline_errors.csv`
- `reports/baseline_eval/summary.md`

### 2. Feature Table Generation

- [x] train/test CSV를 샘플당 1-row feature table로 변환
- [x] 원본 11개 좌표 feature 추가
- [x] 마지막 좌표 기준 상대좌표 feature 추가
- [x] 속도, 가속도, 이동거리 feature 추가
- [x] 방향 변화량 feature 추가
- [x] train target을 `target - last_position` 형태로 추가
- [x] feature table 저장

Expected output:

- `artifacts/features/train_features.csv`
- `artifacts/features/test_features.csv`
- `artifacts/features/train_features.parquet`
- `artifacts/features/test_features.parquet`

### 3. Validation Strategy

- [x] random KFold 평가 함수 작성
- [x] 위치 구간 기반 split 검토
- [x] 속도/이동량 구간 기반 split 검토
- [x] baseline과 ML 모델을 같은 지표로 비교

Historical primary metric:

- 3D Euclidean distance error

Current competition metric:

- `R-Hit@1cm`: 3D Euclidean distance `d <= 0.01m`인 샘플 비율

### 4. First ML Model

- [x] Ridge regression baseline 학습
- [x] target 후보 비교
  - `target_position`
  - `target - last_position`
  - `target - recent_velocity_2step_prediction`
- [x] CV 점수와 baseline 점수 비교
- [x] 예측 오차가 큰 샘플 분석

### 5. Tree-Based Models

- [x] ExtraTrees 또는 RandomForest 실험
- [x] LightGBM/XGBoost/CatBoost는 이번 단계에서 제외 결정
- [x] overfit 여부 확인
- [x] feature importance 확인

### 6. Ensemble And Postprocessing

- [x] 강한 baseline과 ML residual 모델 결합
- [x] 여러 모델 평균 실험
- [x] 큰 오차 샘플의 공통 패턴 확인
- [x] 보정 규칙 적용 여부 판단

### 7. Submission Pipeline

- [x] test feature 생성
- [x] 최종 모델 예측
- [x] `sample_submission.csv` 형식 검증
- [x] 제출 파일 저장

Expected output:

- `submissions/submission_baseline.csv`
- `submissions/submission_model.csv`

## Next Task

다음 작업은 `12. Leaderboard Feedback Loop`다.

이 단계에서 제출 파일별 public score를 기록하고, OOF hit@1cm와 public score의 관계를 추적한다.

## Improvement Tasks For R-Hit@1cm

대회 평가는 3D Euclidean distance 평균이 아니라 `d <= 0.01m` 적중률이다. 따라서 이후 작업은 평균 오차 최소화가 아니라 `hit_rate_0.01m` 최대화를 primary objective로 둔다.

### 8. R-Hit@1cm 개선 원인 분석

- [x] 기존 OOF 예측 파일 수집
  - `recent_velocity_2step` baseline prediction
  - `damped_velocity` baseline prediction
  - Ridge OOF prediction
  - ExtraTrees OOF prediction
  - current ensemble OOF prediction
- [x] 모든 후보에 대해 공식 산식과 동일한 `R-Hit@1cm` 계산
  - `distance = norm(pred - true)`
  - `hit_rate_0.01m = mean(distance <= 0.01)`
  - 함께 볼 보조 지표: mean, median, p90, p95, p99, hit@2cm, hit@5cm
- [x] 후보 비교표를 `hit_rate_0.01m` 기준으로 재정렬
  - mean error best와 hit@1cm best가 같은지 확인
  - public score `0.625`와 OOF hit@1cm `0.6050` 차이 기록
- [x] 1cm 경계 샘플 정의 및 추출
  - near-hit: `0.008m <= error < 0.010m`
  - near-miss: `0.010m <= error <= 0.015m`
  - hard-miss: `error > 0.015m`
  - 경계 샘플에서 모델별 hit/miss 전환표 생성
- [x] 1cm 경계 안팎 feature 분포 비교
  - recent speed
  - recent acceleration
  - turn/cosine direction change
  - last position coordinate
  - target distance from last position
- [x] speed quantile별 hit@1cm 비교
  - 특히 `recent_speed_quantile == 4` 구간에서 baseline/tree/ensemble 순위 확인
  - fast shrink rule이 hit@1cm에도 유효한지 확인
- [x] 분석 결과를 `results.md`에 해석과 함께 기록
  - 단순 수치 나열이 아니라 다음 실험 방향을 명시한다.

Questions to answer:

- 어떤 후보가 OOF `hit_rate_0.01m` 최고인가?
- 평균 error는 낮지만 hit@1cm가 낮은 모델은 무엇인가?
- 1cm 근처 샘플에서 tree/baseline/Ridge 중 누가 더 자주 맞히는가?
- hit@1cm 실패 샘플은 속도, 가속도, 방향 변화, 좌표 위치 중 어떤 특징이 강한가?
- public score `0.625`는 OOF 대비 낙관적인지, 비슷한지, 보수적인지?

Expected output:

- `reports/rhit_analysis/model_hit_summary.csv`
- `reports/rhit_analysis/boundary_samples.csv`
- `reports/rhit_analysis/boundary_feature_summary.csv`
- `reports/rhit_analysis/speed_quantile_hit_summary.csv`
- `reports/rhit_analysis/model_transition_summary.csv`
- `reports/rhit_analysis/summary.md`

### 9. Hit@1cm-Oriented Ensemble Search

- [x] 기존 ensemble grid 결과를 `hit_rate_0.01m` 기준으로 재평가
  - 기존 mean best가 hit best인지 확인
  - 기존 hit best가 public 후보로 더 적합한지 판단
- [x] 고정 weight blend 탐색
  - `tree` vs `recent_velocity_2step`
  - `tree` vs `damped_velocity`
  - `tree` vs `Ridge`
  - weight 범위: `0.0`부터 `1.0`까지 촘촘하게 탐색
- [x] speed-aware blend 탐색
  - speed quantile 0~4별 최적 weight 탐색
  - 빠른 속도 구간만 shrink하는 기존 rule을 hit@1cm 기준으로 재탐색
  - quantile별 best model selection rule도 함께 비교
- [x] disagreement-aware selection 탐색
  - tree와 baseline 예측 거리 차이를 confidence proxy로 사용
  - prediction disagreement가 작은 샘플은 tree 사용
  - disagreement가 큰 샘플은 baseline/damped/shrink 중 선택
- [x] boundary-aware postprocessing 탐색
  - OOF에서 near-miss를 near-hit로 바꾸는 후보를 우선
  - hit를 miss로 바꾸는 비용도 함께 기록
- [x] best 후보를 목적별로 분리 저장
  - best hit@1cm
  - best mean error
  - best p95/p99
  - best fast-speed hit@1cm

Candidate rules:

- 전체 고정 blend:
  - `tree` vs `recent_velocity_2step`
  - `tree` vs `damped_velocity`
  - `tree` vs `Ridge`
- speed-aware blend:
  - speed quantile 0~4 각각 다른 tree weight 적용
  - 빠른 구간에서 baseline/tree/damped 중 hit@1cm가 높은 후보 선택
- confidence-aware selection:
  - tree와 baseline 예측 거리가 작으면 tree 사용
  - tree와 baseline 예측 거리가 크면 baseline 또는 shrink 사용
- boundary-aware shrink:
  - OOF에서 `0.008m~0.015m` 구간을 가장 많이 1cm 안으로 넣는 shrink 선택

Expected output:

- `reports/rhit_ensemble/hit_grid_results.csv`
- `reports/rhit_ensemble/best_hit_summary.csv`
- `reports/rhit_ensemble/speed_aware_grid_results.csv`
- `reports/rhit_ensemble/speed_bin_selection_details.csv`
- `reports/rhit_ensemble/disagreement_rule_results.csv`
- `reports/rhit_ensemble/boundary_rule_results.csv`
- `reports/rhit_ensemble/oracle_diagnostics.csv`
- `artifacts/models/rhit_ensemble/ensemble_metadata.json`
- `artifacts/models/rhit_ensemble/oof_predictions.csv`

### 10. Hit@1cm-Focused Model Training

- [x] residual 회귀 target 유지
  - 기본 target: `target_residual_recent_velocity_2step`
  - 보조 비교: `target_delta_last`, `target_position`
- [x] 모델 선택 기준을 hit@1cm로 변경
  - primary: OOF `hit_rate_0.01m`
  - secondary: fast-speed fold hit@1cm, mean error, p95, p99
- [x] ExtraTrees config 재탐색
  - `n_estimators`
  - `max_depth`
  - `min_samples_leaf`
  - `max_features`
  - bootstrap 여부
- [x] RandomForest config 재탐색
  - 더 강한 averaging이 1cm hit에 유리한지 확인
  - ExtraTrees보다 덜 흔들리는지 비교
- [x] residual smoothing 실험
  - 예측 residual scale shrink
  - 축별 shrink
  - speed quantile별 residual shrink
- [x] stress split별 결과 기록
  - random fold
  - recent speed quantile fold
  - last position quantile fold
- [x] 모델별 top feature importance 재확인
  - hit@1cm 개선 모델이 어떤 feature를 더 쓰는지 확인

Candidate configs:

- ExtraTrees with shallower depth for less overshoot
- ExtraTrees with larger `min_samples_leaf` for smoother residual
- RandomForest with stronger averaging
- Multi-output residual model 유지

Expected output:

- `reports/rhit_tree_models/cv_summary.csv`
- `reports/rhit_tree_models/hit_summary.csv`
- `reports/rhit_tree_models/stress_split_summary.csv`
- `reports/rhit_tree_models/residual_shrink_summary.csv`
- `reports/rhit_tree_models/feature_importance.csv`
- `reports/rhit_tree_models/benchmark_summary.csv`
- `artifacts/models/rhit_tree_models/oof_predictions.csv`
- `artifacts/models/rhit_tree_models/model.joblib`
- `artifacts/models/rhit_tree_models/model_metadata.json`

### 11. Hit@1cm Submission Candidates

- [x] `data/sample_submission.csv`를 template으로 복사해 제출 파일 생성
- [x] hit@1cm OOF 최고 후보로 submission 생성
- [x] mean error 최고 후보와 hit@1cm 최고 후보를 별도 생성
- [x] speed-aware 최고 후보를 별도 생성
- [x] ExtraTrees 단일 모델 후보 유지
- [x] baseline 후보도 control submission으로 유지
- [x] 모든 제출 파일 검증
  - row count 10,000
  - columns `id,x,y,z`
  - sample submission과 ID 순서 동일
  - NaN/inf 없음
- [ ] public 제출 결과를 `results.md`에 기록
- [ ] public score 기준으로 후보 유지/폐기 결정

Submission candidates:

- `submission_rhit_best.csv`
- `submission_rhit_tree_best.csv`
- `submission_rhit_speed_aware.csv`
- `submission_extratrees_residual_deeper.csv`
- `submission_recent_velocity_2step.csv`

Expected output:

- `submissions/submission_rhit_best.csv`
- `submissions/submission_rhit_tree_best.csv`
- `submissions/submission_rhit_speed_aware.csv`
- `submissions/submission_extratrees_residual_deeper.csv`
- `submissions/submission_recent_velocity_2step.csv`
- `reports/submission_rhit/submission_summary.csv`
- `reports/submission_rhit/prediction_shift_summary.csv`
- `reports/submission_rhit/speed_bin_summary.csv`
- `reports/submission_rhit/summary.md`

### 12. Leaderboard Feedback Loop

- [x] 각 제출 파일과 public score 매핑표 작성 → `reports/leaderboard/submission_scores.csv`
  - submission file
  - model/rule name
  - OOF hit@1cm
  - OOF mean error
  - public score
  - submission date
- [x] OOF hit@1cm와 public score의 상관 확인 (gain 전이율: speed_aware 47%, best 68%)
- [x] public score가 OOF와 다르게 움직이는 후보 분석
  - public이 OOF보다 일관되게 +0.017~0.020 높음 (public subset이 더 쉬움)
  - OOF 개선폭의 30~50%가 public에서 증발 (선택 과적합 부분 확인)
  - 선택 자유도가 낮은 후보(예측 신규 생성)가 더 잘 전이됨
- [x] 최종 후보 선정 기준 업데이트
  - public score 우선, 신규 후보는 OOF Δ를 0.5배 할인해 기대 public 추정
  - source oracle 상한 0.6816 → 미세 튜닝 소진, 새 feature/base model 필요
- [ ] 제출 횟수 관리 (남은 작업: 일일 제출 제한 확인 및 차기 후보 우선순위)

Expected output:

- [x] `reports/leaderboard/submission_scores.csv`
- [x] `reports/leaderboard/score_analysis.md`
- [x] `results.md` public/private tracking section
