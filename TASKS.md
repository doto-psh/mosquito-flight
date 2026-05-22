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

Primary metric:

- 3D Euclidean distance error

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

다음 작업은 `submission 제출 및 리더보드 결과 기록`이다.

이 단계에서 `submission_final.csv`와 보조 후보 제출 파일을 데이콘에 제출하고, public score를 `results.md`에 기록한다.
