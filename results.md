# Mosquito Flight Results

이 파일은 각 단계에서 실행한 스크립트 결과와 그에 대한 해석을 누적 기록한다.

## 2026-05-22: Random Sample EDA

### 실행

```bash
uv run python eda_report.py
```

주요 산출물:

- `reports/eda_random_sample/summary.md`
- `reports/eda_random_sample/report.html`
- `reports/eda_random_sample/coordinate_summary.csv`
- `reports/eda_random_sample/motion_summary.csv`
- `reports/eda_random_sample/train_test_gap.csv`
- `reports/eda_random_sample/baseline_summary.csv`

### 결과

- train/test 파일 수는 각각 10,000개다.
- `train_labels.csv`와 train 파일 ID는 모두 매칭된다.
- `sample_submission.csv`와 test 파일 ID도 모두 매칭된다.
- 랜덤 품질 검사 기준:
  - train 300개, test 300개 모두 컬럼 정상
  - 모든 검사 샘플은 11개 row
  - 시간축은 `-400ms`부터 `0ms`까지 40ms 간격
  - 결측치와 중복 timestep 없음

랜덤 1,000개 샘플 기준 좌표/운동 분포:

- train 좌표 평균:
  - `x`: 2.757173
  - `y`: 0.034259
  - `z`: 0.153633
- test 좌표 평균:
  - `x`: 2.717150
  - `y`: 0.008319
  - `z`: 0.140442
- train 평균 3D speed: 0.617246 m/s
- test 평균 3D speed: 0.609544 m/s
- 마지막 관측점에서 라벨까지의 평균 이동 거리: 0.050024 m

랜덤 1,000개 샘플 기준 baseline 결과:

| baseline | mean error | median error | 95% error | 99% error |
| --- | ---: | ---: | ---: | ---: |
| `recent_velocity_2step` | 0.013124 | 0.008146 | 0.047168 | 0.098016 |
| `recent_accel_2step` | 0.020244 | 0.011877 | 0.070960 | 0.149527 |
| `mean_velocity_2step` | 0.025300 | 0.019111 | 0.068982 | 0.103814 |
| `last_position` | 0.050024 | 0.045130 | 0.107620 | 0.107815 |

### 해석

- 데이터 구조는 대회 설명과 일치한다.
- test의 좌표/속도 분포는 train과 큰 틀에서 유사하지만, 일부 평균과 분위수 차이는 있다.
- 단순히 마지막 좌표를 쓰면 평균 오차가 약 5cm로 크다.
- 최근 40ms 이동량을 2 step 외삽하는 `recent_velocity_2step`이 강한 baseline이다.
- 가속도 보정은 평균적으로 오히려 악화된다. 짧은 구간의 가속도 추정이 노이즈를 증폭할 가능성이 있다.

## 2026-05-22: Full Baseline Evaluation

### 실행

```bash
uv run python baseline_eval.py
```

주요 산출물:

- `reports/baseline_eval/summary.md`
- `reports/baseline_eval/baseline_summary.csv`
- `reports/baseline_eval/baseline_errors.csv`
- `reports/baseline_eval/best_baseline_predictions.csv`
- `reports/baseline_eval/id_checks.csv`

### 결과

전체 train 10,000개 기준 ID 검증:

- train 파일 수: 10,000
- label row 수: 10,000
- label 중복 ID: 0
- label이 없는 train 파일: 0
- train 파일이 없는 label: 0

전체 train 10,000개 기준 baseline 결과:

| baseline | mean error | median error | 95% error | 99% error | max error |
| --- | ---: | ---: | ---: | ---: | ---: |
| `recent_velocity_2step` | 0.012941 | 0.008325 | 0.044800 | 0.093991 | 0.178847 |
| `damped_velocity` | 0.013866 | 0.010087 | 0.043166 | 0.088552 | 0.169277 |
| `recent_2step_mean_velocity` | 0.015201 | 0.009411 | 0.053484 | 0.101227 | 0.183700 |
| `recent_3step_mean_velocity` | 0.017307 | 0.010742 | 0.059974 | 0.104997 | 0.186209 |
| `recent_accel_2step` | 0.020174 | 0.011994 | 0.069714 | 0.139950 | 0.290841 |
| `mean_velocity_2step` | 0.025874 | 0.019383 | 0.070939 | 0.106518 | 0.179087 |
| `last_position` | 0.051046 | 0.046245 | 0.107478 | 0.107799 | 0.107942 |

### 해석

- 전체 train에서도 `recent_velocity_2step`이 평균 오차 기준 최고 baseline이다.
- 랜덤 샘플 EDA 결과와 전체 평가 결과가 일관된다.
- `recent_velocity_2step`은 `last_position` 대비 평균 오차를 약 74.6% 줄인다.
- `damped_velocity`는 평균 오차는 `recent_velocity_2step`보다 약간 크지만, 95%, 99%, max error는 더 낮다.
- 따라서 이후 모델링에서는 평균 성능만 보면 `recent_velocity_2step`을 기준점으로 삼고, 큰 오차 억제 관점에서는 `damped_velocity`도 비교 대상으로 유지할 가치가 있다.
- `recent_accel_2step`은 최대 오차가 가장 커서, 단순 가속도 외삽은 노이즈에 취약해 보인다.

## Current Decision

- 다음 단계인 Feature Table Generation에서는 `recent_velocity_2step`과 `damped_velocity` 예측값 및 잔차를 feature/target 설계에 포함한다.
- 첫 ML 모델의 최소 목표는 전체 train 기준 `recent_velocity_2step`의 평균 3D error `0.012941 m`를 검증 환경에서 안정적으로 개선하는 것이다.
