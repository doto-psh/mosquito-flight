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
  - train/test 모두 10,000개 샘플이고, 각 샘플은 11개 timestep으로 구성된다.
  - 시간축과 컬럼 구조가 안정적이므로, 이후 단계에서는 별도 보정 없이 파일별 궤적을 고정 길이 배열로 변환해도 된다.
  - 결측치와 중복 timestep이 발견되지 않아 초기 전처리 비용은 낮다.
- train/test 분포는 큰 틀에서 유사하지만 완전히 같지는 않다.
  - 좌표 평균과 속도 평균은 비슷한 수준이다.
  - 다만 일부 좌표 분위수 차이가 있으므로, 모델이 특정 절대 위치를 외우는 방식은 위험하다.
  - 대회 설명처럼 train/test 환경이 다를 수 있으므로, 절대 좌표보다 상대 이동량, 속도, 방향 변화 같은 운동 패턴 feature가 중요하다.
- 마지막 좌표만 사용하는 방식은 충분하지 않다.
  - `last_position` 평균 error는 약 `0.050024 m`로, 마지막 관측 이후 80ms 동안 평균 약 5cm 이동한다는 뜻이다.
  - 따라서 예측 문제의 핵심은 현재 위치 추정이 아니라 짧은 미래 이동량 보정이다.
- 최근 속도 기반 외삽이 매우 강하다.
  - `recent_velocity_2step` 평균 error는 `0.013124 m`로, `last_position` 대비 큰 폭으로 개선된다.
  - 입력 timestep 간격이 40ms이고 target이 +80ms이므로, 최근 displacement를 2번 더하는 물리적 가정이 데이터와 잘 맞는다.
- 단순 가속도 보정은 조심해야 한다.
  - `recent_accel_2step`은 평균과 tail error 모두 `recent_velocity_2step`보다 나쁘다.
  - 11개 관측점의 짧은 시계열에서 가속도를 단순 차분으로 추정하면 관측 노이즈까지 증폭할 가능성이 높다.
- 다음 판단:
  - 전체 train 기준으로 baseline을 다시 평가해 랜덤 샘플 결과가 우연이 아닌지 확인해야 한다.
  - 이후 feature는 절대 좌표만이 아니라 최근 속도, 상대좌표, 방향 변화, baseline residual을 중심으로 설계한다.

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
  - 랜덤 샘플 EDA의 결론이 전체 10,000개 평가에서도 유지된다.
  - 평균 error `0.012941 m`, median error `0.008325 m`이므로 일반적인 샘플에서는 최근 속도 외삽만으로도 상당히 정밀하다.
  - 이후 모델은 이 기준을 넘지 못하면 실전 가치가 낮다.
- `recent_velocity_2step`은 `last_position` 대비 평균 오차를 약 74.6% 줄인다.
  - `last_position` 평균 error: `0.051046 m`
  - `recent_velocity_2step` 평균 error: `0.012941 m`
  - 이는 이 문제가 정적 위치 예측보다 운동량 외삽 문제에 가깝다는 것을 확인해준다.
- `damped_velocity`는 평균과 tail error의 trade-off를 보여준다.
  - 평균 error는 `0.013866 m`로 `recent_velocity_2step`보다 약간 나쁘다.
  - 하지만 95%, 99%, max error는 각각 `0.043166`, `0.088552`, `0.169277`로 더 낮다.
  - 대회 평가가 명중률 중심이라면, 특정 반경 밖으로 크게 벗어나는 샘플을 줄이는 것이 평균 error 개선보다 더 중요할 수 있다.
  - 따라서 이후 검증 리포트에서는 mean뿐 아니라 95%, 99%, max 또는 hit-rate proxy를 함께 봐야 한다.
- 최근 여러 step 평균 속도는 안정화 효과가 있지만 평균 성능은 떨어진다.
  - `recent_2step_mean_velocity`, `recent_3step_mean_velocity`는 `recent_velocity_2step`보다 평균 error가 크다.
  - 가장 최근 40ms 이동량이 +80ms 예측에 가장 강한 신호로 보인다.
  - 다만 노이즈가 큰 샘플에서는 damped 또는 평균 속도가 유리할 수 있으므로, feature로는 포함할 가치가 있다.
- 단순 가속도 외삽은 현재 형태로는 부적합하다.
  - `recent_accel_2step`은 평균 error가 `0.020174 m`, max error가 `0.290841 m`로 가장 위험한 축에 속한다.
  - 가속도 자체를 버리기보다는, 모델 feature로 제공하고 학습 모델이 사용할지 판단하게 하는 편이 낫다.
- 다음 판단:
  - Feature Table Generation에서는 `recent_velocity_2step`을 메인 baseline으로 포함한다.
  - `damped_velocity`도 tail error 개선 후보로 feature와 residual target에 포함한다.
  - 첫 ML 모델은 절대 target보다 `target - recent_velocity_2step_pred` residual을 예측하는 방식으로 시작하는 것이 합리적이다.

## Current Decision

- 다음 단계인 Feature Table Generation에서는 `recent_velocity_2step`과 `damped_velocity` 예측값 및 잔차를 feature/target 설계에 포함한다.
- 첫 ML 모델의 최소 목표는 전체 train 기준 `recent_velocity_2step`의 평균 3D error `0.012941 m`를 검증 환경에서 안정적으로 개선하는 것이다.

## 2026-05-22: Feature Table Generation

### 실행

```bash
uv run python generate_features.py
```

주요 산출물:

- `artifacts/features/train_features.csv`
- `artifacts/features/test_features.csv`
- `artifacts/features/train_features.parquet`
- `artifacts/features/test_features.parquet`
- `reports/features/summary.md`
- `reports/features/feature_summary.csv`

### 결과

- train feature table: 10000 rows x 234 columns
- test feature table: 10000 rows x 219 columns
- train/test 공통 feature 컬럼 일치
- train에만 target/residual 컬럼 포함
- NaN/inf 검증 통과
- `recent_velocity_2step` 재현 평균 3D error: 0.012941 m

### 해석

- feature table 생성은 정상적으로 완료됐다.
  - train/test 모두 10,000개 row로 원본 샘플 수와 일치한다.
  - train/test 공통 feature 컬럼이 일치하므로, 같은 모델 입력 파이프라인을 학습과 추론에 그대로 적용할 수 있다.
  - train에는 target/residual 컬럼이 있고 test에는 없으므로, 학습 전용 컬럼과 추론 입력 컬럼이 분리되어 있다.
- baseline 재현이 성공했다.
  - feature table의 `recent_velocity_2step_pred_*` 컬럼으로 다시 계산한 평균 3D error가 `0.012941 m`이다.
  - 이는 Full Baseline Evaluation의 `recent_velocity_2step` 결과와 일치한다.
  - 따라서 feature 생성 과정에서 시간축 순서, 좌표 순서, 마지막 관측점, +80ms target 해석이 틀어지지 않았다고 볼 수 있다.
- 현재 feature 설계는 다음 모델링 단계에 적합하다.
  - 원본 좌표, 마지막 좌표 기준 상대좌표, step displacement, 속도, 가속도, 방향 변화, baseline 예측값이 모두 포함되어 있다.
  - 단순히 target 좌표를 직접 예측하는 방식보다 `target_residual_recent_velocity_2step_*`를 예측하는 residual modeling을 우선 시도하는 것이 합리적이다.
  - 이유는 `recent_velocity_2step`이 이미 평균 1.3cm 수준의 강한 baseline이므로, 모델이 전체 위치를 새로 학습하기보다 baseline이 놓치는 작은 오차를 보정하는 편이 더 안정적일 가능성이 높기 때문이다.
- 과적합 위험은 있다.
  - train은 10,000개 샘플인데 feature는 219개 공통 입력 컬럼이다.
  - 샘플 수 대비 feature 수가 아주 크지는 않지만, 비선형 모델이나 트리 기반 모델에서는 random split 점수만 보고 판단하면 과적합을 놓칠 수 있다.
  - 따라서 다음 단계에서는 모델을 바로 학습하기보다 validation strategy를 먼저 만들어야 한다.
- 앞으로의 판단 기준:
  - 평균 3D error 기준으로는 `recent_velocity_2step`의 `0.012941 m`가 최소 기준점이다.
  - 다만 `damped_velocity`가 평균은 조금 나쁘지만 95%, 99%, max error는 더 낮았으므로, 평균 오차뿐 아니라 tail error도 함께 봐야 한다.
  - 대회 평가가 명중률 중심이라면 평균 오차를 아주 조금 줄이는 모델보다 큰 오차를 줄이는 모델이 더 유리할 수도 있다.
- 다음 단계에서는 target 컬럼을 제외한 공통 feature로 검증 전략을 만들고, baseline과 이후 ML 모델을 같은 split과 같은 지표로 비교해야 한다.

## 2026-05-22: Validation Strategy

### 실행

```bash
uv run python validation_strategy.py
```

주요 산출물:

- `artifacts/validation/split_assignments.csv`
- `artifacts/validation/split_assignments.parquet`
- `reports/validation/baseline_overall_summary.csv`
- `reports/validation/baseline_by_split.csv`
- `reports/validation/baseline_worst_fold_summary.csv`
- `reports/validation/split_diagnostics.csv`
- `reports/validation/summary.md`

### 결과

- 전체 기준 최고 baseline: `recent_velocity_2step` / mean error `0.012941 m`
- `recent_velocity_2step`: mean `0.012941`, p95 `0.044800`, p99 `0.093991`, hit@5cm `0.9571`
- `damped_velocity`: mean `0.013866`, p95 `0.043166`, p99 `0.088552`, hit@5cm `0.9609`
- random KFold에서 `recent_velocity_2step` fold mean range: `0.012534` ~ `0.013390`
- `recent_velocity_2step`의 worst mean split: `recent_speed_quantile` fold `4` / `0.019210 m`

### 해석

- random KFold는 fold별 평균 오차 범위가 좁으면 안정적인 기본 검증 기준으로 사용할 수 있다.
- 위치/속도 quantile split은 특정 구간에서 baseline이 약해지는지 확인하는 stress test 역할을 한다.
- target distance quantile split은 label 기반이므로 모델 선택용으로 쓰지 않고, 난이도별 진단 지표로만 사용한다.
- 이후 ML 모델은 random KFold 평균 성능을 기본으로 보되, quantile split의 worst fold와 hit-rate proxy도 함께 비교해야 한다.
- 평균 오차만 개선하고 tail error나 hit-rate가 나빠지는 모델은 대회 목표와 맞지 않을 수 있다.

## 2026-05-22: First ML Model

### 실행

```bash
uv run python train_first_ml_model.py
```

주요 산출물:

- `artifacts/models/first_ml_model/model.joblib`
- `artifacts/models/first_ml_model/model_metadata.json`
- `artifacts/models/first_ml_model/oof_predictions.csv`
- `reports/first_ml_model/cv_summary.csv`
- `reports/first_ml_model/fold_summary.csv`
- `reports/first_ml_model/baseline_comparison.csv`
- `reports/first_ml_model/stress_split_summary.csv`
- `reports/first_ml_model/top_errors.csv`
- `reports/first_ml_model/summary.md`

### 결과

- best target formulation: `target_residual_recent_velocity_2step`
- best alpha: `1000.0`
- best Ridge mean error: `0.013218 m`
- `recent_velocity_2step` mean error: `0.012941 m`
- `damped_velocity` mean error: `0.013866 m`
- best Ridge hit@5cm: `0.9655`
- recent speed stress worst fold: `4` / mean `0.020407 m`

### 해석

- Ridge는 평균 error 기준으로는 `recent_velocity_2step` baseline을 이기지 못했다.
  - best Ridge mean error는 `0.013218 m`이고, `recent_velocity_2step` baseline은 `0.012941 m`이다.
  - 즉 선형 모델이 baseline residual의 평균 오차를 안정적으로 줄이는 데는 실패했다.
  - 현재 단계에서 Ridge를 최종 예측 모델로 쓰는 것은 적절하지 않다.
- 다만 tail metric은 개선됐다.
  - best Ridge p95는 `0.040005 m`로, baseline p95 `0.044800 m`보다 낮다.
  - best Ridge p99는 `0.082917 m`로, baseline p99 `0.093991 m`보다 낮다.
  - hit@5cm도 `0.9655`로 baseline `0.9571`보다 높다.
  - 따라서 Ridge는 평균적으로는 약간 손해를 보지만 큰 오차를 줄이는 방향의 보정을 일부 학습했다.
- target formulation은 residual 방식이 가장 낫다.
  - best target은 `target_residual_recent_velocity_2step`이고 alpha는 `1000.0`이다.
  - 이는 이전 판단처럼 baseline 예측을 중심으로 residual을 보정하는 접근이 절대좌표 직접 예측보다 더 적합하다는 신호다.
- 속도가 빠른 구간은 여전히 어렵다.
  - recent speed quantile의 가장 빠른 fold에서 best Ridge mean error는 `0.020407 m`이다.
  - 같은 stress split에서 baseline도 어려웠으므로, 빠른 이동 샘플을 어떻게 처리할지가 이후 성능 개선의 핵심이다.
- 다음 판단:
  - Ridge는 최종 모델 후보라기보다 선형 기준선으로 기록한다.
  - 다음 단계의 tree-based model은 residual target을 중심으로 실험하고, 평균 error가 baseline을 이기는지와 tail/hit-rate 개선을 동시에 확인해야 한다.
  - 모델 선택 기준은 단순 mean error만이 아니라 `mean + p95/p99 + hit@5cm + recent_speed_quantile worst fold` 조합으로 본다.

## 2026-05-22: Tree-Based Models

### 실행

```bash
uv run python train_tree_models.py
```

주요 산출물:

- `artifacts/models/tree_models/model.joblib`
- `artifacts/models/tree_models/model_metadata.json`
- `artifacts/models/tree_models/oof_predictions.csv`
- `reports/tree_models/cv_summary.csv`
- `reports/tree_models/baseline_comparison.csv`
- `reports/tree_models/stress_split_summary.csv`
- `reports/tree_models/feature_importance.csv`
- `reports/tree_models/summary.md`

### 결과

- best tree model: `extratrees_residual_deeper`
- best target formulation: `target_residual_recent_velocity_2step`
- best tree mean error: `0.012382 m`
- `recent_velocity_2step` mean error: `0.012941 m`
- best Ridge mean error: `0.013218 m`
- best tree p95/p99: `0.039750` / `0.082177`
- best tree hit@5cm: `0.9654`
- recent speed stress worst fold: `4` / mean `0.019257 m`
- top feature importance: ax_s10, dx_s09, vx_s09, recent_accel_3d, min_cos_turn

### 해석

- ExtraTrees residual 모델은 평균 error 기준으로도 `recent_velocity_2step` baseline을 이겼다.
  - best tree mean error는 `0.012382 m`이고 baseline은 `0.012941 m`이다.
  - 절대 개선폭은 약 `0.000558 m`로 작지만, 10,000개 OOF 기준에서 baseline보다 낮은 첫 ML 모델이다.
  - 개선 샘플 수는 5,636개, 악화 샘플 수는 4,364개로 전체의 약 56.4%에서 baseline보다 좋아졌다.
- tail metric도 개선됐다.
  - best tree p95는 `0.039750 m`로 baseline p95 `0.044800 m`보다 낮다.
  - best tree p99는 `0.082177 m`로 baseline p99 `0.093991 m`보다 낮다.
  - hit@5cm는 `0.9654`로 baseline `0.9571`보다 높다.
  - 따라서 ExtraTrees는 평균과 tail을 동시에 개선한 현재까지 가장 좋은 단일 모델이다.
- residual target formulation이 계속 유리하다.
  - best tree model도 `target_residual_recent_velocity_2step`를 사용했다.
  - `target_delta_last` 기반 ExtraTrees는 mean error `0.014173 m`로 나빠졌다.
  - 이후 모델/앙상블도 baseline residual 보정 중심으로 설계하는 것이 맞다.
- 빠른 속도 구간은 여전히 가장 어렵지만 개선됐다.
  - recent speed quantile fold 4에서 best tree mean error는 `0.019257 m`이다.
  - baseline의 같은 stress split worst mean은 `0.019210 m`였으므로, 평균 기준으로는 거의 비슷하거나 약간 나쁘다.
  - 즉 전체 성능은 개선됐지만 빠른 속도 최상위 구간은 아직 별도 보정 여지가 있다.
- feature importance는 최근 가속도/최근 이동량/방향 변화가 중요하다는 신호를 준다.
  - 상위 feature는 `ax_s10`, `dx_s09`, `vx_s09`, `recent_accel_3d`, `min_cos_turn`이다.
  - 단순 가속도 외삽은 성능이 나빴지만, 가속도 관련 feature 자체는 residual 보정에 유용하다.
- 다음 판단:
  - `extratrees_residual_deeper`는 현재까지 최우선 모델 후보로 유지한다.
  - 다음 Ensemble/Postprocessing 단계에서는 `recent_velocity_2step`, `damped_velocity`, Ridge, ExtraTrees를 조합해 평균 개선과 tail 개선을 동시에 노린다.
  - 특히 빠른 속도 구간에서는 baseline과 tree의 선택적 blending 또는 속도 기반 후처리를 검토한다.

## 2026-05-22: Ensemble And Postprocessing

### 실행

```bash
uv run python ensemble_postprocess.py
```

주요 산출물:

- `artifacts/models/ensemble/oof_predictions.csv`
- `artifacts/models/ensemble/ensemble_metadata.json`
- `reports/ensemble/ensemble_summary.csv`
- `reports/ensemble/stress_split_summary.csv`
- `reports/ensemble/improvement_summary.csv`
- `reports/ensemble/top_errors.csv`
- `reports/ensemble/grid_search_results.csv`
- `reports/ensemble/summary.md`

### 결과

- best ensemble/postprocessing: `fast_shrink_tree_vs_baseline_0.5`
- best mean error: `0.012285 m`
- ExtraTrees mean error: `0.012382 m`
- recent velocity baseline mean error: `0.012941 m`
- best p95/p99: `0.040274` / `0.083241`
- best hit@5cm: `0.9644`
- worst recent speed stress fold: `4` / mean `0.018772 m`
- improvement vs tree: `1229` improved / `8771` worsened

### 해석

- best ensemble은 평균 error 기준으로 ExtraTrees보다 추가 개선됐다.
  - `fast_shrink_tree_vs_baseline_0.5` mean error는 `0.012285 m`이고 ExtraTrees는 `0.012382 m`이다.
  - 개선폭은 약 `0.000097 m`로 매우 작지만, 빠른 속도 구간에서 tree 예측을 baseline 쪽으로 절반 줄이는 규칙이 전체 평균에 도움이 됐다.
  - 이 규칙은 전체 샘플 중 `recent_speed_quantile == 4`인 2,000개에만 적용된다.
- 빠른 속도 구간에서는 목적한 대로 개선됐다.
  - best ensemble의 recent speed fold 4 mean error는 `0.018772 m`이다.
  - ExtraTrees의 같은 fold mean error는 `0.019257 m`였으므로, 빠른 속도 최상위 구간 보정에는 효과가 있다.
  - 전체 개선 샘플 1,229개가 모두 빠른 속도 구간에서 발생했고, 해당 구간의 개선률은 61.45%다.
- 하지만 tail metric은 ExtraTrees 단일 모델보다 약간 악화됐다.
  - best ensemble p95/p99는 `0.040274` / `0.083241`이고, ExtraTrees는 `0.039750` / `0.082177`이다.
  - hit@5cm도 best ensemble `0.9644`, ExtraTrees `0.9654`로 ExtraTrees가 더 낫다.
  - 즉 best ensemble은 mean error를 낮추는 대신 tail/hit-rate를 약간 희생한다.
- 최종 후보 선택은 평가 반경에 따라 달라질 수 있다.
  - 평균 3D error를 우선하면 `fast_shrink_tree_vs_baseline_0.5`가 현재 best다.
  - hit-rate 또는 tail 안정성을 더 우선하면 `extratrees_residual_deeper`가 더 낫다.
  - 대회가 명중률 중심이라고 했으므로, Submission Pipeline에서는 두 후보를 모두 생성하는 것이 합리적이다.
- 다음 판단:
  - 제출 후보 1: `extratrees_residual_deeper`
  - 제출 후보 2: `fast_shrink_tree_vs_baseline_0.5`
  - 다음 단계에서는 test feature에 두 규칙을 모두 적용해 별도 submission 파일을 만들고, 가능하면 둘 다 제출 비교 후보로 유지한다.

## 2026-05-22: Submission Pipeline

### 실행

```bash
uv run python make_submission.py
```

주요 산출물:

- `submissions/submission_recent_velocity_2step.csv`
- `submissions/submission_extratrees_residual_deeper.csv`
- `submissions/submission_fast_shrink_tree_vs_baseline_0.5.csv`
- `submissions/submission_final.csv`
- `reports/submission/submission_summary.csv`
- `reports/submission/prediction_shift_summary.csv`
- `reports/submission/summary.md`

### 결과

- final submission: `submission_final.csv`
- row count: `10000`
- fast speed rule 적용 test 샘플 수: `1633`
- 모든 제출 파일은 `data/sample_submission.csv`의 `id` 순서와 컬럼 순서를 유지한다.

### 해석

- `submission_final.csv`는 OOF mean error가 가장 낮았던 ensemble 규칙을 test에 적용한 파일이다.
- 명중률/tail 안정성을 더 우선하는 경우를 대비해 ExtraTrees 단일 모델 제출 파일도 함께 생성했다.
- fast speed rule은 train의 recent speed 상위 20% 기준 threshold를 test에 적용한 deterministic postprocessing이다.
- test에서는 fast speed rule이 1,633개 샘플에 적용됐다.
  - train에서는 상위 20% 기준이라 2,000개 샘플에 적용됐지만, test에서는 같은 threshold 기준으로 16.33%만 해당한다.
  - 이는 test의 recent speed 분포가 train보다 약간 낮거나 빠른 구간 비중이 작을 수 있음을 시사한다.
- prediction shift는 정상 범위로 보인다.
  - baseline과 ExtraTrees의 평균 예측 거리 차이는 약 `0.003879 m`다.
  - ExtraTrees와 final ensemble의 평균 거리 차이는 약 `0.000590 m`로, ensemble 후처리는 test 예측을 크게 흔들지 않는다.
  - 따라서 `submission_final.csv`는 ExtraTrees를 기반으로 빠른 속도 일부 샘플만 보수적으로 조정한 제출 파일로 해석할 수 있다.
- 제출 우선순위:
  - 1순위: `submission_final.csv`
  - 2순위: `submission_extratrees_residual_deeper.csv`
  - 3순위: `submission_recent_velocity_2step.csv`
- 다음 단계는 제출 후 리더보드 결과를 `results.md`에 기록하고, public score 기준으로 최종 후보를 선택하는 것이다.

## 2026-05-22: Public Leaderboard Result

### 제출

- 제출 파일: `submissions/submission_final.csv`
- Public score: `0.625`
- 평가 산식: `R-Hit@1cm`

```python
import numpy as np

def r_hit(pred, true):
    R_HIT = 0.01
    distance = np.linalg.norm(np.asarray(pred) - np.asarray(true), axis=-1)
    return np.mean(distance <= R_HIT)
```

### 기존 OOF 기준 비교

- `recent_velocity_2step` OOF hit@1cm: `0.5788`
- `extratrees_residual_deeper` OOF hit@1cm: `0.5975`
- `fast_shrink_tree_vs_baseline_0.5` OOF hit@1cm: `0.6050`
- 제출한 `submission_final.csv`의 public hit@1cm: `0.625`

### 해석

- 리더보드 평가는 평균 거리 오차가 아니라 `1cm 이내 적중률`이다.
- 기존 파이프라인은 `hit_rate_0.01m`을 계산하긴 했지만, 최종 모델 선택은 주로 `mean_error` 기준으로 했다.
- 따라서 현재 제출 파일은 R-Hit@1cm에 직접 최적화된 결과가 아니다.
- Public score `0.625`는 OOF hit@1cm `0.6050`보다 높으므로 test public subset에서는 OOF보다 약간 유리하게 나온 것으로 보인다.
- 최고 점수 `0.7`과의 차이는 평균 오차를 줄이는 것보다 `0.01m` 경계 근처 샘플을 안쪽으로 더 많이 밀어 넣는 전략이 필요하다는 뜻이다.

### 다음 판단

- 다음 실험부터는 primary metric을 `mean_error`가 아니라 `R-Hit@1cm`로 바꾼다.
- 기존 mean-error best ensemble 대신, OOF hit@1cm가 가장 높은 후보를 우선 선택한다.
- 후보별 `0.008m ~ 0.015m` 구간 샘플을 분석해 1cm 경계 근처에서 어떤 모델/후처리가 더 유리한지 확인한다.
- 후처리 grid search도 `mean_error` 최소가 아니라 `hit_rate_0.01m` 최대 기준으로 다시 수행한다.

## Results Logging Rule

- 각 task 스크립트를 실행한 뒤 `results.md`에 다음 내용을 반드시 누적한다.
  - 실행 명령
  - 생성된 산출물
  - 주요 수치 결과
  - 결과에 대한 해석
  - 다음 단계에서 사용할 판단 기준 또는 결정

## 2026-05-29: R-Hit@1cm Improvement Root-Cause Analysis

### 실행

```bash
uv run python rhit_analysis.py
```

주요 산출물:

- `reports/rhit_analysis/model_hit_summary.csv`
- `reports/rhit_analysis/speed_quantile_hit_summary.csv`
- `reports/rhit_analysis/boundary_samples.csv`
- `reports/rhit_analysis/boundary_feature_summary.csv`
- `reports/rhit_analysis/model_transition_summary.csv`
- `reports/rhit_analysis/summary.md`

### 결과

- OOF hit@1cm best: `fast_shrink_tree_vs_baseline_0.5` / `0.6050`
- OOF mean error best: `fast_shrink_tree_vs_baseline_0.5` / `0.012285 m`
- recent velocity baseline hit@1cm: `0.5788`
- ExtraTrees hit@1cm: `0.5975`
- current ensemble hit@1cm: `0.6050`
- current ensemble public score: `0.6250` / OOF 대비 `+0.0200`
- ensemble 기준 0.008m~0.015m 경계 샘플 수: `3005`
- recent speed quantile 4 hit@1cm best: `fast_shrink_tree_vs_baseline_0.5` / `0.3890`
- tree -> ensemble net hit gain: `75`

### 해석

- 현재 후보 중 OOF `R-Hit@1cm` 최고와 평균 error 최고는 모두 `fast_shrink_tree_vs_baseline_0.5`다.
- 단, ExtraTrees에서 ensemble로 넘어가며 1cm hit가 순증한 폭은 제한적이다.
  - tree hit를 miss로 바꾼 샘플: `40`
  - tree miss를 hit로 바꾼 샘플: `115`
  - 순증: `75`
- public score는 OOF보다 높게 나왔으므로, 현재 validation은 public subset에 대해 약간 보수적으로 보인다.
- 그러나 최고권 0.7까지 가려면 전체 평균을 조금 줄이는 정도로는 부족하고, 1cm 근처 near-miss를 hit로 바꾸는 후처리 탐색이 필요하다.
- 특히 speed quantile별 hit@1cm 순위와 boundary sample의 feature 분포를 사용해 다음 단계 ensemble grid를 `hit_rate_0.01m` 기준으로 다시 설계해야 한다.

### 다음 판단

- 다음 작업은 `9. Hit@1cm-Oriented Ensemble Search`다.
- 기존 ensemble grid를 mean error가 아니라 hit@1cm 기준으로 재정렬하고, speed-aware/disagreement-aware/boundary-aware rule을 추가 탐색한다.

## 2026-05-29: Hit@1cm-Oriented Ensemble Search

### 실행

```bash
uv run python rhit_ensemble_search.py
```

주요 산출물:

- `reports/rhit_ensemble/hit_grid_results.csv`
- `reports/rhit_ensemble/best_hit_summary.csv`
- `reports/rhit_ensemble/speed_aware_grid_results.csv`
- `reports/rhit_ensemble/disagreement_rule_results.csv`
- `reports/rhit_ensemble/boundary_rule_results.csv`
- `reports/rhit_ensemble/oracle_diagnostics.csv`
- `artifacts/models/rhit_ensemble/oof_predictions.csv`
- `artifacts/models/rhit_ensemble/ensemble_metadata.json`
- `reports/rhit_ensemble/summary.md`

### 결과

- best hit@1cm model: `speed_bin_best_tree_baseline_blend` / `0.6109`
- current ensemble hit@1cm: `0.6050`
- best 대비 current improvement: `+0.0059`
- best mean error: `0.012281 m`
- fast-speed best model: `fixed_tree_0.33_baseline_recent_velocity_2step_0.67` / overall hit `0.5979`
- boundary best net gain candidate: `speed_bin_best_tree_baseline_blend` / net `62`
- source oracle hit@1cm upper bound: `0.6816`

### 해석

- 이번 단계부터 후보 선택 기준은 `mean_error`가 아니라 `hit_rate_0.01m`이다.
- source oracle 상한은 현재 예측 후보 조합만으로도 더 높은 hit 가능성이 있음을 보여주지만, label 기반 선택이므로 제출 후보로 쓰지 않는다.
- best rule은 metadata로 저장했으므로 다음 submission 단계에서 test feature와 source prediction을 사용해 재현할 수 있다.
- 다음 단계는 `10. Hit@1cm-Focused Model Training`이며, ensemble으로 해결되지 않는 miss를 줄이기 위해 모델 자체를 hit 기준으로 재탐색한다.

## 2026-05-29: Hit@1cm-Focused Model Training

### 실행

```bash
uv run python train_rhit_tree_models.py
```

주요 산출물:

- `reports/rhit_tree_models/cv_summary.csv`
- `reports/rhit_tree_models/hit_summary.csv`
- `reports/rhit_tree_models/stress_split_summary.csv`
- `reports/rhit_tree_models/residual_shrink_summary.csv`
- `reports/rhit_tree_models/feature_importance.csv`
- `artifacts/models/rhit_tree_models/model.joblib`
- `artifacts/models/rhit_tree_models/model_metadata.json`
- `artifacts/models/rhit_tree_models/oof_predictions.csv`

### 결과

- best candidate: `extratrees_residual_none_leaf3_speed_bin_shrink` / `speed_bin_shrink`
- best hit@1cm: `0.6127`
- best mean error: `0.012214 m`
- best raw model: `extratrees_residual_none_leaf3` / hit `0.6031`
- 9번 best ensemble hit@1cm: `0.6109`
- best - 9번 ensemble: `+0.0018`
- best fast speed fold hit@1cm: `0.3885`

### 해석

- 이번 단계는 모델 자체를 `R-Hit@1cm` 기준으로 다시 선택했다.
- raw 모델과 residual shrink 후보를 분리해 봤기 때문에, 단일 모델 개선과 후처리 개선을 구분할 수 있다.
- best 후보는 9번 ensemble보다 OOF hit@1cm가 `+0.0018` 높으므로, 11번 submission 후보에서 `submission_rhit_tree_best.csv`로 생성할 가치가 있다.
- 다만 fast speed fold hit@1cm는 `0.3885`로 9번 speed-bin ensemble의 fast bin `0.4020`보다 낮다.
- 따라서 제출 후보는 `rhit_tree_best` 단독뿐 아니라 9번 `speed_bin_best_tree_baseline_blend`도 함께 유지해야 한다.

## 2026-05-29: Hit@1cm Submission Candidates

### 실행

```bash
uv run python make_rhit_submissions.py
```

주요 산출물:

- `submissions/submission_rhit_best.csv`
- `submissions/submission_rhit_tree_best.csv`
- `submissions/submission_rhit_speed_aware.csv`
- `submissions/submission_extratrees_residual_deeper.csv`
- `submissions/submission_recent_velocity_2step.csv`
- `reports/submission_rhit/submission_summary.csv`
- `reports/submission_rhit/prediction_shift_summary.csv`
- `reports/submission_rhit/speed_bin_summary.csv`
- `reports/submission_rhit/summary.md`

### 결과

- OOF 기준 1순위 제출 파일: `submission_rhit_best.csv`
- 1순위 OOF hit@1cm: `0.6127`
- speed-aware 후보: `submission_rhit_speed_aware.csv` / OOF `0.6109`
- 모든 제출 파일은 `data/sample_submission.csv`와 동일한 `id` 순서 및 `id,x,y,z` 컬럼을 유지한다.

### 해석

- `submission_rhit_best.csv`는 10번 best tree speed-bin shrink 후보이므로 OOF 기준 최우선 제출 대상이다.
- `submission_rhit_speed_aware.csv`는 9번 best speed-bin ensemble 후보이고, fast speed bin 성능이 상대적으로 좋아 보조 제출 후보로 유지한다.
- 다음 단계는 실제 public score를 `reports/leaderboard/submission_scores.csv`와 `results.md`에 누적하는 것이다.

### Test Speed Bin Counts

| recent_speed_bin | count |
| ---------------- | ----- |
| 0                | 2089  |
| 1                | 2206  |
| 2                | 2218  |
| 3                | 1854  |
| 4                | 1633  |

## 2026-05-29: Leaderboard Feedback (Task 12)

### 실행

- 신규 후보 2개를 public 리더보드에 제출하고 점수를 기록했다.
- 산출물: `reports/leaderboard/submission_scores.csv`, `reports/leaderboard/score_analysis.md`

주요 산출물:

- `reports/leaderboard/submission_scores.csv`
- `reports/leaderboard/score_analysis.md`

### 결과

| submission | task | OOF hit@1cm | public | OOF Δ | public Δ | 전이율 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `submission_final.csv` (fast_shrink) | 7 | 0.6050 | 0.6250 | — | — | — |
| `submission_rhit_speed_aware.csv` | 9 | 0.6109 | 0.6278 | +0.0059 | +0.0028 | 47% |
| `submission_rhit_best.csv` | 10 | 0.6127 | 0.6302 | +0.0077 | +0.0052 | 68% |

- 새 public best: `submission_rhit_best.csv` = `0.6302` (기존 `0.6250` 대비 +0.0052).
- 두 신규 후보 모두 기존 public 0.6250을 넘겼고, OOF 순위가 public에서도 유지됐다.

### 해석 (과적합 가설 검증)

- 과적합 가설은 **부분적으로 확인**됐다. OOF 개선폭의 약 30~50%가 public에서 증발했다.
  - speed_aware 전이율 47%, best 전이율 68%.
  - 원인은 speed-bin weight/shrink를 보고용 OOF와 같은 데이터에서 hit@1cm 최대로 선택한 선택 과적합이다.
- 그러나 **순수 과적합은 아니다.** 두 후보 모두 구버전을 넘겼고 OOF↔public 순위가 일치했다. 재설계는 실제 일반화 이득을 만들었다.
- "예측을 새로 만든" best(Task 10, 전이율 68%)가 "기존 예측을 고른" speed_aware(Task 9, 전이율 47%)보다 잘 전이됐다. 선택 자유도가 높을수록 과적합이 크다.
- public이 OOF보다 일관되게 +0.017~0.020 높으므로, OOF 절대값이 아니라 OOF Δ를 약 0.5배 할인해 상대 비교 용도로만 사용한다.

### 다음 판단

- 미세 후보 차이는 노이즈 영역(~0.002)이므로, 기존 5개 소스의 선택/앙상블 미세 튜닝은 사실상 소진됐다 (source oracle 상한 0.6816).
- `0.65+` 돌파는 새 feature 또는 더 강한 base 모델, 특히 fast-speed 구간(hit@1cm ≈ 0.39)을 직접 겨냥한 개선에서 와야 한다.
- 신규 후보 제출 시 OOF Δ를 0.5배 할인해 기대 public을 추정한 뒤 우선순위를 정한다.
