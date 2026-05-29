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

## 2026-05-29: New Signal — Along-track Deceleration Correction

### 목적

기존 weight/shrink/ranking 튜닝에 매몰되지 않고 **새로운 성능 향상 원천(new signal)** 을 찾는다.
OOF 향상보다 public/private 일반화 가능성을 우선 평가한다.

### 실행

```bash
uv run python explore_new_signal.py          # base predictor 신호 스캔
uv run python explore_residual_frame.py      # motion-aligned frame residual 분해
uv run python explore_decel_correction.py    # 전역 속도비례 보정 (실패)
uv run python explore_persample_accel.py     # per-sample 가속 신호
uv run python explore_accel_gain_curve.py    # gain-hit 곡선 + fold 일반화
uv run python explore_accel_orthogonality.py # 트리와 직교성
uv run python explore_accel_robustness.py    # 가중/게인 robustness + speed bin
uv run python explore_accel_on_rhit.py       # 현재 best 후보에 적용
uv run python make_accel_submissions.py      # 제출 후보 생성
```

주요 산출물:

- `reports/new_signal/base_predictor_scan.csv`
- `reports/new_signal/residual_frame_by_speed.csv`
- `reports/new_signal/accel_submission_summary.csv`
- `reports/new_signal/submission_summary.md`
- `submissions/submission_accel_corrected.csv`
- `submissions/submission_accel_blend_tree.csv`
- `submissions/submission_accel_blend_rhitbest.csv`

### 결과

1. 손으로 만든 base 외삽은 포화 — `recent_velocity_2step`이 모든 LS 곡선/turn-aware/점 추가 후보를 압도(hit@1cm 0.5788). 40ms 해상도 노이즈 때문에 점·곡률을 더하면 분산만 증폭.
2. residual을 진행방향 frame으로 분해하니 **along-track 성분에 속도 비례 음의 편향(overshoot)**: slow bin −0.0001m → fast bin −0.0055m. cross/vert 편향은 0.
3. 전역 평균 보정은 hit@1cm를 **악화**(Δ−0.034, t=−5.4). hit@1cm는 평균이 아니라 0 근처 밀집도에 좌우되는데 평균은 overshoot 꼬리에 끌려가기 때문. (MSE 목적이 hit를 잘못 최적화하는 현상의 재확인)
4. **per-sample along-track 가속도 보정이 새 신호**: `pred = base + g·a_along·along_dir`, 물리 게인 g=0.5·T²≈0.0032.
   - gain–hit 곡선이 매끈한 단봉, 봉우리 ~0.002~0.0035에서 hit 0.61.
   - 고정 물리 게인에서 5개 fold 전부 개선 (튜닝 0, 결정론적).
   - accel_corrected 단독 hit@1cm = **0.6105** (base 0.5788, ExtraTrees 0.5975 초과).
5. **트리와 직교**: `0.5·tree + 0.5·accel_corrected` = **0.6205~0.6248**, 트리와 accel 둘 다 초과. per-fold Δ=+0.0230, **t=21.0**, 전 fold 개선.
6. **약점 구간(fast bin 4) 치료**: tree 0.3515(base 0.3855보다 나빴음) → blend 0.4145 (+6.3%p). 빠른 모기 감속이라는 물리와 정합.
7. robustness: 블렌드 가중 0.2~0.6 평탄(0.620~0.623), 게인 0.002~0.004 평탄(0.620~0.626). knife-edge 아님 → 과적합 아님.
8. 현재 best 후보 결합(OOF):
   - `0.5·legacy_tree + 0.5·accel_corrected` = 0.6248 (가장 직교/깨끗)
   - `0.5·rhit_best + 0.5·accel_corrected` = 0.6273 (최고 OOF)
   - rhit_best에 보정 직접 더하기는 악화(−0.0065): speed_bin_shrink가 이미 부분 처리해 이중 계산.

### 해석 (일반화 우선 평가)

- 이 신호는 **물리 상수 기반 결정론적 보정**이라 게인을 OOF로 최적화하지 않았다. 따라서 앞서 측정한 튜닝물의 public 전이율(~0.5배)이 아니라 거의 100%에 가까운 전이를 기대한다.
- 일반화 근거: (a) 게인 물리 앵커, (b) 가중·게인 모두 넓은 평탄대, (c) 5개 fold 전부 개선 t=21, (d) 물리 메커니즘(감속) 존재, (e) 트리와 직교, (f) test 보정 크기(평균 5.0mm)가 train 편향 스케일과 일치.
- `submission_accel_corrected.csv`(학습 파라미터 0)는 신호 전이율을 직접 측정하는 control이다.

### 다음 판단

- public 검증이 최종 일반화 판정이다. 제출 우선순위:
  1. `submission_accel_blend_rhitbest.csv` (OOF 0.6273) — 최고 OOF
  2. `submission_accel_blend_tree.csv` (OOF 0.6248) — 가장 직교/해석 명확
  3. `submission_accel_corrected.csv` (OOF 0.6049) — 순수 신호 전이율 control
- 기존 public best 0.6302와 비교해 blend 후보가 넘으면 새 신호가 일반화됨이 확정된다.
- 추가 방향: accel_corrected를 새 base로 삼아 residual 모델 재학습(현재는 post-hoc 블렌드), cross/vert 잔차 전용 모델.

## 2026-05-29: New Signal — Public Validation Result

### 제출 결과

| submission | OOF hit@1cm | public | OOF→public 갭 | vs 기존 best(0.6302) |
| --- | ---: | ---: | ---: | ---: |
| `submission_accel_blend_rhitbest.csv` | 0.6273 | **0.6426** | +0.0153 | +0.0124 |
| `submission_accel_blend_tree.csv` | 0.6248 | **0.6426** | +0.0178 | +0.0124 |
| `submission_accel_corrected.csv` (0 params) | 0.6049 | 0.6298 | +0.0249 | −0.0004 |

### 해석

- **새 public best = 0.6426** (기존 0.6302 대비 +0.0124). along-track 감속 신호가 public에서 검증됐다.
- **전이율이 결정적으로 높다.** baseline(public 0.625) 대비:
  - blend 후보: OOF Δ +0.0198~0.0223 → public Δ +0.0176, **전이율 79~89%**.
  - 이전 튜닝물(rhit_best 68%, speed_aware 47%)보다 월등. "결정론적 물리 보정은 거의 그대로 전이된다"는 가설이 실측으로 확정됐다.
- **파라미터 0개 보정(0.6298)이 전체 튜닝 파이프라인(rhit_best 0.6302)과 동률.** 병목은 모델 복잡도가 아니라 신호였다. 기존 9~10번의 미세 튜닝은 사실상 이 물리 신호 하나로 대체 가능했다.
- 두 blend가 public에서 **동률(0.6426)** — OOF 차이(0.6273 vs 0.6248)는 노이즈였다. 미세 OOF 차이를 좇지 말라는 교훈 재확인.

### 다음 방향

1. **accel_corrected를 새 base로 residual 모델 재학습** (현재는 post-hoc 0.5 블렌드). 트리가 along 보정 후 남은 cross/vert 잔차에 집중 → blend보다 더 깔끔한 통합 가능.
2. **cross-track / vertical 직교 신호 탐색.** along-track에서 큰 신호를 찾았으니, 선회(turn-rate)·수직(상승/하강) 성분에 유사한 per-sample 신호가 있는지 진단. 있으면 또 하나의 직교 이득.
3. 미세 가중/게인 튜닝은 금지 (전이 안 됨, 노이즈). 새 물리 신호 위주로만 진행.

## 2026-05-29: New Signal — 추가 탐색과 수렴 근거

새 public best(0.6426) 확보 후, 다른 new signal 원천이 더 있는지 탐색했다.

### 실행

```bash
uv run python explore_frame_accel.py            # cross/vert 축 가속 신호
uv run python explore_retrain_on_accel_base.py  # along-corrected를 새 base로 재학습 + HistGBM
```

### 결과 (모두 5-fold OOF)

1. **cross-track / vertical 가속 신호 없음.**
   - cross: gain–hit 곡선이 g=0에서 봉우리, 물리 게인은 악화(Δ−0.040, 전 fold 악화).
   - vert: 거의 평탄(0.6071 vs 0.6049), 물리 게인 부호 반대.
   - 3축 동시 물리 보정 = 0.5338 (along 단독 0.6049보다 크게 악화).
   - 물리 해석: 감속(drag)은 매끈·지속적이라 예측 가능하지만, 선회는 불규칙/자발적이라 80ms 동안 지속되지 않아 신호가 안 된다.
2. **재학습 통합 / 더 강한 학습기도 블렌드를 못 넘음.**
   - ExtraTrees new base + a_along feature = 0.6110 (old base tree 0.5974 대비 +0.0136).
   - HistGradientBoosting = 0.5847 (오히려 낮음).
   - 현재 블렌드 0.6273 미달. full ML 잔차(MSE 최적)가 hit@1cm에 overshoot하기 때문. 블렌드의 0.5 가중이 잔차를 절반 shrink하는 효과로 hit에 유리.

### 해석 (탐색 수렴)

- along-track 감속이 이 문제의 **주요 미착취 물리 신호였고, 이제 발견·public 검증(0.6426) 완료**.
- 동일 방법론으로 cross/vert/강학습기/재학습을 점검했으나 **유의한 추가 이득 없음**.
- 남은 개선은 shrink/weight 미세 튜닝 영역인데, 이는 전이가 안 되고(앞서 47~68%) goal이 금지한 방향이다.
- 따라서 현재 feature/source 집합에서는 탐색이 수렴했다고 판단한다. 추가 도약은 새 데이터 표현(예: 궤적 형태 매칭, 외부 물리 모델)이나 private 안정성 검증 쪽에서 와야 한다.

### 현재 권장 최종 후보

- `submission_accel_blend_rhitbest.csv` = public **0.6426** (최고, 검증됨).
- 동률인 `submission_accel_blend_tree.csv`(0.6426)는 더 단순/직교적이라 private shake-up 위험이 낮을 수 있어 보조 보존.

## 2026-05-29: New Signal — Trajectory kNN (직교성 검증, 음성)

### 목적

남은 유일한 직교 신호 후보로 궤적 kNN을 검증한다: 정규화(회전·위치 불변) 운동 특징
공간에서 유사 궤적의 실제 +80ms 잔차를 비모수적으로 평균해 예측.

### 실행

```bash
uv run python explore_traj_knn.py
```

설계: residual=target-base를 각 샘플 고유 frame(along/cross/vert) 스칼라로 분해→
이웃 평균→query frame 재구성. 누수 차단(이웃은 다른 fold에서만, 스케일러도 train fold 적합).

### 결과 (5-fold OOF)

- kNN k-sweep robust: k=25~400 모두 base 초과, 전 fold 개선. peak k=100 = **0.6082**.
- 그러나 직교성 없음:
  - kNN 단독 0.6082 ≈ accel_corrected 0.6049 (같은 신호 재현).
  - (kNN+accel+tree)/3 = 0.6240 < 기존 best(tree+accel) 0.6248.
  - accel + kNN_post-residual(k=100/200) = 0.6177/0.6186 < 0.6248.
  - 0.5*(accel+kNN_post)+0.5*tree = 0.6186 < 0.6248.

### 해석

- 궤적 kNN은 **새 직교 신호가 아니다.** 정규화 frame에서 유사 운동 이웃을 평균하면
  결국 along-track 감속 관계를 비모수적으로 재발견할 뿐이다(kNN≈accel_corrected).
- post-physics 잔차(cross/vert/비선형)는 kNN보다 ExtraTrees가 더 잘 잡는다.
- 따라서 현재 표현(운동 특징 + frame 잔차)에서 along-track 물리 외에 추가로 짜낼
  독립 신호는 보이지 않는다.

### 종합 결론 (탐색 수렴)

- **발견·검증된 새 신호: along-track 감속 보정** → public 0.6302 → **0.6426** (+0.0124), 전이율 79~89%.
- 점검 후 소진 확인: cross/vert 가속(음성), 강학습기 HistGBM(음성), 재학습 통합(블렌드 미달), 궤적 kNN(직교 아님).
- 남은 개선은 shrink/weight 미세 튜닝(전이 안 됨, goal 금지)뿐. 현재 source/표현 집합에서 탐색은 수렴했다.
- 추가 도약은 본질적으로 다른 데이터/표현(예: 외부 물리 동역학 모델, 더 긴 관측 horizon)이나
  private 안정성 확보 쪽에서만 가능할 것으로 판단한다.
- 최종 권장 제출: `submission_accel_blend_rhitbest.csv` (public 0.6426).

---

## New Signal — Latency(time-scale) 후보 직교성 검증 + Frenet 후보 발견 (외부 코드 PB 0.6822 분석 후속)

- 작업 일자: 2026-05-29
- 데이터: artifacts/features/{train,test}_features.parquet (10000행), split_assignments.parquet(random_kfold), tree_models/oof_predictions.csv
- 목적: 공유 노트북 "PB_0.6822 코드공유.ipynb"(public 0.6822) 분석 결과, 내가 안 본 직교 축인
  **latency(time-scale) 후보**의 신호 유무를 accel 신호와 동일 잣대로 검증. (goal ②단계)
- 처리: 상대 노트북 make_candidates를 그대로 이식(explore_latency_candidates.py).
  후보 = p0 + d1c·(v_scale·ts)·d1 + par·(a_scale·ts²)·acc_par + perp·(...)·acc_perp,
  horizon=2(v_scale=a_scale=1). acc=d1−d2, tangent=d1/|d1|.

### 결과 (5-fold OOF, hit@1cm)

- 단일 후보: base(p0+2d1)=0.5788, accel_corrected(내 새 base)=0.6049, **frenet_best(par0.96,perp-0.08)=0.6296**, tree=0.5975.
- (1) time_scale sweep(frenet_best, ts 0.80~1.20): **peak가 정확히 ts=1.00(0.6296), 양쪽 매끈한 급강하.**
  → 전역(deterministic) latency 보정은 신호 없음(음성).
- (2) 전 fold 일관성: frenet_best가 5개 fold 모두에서 base·accel_corrected를 상회(robust).
- (3) per-sample 오라클 headroom(선택 상한):
  - base+accel = 0.6402
  - base+accel+latency(5종 ts) = **0.6901 (+0.0499)**
  - +turn(2종) = 0.7001, +tree = 0.7163
  → per-sample로는 latency 후보가 **큰 직교 선택 여지**를 만든다.
- 직교성 빠른체크(selector 없이 평균/블렌드): latency 평균 0.6296, 0.5·accel+0.5·frenet 0.6201,
  0.5·frenet+0.5·tree 0.6224(<0.6296). → 단순 평균/블렌드로는 headroom 회수 불가, **per-sample 선택 필요.**

### 해석

- **latency는 "전역 보정 신호"로는 음성, "per-sample 선택 신호"로는 강한 양성.** 노트북이 selector로
  0.63→0.68을 만든 핵심이 여기(오라클 0.69~0.72) 있다. 단순 결정론 보정/블렌드로는 회수 안 됨.
- **부수 발견(즉시 가치): frenet_best 단일 후보 0.6296이 내 기존 결정론·블렌드 best(0.6273)를 능가.**
  내 accel 보정(GAIN=0.5T²=0.0032)이 along 감속을 과소보정했고, frenet의 ~1×acc_par 보정이 더 정확.
  tree와 블렌드하면 오히려 하락(frenet_best가 단독으로 dominant). 결정론이라 전이율 높을 것으로 기대.

### 후속 작업

- 제출 후보 생성: submission_frenet_best.csv(par0.96/perp-0.08), submission_frenet_par100.csv(par1.0/perp0).
  → public 검증 필요(예상: accel 전이율 79~89% 적용 시 0.65 내외).
- goal ① boundary-weighting 검증으로 진행. ②의 오라클 headroom(+0.05)이 ③(정규화 selector)을 강하게 정당화.

---

## New Signal — Boundary-weighting + frenet base capped-residual 통합 (goal ①)

- 작업 일자: 2026-05-29
- 데이터: train/test_features.parquet, split_assignments(random_kfold). 학습기: ExtraTrees(기존 config 동일).
- 목적: 노트북(PB 0.6822)의 두 핵심 기법 검증 — (a) 1cm boundary-weighting, (b) 강한 물리 base 위
  Frenet local-frame **capped tiny residual** 통합. (goal ①)
- 처리: base=frenet_best(0.6296). residual=cap(target−base, 0.006)를 local frame(t,n,b) 스칼라로 변환,
  ExtraTrees가 학습→재구성·cap→base+corr. weight 스킴: boundary[0.007,0.017]=1.0, easy=0.20, far=0.04.
  누수 없는 5-fold OOF. (explore_boundary_weighting.py)

### 결과 (5-fold OOF, hit@1cm)

- base frenet_best = 0.6296. (boundary band 비율 0.369 / easy 0.462 / far 0.169)
- **frenet_best + capped local-frame residual tree:**
  - uniform weight = **0.6427** (전 fold > base)
  - boundary weight = **0.6442** (전 fold > base) — **역대 최고 OOF**
- 대조(base=recent_velocity_2step): uniform 0.6200 → boundary 0.6203.

### 해석 (둘 다 양성)

- **boundary-weighting 양성**: frenet base +0.0015, recent base +0.0003. 작지만 두 base 모두 일관 개선.
  메트릭(1cm 경계)에 직접 정렬되는 저비용 기법으로 확인.
- **더 중요한 발견**: 앞서 frenet_best를 tree와 단순 블렌드하면 하락(0.6279<0.6296)했으나,
  **capped local-frame 잔차로 통합하면 0.6296→0.6442로 상승.** "강한 물리 base + tiny capped Frenet
  correction"(노트북 원리)이 단순 좌표 평균보다 본질적으로 우월. cap=0.006로 보정 크기 평균 1.3mm(p95 3.3mm),
  결정론 base가 지배 → 전이 리스크 낮음.

### 후속 작업

- 제출 후보: submission_frenet_resid_boundary.csv (OOF 0.6442). public 검증 필요.
- ②·① 모두 양성 → goal ③ 소규모 정규화 selector 진행. ②의 오라클 headroom(base+accel+latency=0.69,
  +turn 0.70, +tree 0.72)이 per-sample 후보 선택의 큰 여지를 보장.

---

## New Signal — 소규모 정규화 candidate selector (goal ③)

- 작업 일자: 2026-05-29
- 데이터: train/test_features.parquet, split_assignments. 학습기: 얕은 HistGradientBoosting(max_depth=3, l2=1.0).
- 목적: ②의 오라클 headroom(결정론 8후보 0.6852, +tree 0.7038)을 per-sample 선택으로 회수.
  과적합 방어: 출력=후보 convex combination(자유 회귀 금지), rotation-invariant feature, boundary-weight,
  얕은 학습기, frenet prior. (explore_selector.py / make_selector_submission.py)
- 후보군: base, frenet_best/par100/par090, lat_092, lat_108, turn_neg, turn_pos (+tree 변형).

### 결과 (5-fold OOF, hit@1cm)

- 오라클: 결정론 8후보 0.6852, +tree 0.7038.
- **soft(가중평균)**: tau 0.002~0.008에서 0.6297~0.6352 — frenet+resid(0.6442)에 미달.
  → hit@1cm은 후보 평균이 1cm 공을 벗어나게 해 불리. 메트릭은 commit을 선호.
- **argmax(per-sample 단일 후보 선택)**: 결정론 **0.6443**, +tree **0.6464** — 전 fold 일관, 역대 최고 OOF.
- 선택 분포(test): turn_neg 2365, lat_092 1993, lat_108 1276, base 1436 … → latency/turn 후보가
  실제로 대량 선택됨. ②의 직교 신호가 per-sample로 회수됨을 확증.

### 해석 (양성이나 수확 체감)

- selector는 latency/turn의 per-sample 신호를 실제로 회수(argmax 0.6443~0.6464 > frenet_best 0.6296).
- 그러나 경량 sklearn selector는 오라클(0.70)의 ~23%만 회수, ①(frenet+resid 0.6442)을 겨우 +0.002 상회.
- **0.68(노트북)에 도달하려면 경량 selector로는 부족.** 노트북은 attn-GRU + pairwise rank loss + distillation
  + 물리 증강 + seed ensemble로 오라클 회수율을 크게 끌어올린다. 그 본체가 0.65→0.68의 핵심.

### 종합 (외부 코드 PB 0.6822 차용 결과)

- 차용으로 얻은 결정론/경량 개선: 기존 best 블렌드 OOF 0.6273 → **frenet+resid 0.6442 / selector argmax 0.6464** (+0.017~0.019).
- 제출 후보(OOF): submission_frenet_best.csv(0.6296, 결정론 floor), submission_frenet_resid_boundary.csv(0.6442),
  submission_selector_argmax.csv(0.6443), submission_selector_argmax_tree.csv(0.6464). → public 검증 대기.
- 추가 도약(→0.68)은 본질적으로 노트북의 deep selector+regularization+ensemble 전체 이식이 필요(torch 환경·대공수).
