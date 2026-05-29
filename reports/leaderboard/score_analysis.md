# Leaderboard Feedback Analysis

- 분석 일자: 2026-05-29
- 평가 산식: `R-Hit@1cm` (3D Euclidean distance `d <= 0.01m` 적중률, 높을수록 좋음)
- 목적: Task 9/10 후보의 OOF 개선이 public으로 실제 전이되는지(과적합 여부) 검증

## 제출별 OOF vs Public

| submission | task | OOF hit@1cm | public | OOF Δ(vs 구버전) | public Δ(vs 구버전) | gain 전이율 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `submission_final.csv` (fast_shrink) | 7 | 0.6050 | 0.6250 | — | — | — |
| `submission_rhit_speed_aware.csv` | 9 | 0.6109 | 0.6278 | +0.0059 | +0.0028 | 47% |
| `submission_rhit_best.csv` | 10 | 0.6127 | 0.6302 | +0.0077 | +0.0052 | 68% |

기준선(`baseline`)은 public이 검증된 구버전 `submission_final.csv`(public 0.6250)로 둔다.

## 핵심 분석

### 1. gain 전이율 — 과적합의 직접 지표

OOF에서 주장한 개선폭 중 public에서 실제로 실현된 비율:

- speed_aware: `0.0028 / 0.0059 = 47%`
- best: `0.0052 / 0.0077 = 68%`

OOF 개선폭의 약 30~50%가 public에서 증발했다. 이는 speed-bin weight/shrink를
보고용 OOF와 동일한 데이터에서 hit@1cm 최대로 선택한 데서 오는 **선택 과적합**과 일치한다.
따라서 향후 OOF Δ는 약 0.5배로 할인해 해석해야 한다.

### 2. 그러나 순수 과적합은 아니다

- 두 신규 파일 모두 구버전 public 0.6250을 넘겼다 (0.6302, 0.6278).
- OOF 순위(best > speed_aware)가 public에서도 유지됐다 (0.6302 > 0.6278).

hit@1cm 중심 재설계는 부분적으로 과장됐지만 실제 일반화 이득을 만들었다.

### 3. 선택 자유도와 전이율의 관계

- `speed_aware`(Task 9): 기존 OOF 예측을 bin별로 재가중만 한 순수 선택 → 전이율 47%.
- `rhit_best`(Task 10): base 모델 자체 교체(extratrees leaf3 deeper) + 가벼운 shrink → 전이율 68%.

"예측을 새로 만든" 개선이 "기존 예측을 고른" 개선보다 잘 전이됐다.
선택 자유도가 높을수록 과적합이 크다는 이론과 일치한다.

### 4. OOF 절대수준은 비관적

`public - OOF`: 구버전 +0.0200, speed_aware +0.0169, best +0.0175.
public이 OOF보다 일관되게 약 +0.017~0.020 높다. public subset 분포가 더 쉬운 것으로 보인다.
즉 OOF 절대값을 목표 점수로 읽으면 안 되고, OOF Δ를 할인해 상대 비교 용도로만 사용한다.

## 결론과 다음 판단

- 현재 public best는 `submission_rhit_best.csv` = `0.6302`이며, OOF 1순위가 public 1순위와 일치한다.
- 미세 후보 차이(OOF 0.6109 vs 0.6127, public 0.6278 vs 0.6302)는 노이즈 영역(~0.002, 0.5σ 미만)이다.
- source oracle 상한이 `0.6816`이고 public이 OOF보다 높은 점을 감안하면, 기존 5개 소스의 선택/앙상블 미세 튜닝으로 짜낼 여지는 거의 소진됐다.
- `0.65+` 돌파는 미세 후처리가 아니라 **새 feature 또는 더 강한 base 모델**, 특히 fast-speed 구간(hit@1cm ≈ 0.39)을 직접 겨냥한 개선에서 와야 한다.
- 모델 선택 기준: public이 검증된 후보를 우선 유지하되, 신규 후보는 OOF Δ를 0.5배 할인해 기대 public을 추정한 뒤 제출 우선순위를 정한다.
