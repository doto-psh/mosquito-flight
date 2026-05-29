"""새로운 base predictor 신호 탐색 진단 스크립트.

목적:
- 현재 파이프라인의 base는 `recent_velocity_2step`(마지막 1-step 외삽)이다.
- 11개 관측점 전체를 활용하는 결정론적 외삽(최소제곱 직선/곡선, turn-aware)이
  hit@1cm 기준으로 더 나은 base 신호인지 확인한다.
- 결정론적 예측기는 라벨에 파라미터를 적합하지 않으므로, full-train 평가가
  그대로 정직한 일반화 추정치다. (튜닝 자유도 0)

평가 지표: R-Hit@1cm (d<=0.01m 적중률) 우선, mean error 보조.
속도 구간(recent_speed_quantile)별로도 본다 — fast 구간이 현재 최대 약점이다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# 시간축: -400ms ~ 0ms, 40ms 간격 (초 단위). target은 +80ms.
TIMES = np.arange(-0.40, 0.0001, 0.04)  # 길이 11, 마지막=0.0
T_TARGET = 0.08
DT = 0.04


def load_coords(feature_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """feature parquet에서 (N,11,3) 좌표, (N,3) target, (N,) recent_speed를 복원한다."""
    df = pd.read_parquet(feature_path)
    coords = np.stack(
        [
            np.stack([df[f"{axis}_t{t:02d}"].to_numpy(dtype=float) for t in range(11)], axis=1)
            for axis in ["x", "y", "z"]
        ],
        axis=2,
    )  # (N, 11, 3)
    target = df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    recent_speed = df["recent_speed_3d"].to_numpy(dtype=float)
    return coords, target, recent_speed


def polyfit_extrapolate(coords: np.ndarray, degree: int, last_k: int) -> np.ndarray:
    """마지막 last_k개 점에 axis별 degree차 다항식을 최소제곱 적합하고 +80ms를 외삽한다.

    벡터화를 위해 정규방정식을 직접 푼다. 시간 원점은 마지막 관측점(t=0).
    """
    t = TIMES[-last_k:]  # (k,)
    # 디자인 행렬 (k, degree+1): [1, t, t^2, ...]
    powers = np.vstack([t**p for p in range(degree + 1)]).T  # (k, deg+1)
    # 최소제곱 계수: beta = (X^T X)^-1 X^T y, 모든 샘플/축에 동일 X 적용
    xtx_inv_xt = np.linalg.pinv(powers)  # (deg+1, k)
    seg = coords[:, -last_k:, :]  # (n, k, 3)
    # beta: (n, deg+1, 3)
    beta = np.einsum("pk,nkc->npc", xtx_inv_xt, seg)
    # 외삽: target_powers (deg+1,)
    tp = np.array([T_TARGET**p for p in range(degree + 1)])  # (deg+1,)
    pred = np.einsum("p,npc->nc", tp, beta)  # (n, 3)
    return pred


def recent_velocity_2step(coords: np.ndarray) -> np.ndarray:
    last = coords[:, -1, :]
    recent_delta = coords[:, -1, :] - coords[:, -2, :]
    return last + 2.0 * recent_delta


def turn_aware_extrapolate(coords: np.ndarray, last_k: int = 4) -> np.ndarray:
    """등각속도(constant turn-rate) 가정 외삽.

    최근 last_k개 점의 속도벡터에서 평균 회전(각속도)을 추정하고,
    마지막 속도벡터를 2 step만큼 회전시키며 누적 이동한다.
    회전이 거의 없으면 직선 외삽과 동일하게 수렴한다.
    수치적으로 불안정한 샘플은 recent_velocity_2step으로 폴백한다.
    """
    last = coords[:, -1, :]
    vel = (coords[:, 1:, :] - coords[:, :-1, :]) / DT  # (n,10,3)
    v_recent = vel[:, -last_k:, :]  # (n,k,3)
    v_last = vel[:, -1, :]  # (n,3)
    # 연속 속도벡터 간 회전축/각도 평균
    v0 = v_recent[:, :-1, :]
    v1 = v_recent[:, 1:, :]
    cross = np.cross(v0, v1)  # (n,k-1,3)
    dot = np.sum(v0 * v1, axis=2)  # (n,k-1)
    n0 = np.linalg.norm(v0, axis=2)
    n1 = np.linalg.norm(v1, axis=2)
    denom = n0 * n1
    valid = denom > 1e-9
    cos_a = np.clip(np.where(valid, dot / np.where(valid, denom, 1.0), 1.0), -1.0, 1.0)
    angle = np.arccos(cos_a)  # (n,k-1)
    axis = np.where(
        (np.linalg.norm(cross, axis=2, keepdims=True) > 1e-12),
        cross / (np.linalg.norm(cross, axis=2, keepdims=True) + 1e-12),
        0.0,
    )  # (n,k-1,3) 단위 회전축
    # 평균 각도와 평균 축
    mean_angle = np.nanmean(np.where(valid, angle, np.nan), axis=1)  # (n,)
    mean_angle = np.nan_to_num(mean_angle, nan=0.0)
    axis_sum = np.sum(axis, axis=1)  # (n,3)
    axis_norm = np.linalg.norm(axis_sum, axis=1, keepdims=True)
    mean_axis = np.where(axis_norm > 1e-9, axis_sum / (axis_norm + 1e-12), 0.0)  # (n,3)

    def rotate(v: np.ndarray, k_axis: np.ndarray, theta: np.ndarray) -> np.ndarray:
        # 로드리게스 회전 (n,3) 벡터를 축 k_axis(n,3) 둘레로 theta(n,) 회전
        theta = theta[:, None]
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        kv = np.sum(k_axis * v, axis=1, keepdims=True)
        cross_kv = np.cross(k_axis, v)
        return v * cos_t + cross_kv * sin_t + k_axis * kv * (1.0 - cos_t)

    # 2 step 누적: 마지막 속도를 각 step마다 mean_angle만큼 더 회전
    pos = last.copy()
    for step in range(2):
        # step에 대한 회전: step+1번째 미래 속도 = v_last를 (step+1)*mean_angle 회전
        v_step = rotate(v_last, mean_axis, mean_angle * (step + 1))
        pos = pos + v_step * DT * (T_TARGET / DT / 2)  # 각 step이 40ms, 2 step=80ms
    # 폴백: 비정상값
    rv = recent_velocity_2step(coords)
    bad = ~np.isfinite(pos).all(axis=1)
    pos[bad] = rv[bad]
    return pos


def hit_rate(pred: np.ndarray, target: np.ndarray, r: float = 0.01) -> float:
    d = np.linalg.norm(pred - target, axis=1)
    return float((d <= r).mean())


def mean_err(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(pred - target, axis=1).mean())


def speed_quantile(recent_speed: np.ndarray, n_bins: int = 5) -> np.ndarray:
    ranks = pd.Series(recent_speed).rank(method="first")
    return pd.qcut(ranks, q=n_bins, labels=False).to_numpy()


def main() -> None:
    coords, target, recent_speed = load_coords(Path("artifacts/features/train_features.parquet"))
    bins = speed_quantile(recent_speed)

    predictors = {
        "recent_velocity_2step (ref)": recent_velocity_2step(coords),
        "lin_last3": polyfit_extrapolate(coords, degree=1, last_k=3),
        "lin_last5": polyfit_extrapolate(coords, degree=1, last_k=5),
        "lin_all11": polyfit_extrapolate(coords, degree=1, last_k=11),
        "quad_last4": polyfit_extrapolate(coords, degree=2, last_k=4),
        "quad_last5": polyfit_extrapolate(coords, degree=2, last_k=5),
        "quad_last7": polyfit_extrapolate(coords, degree=2, last_k=7),
        "quad_all11": polyfit_extrapolate(coords, degree=2, last_k=11),
        "turn_aware_last4": turn_aware_extrapolate(coords, last_k=4),
        "turn_aware_last6": turn_aware_extrapolate(coords, last_k=6),
    }

    print(f"{'predictor':<30} {'hit@1cm':>9} {'mean_err':>10}   hit@1cm by speed bin 0..4")
    print("-" * 90)
    rows = []
    for name, pred in predictors.items():
        h = hit_rate(pred, target)
        m = mean_err(pred, target)
        bin_hits = [hit_rate(pred[bins == b], target[bins == b]) for b in range(5)]
        bin_str = " ".join(f"{x:.3f}" for x in bin_hits)
        print(f"{name:<30} {h:>9.4f} {m:>10.6f}   {bin_str}")
        rows.append({"predictor": name, "hit_rate_0.01m": h, "mean_error": m,
                     **{f"hit_bin{b}": bin_hits[b] for b in range(5)}})

    out = pd.DataFrame(rows)
    Path("reports/new_signal").mkdir(parents=True, exist_ok=True)
    out.to_csv("reports/new_signal/base_predictor_scan.csv", index=False)
    print("\nWrote reports/new_signal/base_predictor_scan.csv")


if __name__ == "__main__":
    main()
