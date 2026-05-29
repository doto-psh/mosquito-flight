"""Residual 구조 분석: motion-aligned frame에서 새 신호 탐색.

목적:
- base = recent_velocity_2step. residual = target - base.
- residual을 마지막 속도 방향 기준 frame으로 분해한다:
    along  : 최근 속도 방향(진행 방향) 성분
    cross  : 진행 방향과 수직인 수평 성분
    vert   : z축(또는 잔차의 나머지) 성분
- 만약 속도 구간별로 along-track residual의 평균이 0이 아니라 체계적이라면
  (예: fast 구간에서 음수 = overshoot/감속), 이는 deterministic하게 보정 가능한
  '새 신호'다. 현재 base가 놓치는 가속/감속/선회 편향을 정량화한다.

평가는 라벨 기반 결정론적 분해이므로 full-train 통계가 정직한 추정치다.
다만 보정 규칙은 OOF로 검증해야 하므로 여기서는 '신호 존재 여부'만 진단한다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DT = 0.04


def load(feature_path: Path):
    df = pd.read_parquet(feature_path)
    coords = np.stack(
        [
            np.stack([df[f"{axis}_t{t:02d}"].to_numpy(dtype=float) for t in range(11)], axis=1)
            for axis in ["x", "y", "z"]
        ],
        axis=2,
    )
    target = df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    recent_speed = df["recent_speed_3d"].to_numpy(dtype=float)
    return coords, target, recent_speed


def recent_velocity_2step(coords: np.ndarray) -> np.ndarray:
    return coords[:, -1, :] + 2.0 * (coords[:, -1, :] - coords[:, -2, :])


def motion_frame(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """마지막 속도벡터 기준 정규직교 frame (along, cross, vert) 단위벡터 반환."""
    v_last = (coords[:, -1, :] - coords[:, -2, :]) / DT  # (n,3)
    speed = np.linalg.norm(v_last, axis=1, keepdims=True)
    along = np.where(speed > 1e-9, v_last / (speed + 1e-12), np.array([1.0, 0.0, 0.0]))
    up = np.tile(np.array([0.0, 0.0, 1.0]), (coords.shape[0], 1))
    # cross = up x along 를 수평면 기준 횡방향으로 사용
    cross = np.cross(up, along)
    cn = np.linalg.norm(cross, axis=1, keepdims=True)
    cross = np.where(cn > 1e-9, cross / (cn + 1e-12), np.array([0.0, 1.0, 0.0]))
    vert = np.cross(along, cross)  # 정규직교 보완
    return along, cross, vert


def speed_quantile(recent_speed: np.ndarray, n_bins: int = 5) -> np.ndarray:
    ranks = pd.Series(recent_speed).rank(method="first")
    return pd.qcut(ranks, q=n_bins, labels=False).to_numpy()


def main() -> None:
    coords, target, recent_speed = load(Path("artifacts/features/train_features.parquet"))
    base = recent_velocity_2step(coords)
    resid = target - base  # (n,3)
    along, cross, vert = motion_frame(coords)

    r_along = np.sum(resid * along, axis=1)
    r_cross = np.sum(resid * cross, axis=1)
    r_vert = np.sum(resid * vert, axis=1)

    bins = speed_quantile(recent_speed)
    print("residual을 motion-aligned frame으로 분해 (단위: m)")
    print(f"{'bin':<5} {'n':>5} {'along_mean':>11} {'along_std':>10} "
          f"{'cross_mean':>11} {'cross_std':>10} {'vert_mean':>10} {'vert_std':>9}")
    print("-" * 80)
    rows = []
    for b in range(5):
        m = bins == b
        row = {
            "speed_bin": b,
            "count": int(m.sum()),
            "along_mean": float(r_along[m].mean()),
            "along_std": float(r_along[m].std()),
            "cross_mean": float(r_cross[m].mean()),
            "cross_std": float(r_cross[m].std()),
            "vert_mean": float(r_vert[m].mean()),
            "vert_std": float(r_vert[m].std()),
        }
        rows.append(row)
        print(f"{b:<5} {row['count']:>5} {row['along_mean']:>11.5f} {row['along_std']:>10.5f} "
              f"{row['cross_mean']:>11.5f} {row['cross_std']:>10.5f} "
              f"{row['vert_mean']:>10.5f} {row['vert_std']:>9.5f}")

    # 전체 통계
    print("-" * 80)
    print(f"{'ALL':<5} {len(resid):>5} {r_along.mean():>11.5f} {r_along.std():>10.5f} "
          f"{r_cross.mean():>11.5f} {r_cross.std():>10.5f} {r_vert.mean():>10.5f} {r_vert.std():>9.5f}")

    # 신호 강도: along_mean이 std 대비 큰가? (deterministic 보정 가능성)
    print("\n해석 힌트:")
    print(f"- 전체 along_mean = {r_along.mean():.5f} m (양수=undershoot, 음수=overshoot)")
    print(f"- fast bin(4) along_mean = {r_along[bins==4].mean():.5f} m, "
          f"slow bin(0) = {r_along[bins==0].mean():.5f} m")
    print("- bin별 along_mean이 부호/크기가 체계적으로 변하면 speed-dependent 보정 신호 존재")

    out = pd.DataFrame(rows)
    Path("reports/new_signal").mkdir(parents=True, exist_ok=True)
    out.to_csv("reports/new_signal/residual_frame_by_speed.csv", index=False)
    print("\nWrote reports/new_signal/residual_frame_by_speed.csv")


if __name__ == "__main__":
    main()
