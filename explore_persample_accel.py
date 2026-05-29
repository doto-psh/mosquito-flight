"""Per-sample along-track 가속도 신호 검증.

가설: 입력 창에서 관측된 along-track 가속도 a_along이 +80ms residual을 per-sample로
예측한다. 등가속 물리: residual_along ≈ 0.5 * a_along * T^2  (T=0.08s).
이는 모집단 평균이 아니라 샘플별 신호이므로, 평균 보정이 실패한 hit@1cm에서도
유효할 수 있다.

검증:
1. a_along(관측) vs along_resid(실제) 상관계수.
2. 물리 보정 pred = base + 0.5 * a_along * T^2 * along_dir 의 OOF hit@1cm.
3. gain g를 fold에서 적합한 보정 pred = base + g * a_along * along_dir 의 OOF hit@1cm
   (g가 물리값 0.0032 근처면 신호가 진짜 물리임을 시사).
a_along은 노이즈를 줄이기 위해 step-velocity의 1차 추세(기울기)로 추정한다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DT = 0.04
T = 0.08


def load(feature_path: Path, split_path: Path):
    df = pd.read_parquet(feature_path)
    coords = np.stack(
        [np.stack([df[f"{axis}_t{t:02d}"].to_numpy(dtype=float) for t in range(11)], axis=1)
         for axis in ["x", "y", "z"]], axis=2)
    target = df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    speed = df["recent_speed_3d"].to_numpy(dtype=float)
    splits = pd.read_parquet(split_path)
    fold = df[["id"]].merge(splits, on="id", how="left")["random_kfold"].to_numpy()
    return coords, target, speed, fold


def recent_velocity_2step(coords):
    return coords[:, -1, :] + 2.0 * (coords[:, -1, :] - coords[:, -2, :])


def along_dir(coords):
    v = (coords[:, -1, :] - coords[:, -2, :]) / DT
    s = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(s > 1e-9, v / (s + 1e-12), np.array([1.0, 0.0, 0.0]))


def along_accel(coords, adir, last_k):
    """마지막 last_k개 step-velocity를 along 방향에 투영한 뒤 시간에 대한 기울기(가속도)."""
    vel = (coords[:, 1:, :] - coords[:, :-1, :]) / DT  # (n,10,3)
    seg = vel[:, -last_k:, :]
    v_along = np.einsum("nkc,nc->nk", seg, adir)  # (n,k) along 방향 속도
    # step-velocity 시각 (마지막=0 기준, 등간격 DT)
    tk = (np.arange(last_k) - (last_k - 1)) * DT  # (k,) 음수..0
    tk = tk - tk.mean()
    slope = (v_along * tk).sum(axis=1) / (tk**2).sum()  # (n,) m/s^2
    return slope


def hit(pred, target, r=0.01):
    return float((np.linalg.norm(pred - target, axis=1) <= r).mean())


def main() -> None:
    coords, target, speed, fold = load(
        Path("artifacts/features/train_features.parquet"),
        Path("artifacts/validation/split_assignments.parquet"),
    )
    base = recent_velocity_2step(coords)
    adir = along_dir(coords)
    along_resid = np.sum((target - base) * adir, axis=1)

    for last_k in [3, 4, 5, 6]:
        a_along = along_accel(coords, adir, last_k)
        # 1. 상관
        r = np.corrcoef(a_along, along_resid)[0, 1]
        # 물리 예측 residual
        phys_resid = 0.5 * a_along * T**2
        # 2. 물리 보정 (gain 고정 = 0.5*T^2)
        pred_phys = base + phys_resid[:, None] * adir
        # 3. gain 적합 OOF
        gains, base_h, fit_h = [], [], []
        pred_fit_full = base.copy()
        for f in sorted(np.unique(fold)):
            tr, va = fold != f, fold == f
            g = float(np.sum(a_along[tr] * along_resid[tr]) / np.sum(a_along[tr] ** 2))
            gains.append(g)
            pred = base[va] + (g * a_along[va])[:, None] * adir[va]
            pred_fit_full[va] = pred
            base_h.append(hit(base[va], target[va]))
            fit_h.append(hit(pred, target[va]))
        base_h, fit_h = np.array(base_h), np.array(fit_h)
        d = fit_h - base_h
        se = d.std(ddof=1) / np.sqrt(len(d))
        print(f"--- last_k={last_k} ---")
        print(f"corr(a_along, along_resid) = {r:.4f}")
        print(f"physics-gain hit@1cm (g=0.5T^2={0.5*T**2:.5f}): {hit(pred_phys, target):.4f}  "
              f"(base {hit(base,target):.4f})")
        print(f"fitted gain per fold: {[round(x,5) for x in gains]} (물리값 {0.5*T**2:.5f})")
        print(f"fit hit@1cm: mean={fit_h.mean():.4f}  delta={d.mean():+.4f}  se={se:.4f}  "
              f"t={d.mean()/se if se>0 else float('nan'):.2f}")
        print(f"overall fitted OOF hit@1cm = {hit(pred_fit_full, target):.4f}\n")


if __name__ == "__main__":
    main()
