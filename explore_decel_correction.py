"""속도 비례 along-track 감속 보정 — 새 base predictor 후보 + OOF 일반화 검증.

발견: recent_velocity_2step은 진행 방향으로 속도에 비례해 overshoot한다.
가설: pred_corrected = recent_velocity_2step - k * f(speed) * along_dir 가
      hit@1cm를 일반화 가능하게 개선한다 (1~2 파라미터 물리 법칙 → 저과적합).

검증 절차:
1. along_bias vs recent_speed 관계 형태 확인 (linear / quadratic).
2. 보정 계수 k를 train fold에서만 적합하고 valid fold에서 hit@1cm 측정 (5-fold OOF).
   - k는 1개 전역 파라미터이므로 fold별로 거의 동일 → 일반화 신뢰 가능.
3. 보정 전/후 hit@1cm, mean error를 fold별로 비교해 통계적 유의성을 본다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DT = 0.04


def load(feature_path: Path, split_path: Path):
    df = pd.read_parquet(feature_path)
    coords = np.stack(
        [
            np.stack([df[f"{axis}_t{t:02d}"].to_numpy(dtype=float) for t in range(11)], axis=1)
            for axis in ["x", "y", "z"]
        ],
        axis=2,
    )
    target = df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    speed = df["recent_speed_3d"].to_numpy(dtype=float)
    splits = pd.read_parquet(split_path)
    splits = df[["id"]].merge(splits, on="id", how="left")
    fold = splits["random_kfold"].to_numpy()
    return coords, target, speed, fold


def recent_velocity_2step(coords: np.ndarray) -> np.ndarray:
    return coords[:, -1, :] + 2.0 * (coords[:, -1, :] - coords[:, -2, :])


def along_dir(coords: np.ndarray) -> np.ndarray:
    v_last = (coords[:, -1, :] - coords[:, -2, :]) / DT
    s = np.linalg.norm(v_last, axis=1, keepdims=True)
    return np.where(s > 1e-9, v_last / (s + 1e-12), np.array([1.0, 0.0, 0.0]))


def hit(pred, target, r=0.01):
    return float((np.linalg.norm(pred - target, axis=1) <= r).mean())


def mean_err(pred, target):
    return float(np.linalg.norm(pred - target, axis=1).mean())


def fit_k(speed_tr, along_resid_tr, mode: str) -> float:
    """along_resid ≈ -k * basis(speed) 를 최소제곱 적합. basis는 speed 또는 speed^2."""
    basis = speed_tr if mode == "linear" else speed_tr**2
    # along_resid = -k * basis  →  k = -sum(basis*resid)/sum(basis^2)
    k = -float(np.sum(basis * along_resid_tr) / np.sum(basis**2))
    return k


def main() -> None:
    coords, target, speed, fold = load(
        Path("artifacts/features/train_features.parquet"),
        Path("artifacts/validation/split_assignments.parquet"),
    )
    base = recent_velocity_2step(coords)
    adir = along_dir(coords)
    resid = target - base
    along_resid = np.sum(resid * adir, axis=1)  # 음수 = overshoot

    # --- 1. 관계 형태 확인: speed bin 세분화 ---
    sb = pd.qcut(pd.Series(speed).rank(method="first"), q=10, labels=False).to_numpy()
    print("speed decile별 along_resid vs speed (관계 형태 확인)")
    print(f"{'decile':>6} {'speed_mean':>11} {'along_resid_mean':>17} {'ratio resid/speed':>18}")
    for d in range(10):
        m = sb == d
        sm = speed[m].mean()
        rm = along_resid[m].mean()
        print(f"{d:>6} {sm:>11.4f} {rm:>17.5f} {rm/sm:>18.5f}")

    # --- 2. OOF 검증: k를 train fold에서만 적합 ---
    for mode in ["linear", "quadratic"]:
        ks, base_hits, corr_hits, base_means, corr_means = [], [], [], [], []
        pred_corr_full = base.copy()
        for f in sorted(np.unique(fold)):
            tr = fold != f
            va = fold == f
            k = fit_k(speed[tr], along_resid[tr], mode)
            ks.append(k)
            basis_va = speed[va] if mode == "linear" else speed[va] ** 2
            corr = base[va] - (k * basis_va)[:, None] * adir[va]
            pred_corr_full[va] = corr
            base_hits.append(hit(base[va], target[va]))
            corr_hits.append(hit(corr, target[va]))
            base_means.append(mean_err(base[va], target[va]))
            corr_means.append(mean_err(corr, target[va]))

        base_hits = np.array(base_hits)
        corr_hits = np.array(corr_hits)
        delta = corr_hits - base_hits
        # fold별 차이의 평균/표준오차 → paired 유의성
        se = delta.std(ddof=1) / np.sqrt(len(delta))
        print(f"\n=== mode={mode} ===")
        print(f"k per fold: {[round(x, 4) for x in ks]} (안정적이면 일반화 신뢰)")
        print(f"base   hit@1cm per fold: {[round(x,4) for x in base_hits]} mean={base_hits.mean():.4f}")
        print(f"corr   hit@1cm per fold: {[round(x,4) for x in corr_hits]} mean={corr_hits.mean():.4f}")
        print(f"delta  hit@1cm: mean={delta.mean():+.4f}  se={se:.4f}  "
              f"t={delta.mean()/se if se>0 else float('nan'):.2f}")
        print(f"base mean_err={np.mean(base_means):.6f}  corr mean_err={np.mean(corr_means):.6f}")
        print(f"overall corrected hit@1cm (OOF)={hit(pred_corr_full, target):.4f}")

    print("\n해석:")
    print("- ratio resid/speed가 decile 전반에서 비슷하면 linear 모델이 적절.")
    print("- delta hit@1cm의 t값이 크고(>2) k가 fold마다 안정적이면 일반화 가능한 새 신호.")


if __name__ == "__main__":
    main()
