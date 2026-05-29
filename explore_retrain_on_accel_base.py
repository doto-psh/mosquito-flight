"""along-corrected를 새 base로 삼아 residual 모델 재학습 (principled 통합).

현재 최고 후보는 post-hoc 0.5 블렌드(OOF 0.6273)다. 더 원칙적인 방법:
  new_base = recent_velocity_2step + G*a_along*along_dir
  residual = target - new_base 를 모델이 학습 → final = new_base + pred_residual
이러면 모델 용량을 'along 보정 후 남은 잔차(cross/vert/비선형)'에 집중한다.

추가로 a_along을 새 feature로 넣어 모델이 비선형으로도 쓰게 한다.
더 강한 학습기 HistGradientBoosting(미시도)도 ExtraTrees와 비교한다.
모두 5-fold OOF, 라벨 튜닝 없는 고정 config. per-fold 일관성으로 일반화를 본다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

from train_first_ml_model import feature_columns

DT = 0.04
T = 0.08
G_PHYS = 0.5 * T**2


def load():
    df = pd.read_parquet("artifacts/features/train_features.parquet")
    coords = np.stack(
        [np.stack([df[f"{axis}_t{t:02d}"].to_numpy(dtype=float) for t in range(11)], axis=1)
         for axis in ["x", "y", "z"]], axis=2)
    target = df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    fold = df[["id"]].merge(
        pd.read_parquet("artifacts/validation/split_assignments.parquet"), on="id", how="left"
    )["random_kfold"].to_numpy()
    return df, coords, target, fold


def base_pred(coords):
    return coords[:, -1, :] + 2.0 * (coords[:, -1, :] - coords[:, -2, :])


def along_dir(coords):
    v = (coords[:, -1, :] - coords[:, -2, :]) / DT
    s = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(s > 1e-9, v / (s + 1e-12), np.array([1.0, 0.0, 0.0]))


def along_accel(coords, adir, last_k=3):
    vel = (coords[:, 1:, :] - coords[:, :-1, :]) / DT
    seg = vel[:, -last_k:, :]
    proj = np.einsum("nkc,nc->nk", seg, adir)
    tk = (np.arange(last_k) - (last_k - 1)) * DT
    tk = tk - tk.mean()
    return (proj * tk).sum(axis=1) / (tk**2).sum()


def hit(pred, target, r=0.01):
    return float((np.linalg.norm(pred - target, axis=1) <= r).mean())


def run_oof_extratrees(X, Y, fold):
    oof = np.zeros_like(Y)
    for f in sorted(np.unique(fold)):
        tr, va = fold != f, fold == f
        m = ExtraTreesRegressor(n_estimators=400, max_depth=20, min_samples_leaf=4,
                                max_features=0.7, random_state=42, n_jobs=-1)
        m.fit(X[tr], Y[tr])
        oof[va] = m.predict(X[va])
    return oof


def run_oof_histgbm(X, Y, fold):
    oof = np.zeros_like(Y)
    for f in sorted(np.unique(fold)):
        tr, va = fold != f, fold == f
        for c in range(3):
            m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                              max_leaf_nodes=31, random_state=42)
            m.fit(X[tr], Y[tr][:, c])
            oof[va, c] = m.predict(X[va])
    return oof


def per_fold_hit(pred, target, fold):
    return np.array([hit(pred[fold == f], target[fold == f]) for f in sorted(np.unique(fold))])


def main():
    df, coords, target, fold = load()
    base = base_pred(coords)
    adir = along_dir(coords)
    a_along = along_accel(coords, adir, 3)
    new_base = base + (G_PHYS * a_along)[:, None] * adir

    feat_cols = feature_columns(df)
    X_orig = df[feat_cols].to_numpy(dtype=float)
    # 새 feature: a_along, along 방향 성분, 보정 크기
    extra = np.column_stack([a_along, adir[:, 0], adir[:, 1], adir[:, 2], G_PHYS * a_along])
    X_aug = np.hstack([X_orig, extra])

    resid_newbase = target - new_base
    resid_oldbase = target - base

    print(f"기존 base hit                 = {hit(base, target):.4f}")
    print(f"along-corrected base hit      = {hit(new_base, target):.4f}")
    print("(참고) 현재 블렌드 OOF best     = 0.6273\n")

    configs = [
        ("ExtraTrees / old base / orig feat", run_oof_extratrees, X_orig, resid_oldbase, base),
        ("ExtraTrees / new base / orig feat", run_oof_extratrees, X_orig, resid_newbase, new_base),
        ("ExtraTrees / new base / aug feat", run_oof_extratrees, X_aug, resid_newbase, new_base),
        ("HistGBM   / new base / aug feat", run_oof_histgbm, X_aug, resid_newbase, new_base),
    ]
    for name, runner, X, Y, base_used in configs:
        oof_resid = runner(X, Y, fold)
        pred = base_used + oof_resid
        h = hit(pred, target)
        pf = per_fold_hit(pred, target, fold)
        print(f"{name:<38} hit@1cm={h:.4f}  folds={[round(x,4) for x in pf]}")


if __name__ == "__main__":
    main()
