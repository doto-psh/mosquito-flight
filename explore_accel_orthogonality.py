"""along-track accel 보정이 기존 ExtraTrees 위에 추가 신호를 주는지(직교성) 검증.

핵심 질문: 트리는 이미 accel feature(ax_s10 등)를 쓴다. 그렇다면 명시적 물리 보정이
트리 예측에 더 보탤 게 없을 수도 있다. 트리 OOF와 accel-corrected base를 결합해
per-fold hit@1cm로 확인한다.

게인은 라벨 튜닝을 피하기 위해 물리 앵커(0.0032)와 round 중앙값(0.0025)으로 고정.
모든 비교는 5-fold이며, fold별 일관 개선과 paired t를 본다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DT = 0.04


def load():
    df = pd.read_parquet("artifacts/features/train_features.parquet")
    coords = np.stack(
        [np.stack([df[f"{axis}_t{t:02d}"].to_numpy(dtype=float) for t in range(11)], axis=1)
         for axis in ["x", "y", "z"]], axis=2)
    target = df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    fold = df[["id"]].merge(
        pd.read_parquet("artifacts/validation/split_assignments.parquet"), on="id", how="left"
    )["random_kfold"].to_numpy()
    tree_oof = pd.read_csv("artifacts/models/tree_models/oof_predictions.csv")
    tree = df[["id"]].merge(tree_oof[["id", "pred_x", "pred_y", "pred_z"]], on="id", how="left")[
        ["pred_x", "pred_y", "pred_z"]
    ].to_numpy(dtype=float)
    return df, coords, target, fold, tree


def base_pred(coords):
    return coords[:, -1, :] + 2.0 * (coords[:, -1, :] - coords[:, -2, :])


def along_dir(coords):
    v = (coords[:, -1, :] - coords[:, -2, :]) / DT
    s = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(s > 1e-9, v / (s + 1e-12), np.array([1.0, 0.0, 0.0]))


def along_accel(coords, adir, last_k=3):
    vel = (coords[:, 1:, :] - coords[:, :-1, :]) / DT
    seg = vel[:, -last_k:, :]
    v_along = np.einsum("nkc,nc->nk", seg, adir)
    tk = (np.arange(last_k) - (last_k - 1)) * DT
    tk = tk - tk.mean()
    return (v_along * tk).sum(axis=1) / (tk**2).sum()


def hit(pred, target, r=0.01):
    return float((np.linalg.norm(pred - target, axis=1) <= r).mean())


def fold_compare(name_a, pred_a, name_b, pred_b, target, fold):
    """pred_b - pred_a 의 fold별 hit 차이와 paired t."""
    da = []
    for f in sorted(np.unique(fold)):
        m = fold == f
        da.append(hit(pred_b[m], target[m]) - hit(pred_a[m], target[m]))
    da = np.array(da)
    se = da.std(ddof=1) / np.sqrt(len(da))
    t = da.mean() / se if se > 0 else float("nan")
    print(f"  {name_b} vs {name_a}: Δhit={da.mean():+.4f} se={se:.4f} t={t:.2f} "
          f"(folds {[round(x,4) for x in da]})")


def main():
    df, coords, target, fold, tree = load()
    base = base_pred(coords)
    adir = along_dir(coords)
    a_along = along_accel(coords, adir, last_k=3)

    for g in [0.0025, 0.0032]:
        accel_corr = base + (g * a_along)[:, None] * adir
        print(f"\n===== gain={g} =====")
        print(f"base               hit@1cm = {hit(base, target):.4f}")
        print(f"tree (ExtraTrees)  hit@1cm = {hit(tree, target):.4f}")
        print(f"accel_corrected    hit@1cm = {hit(accel_corr, target):.4f}")

        # accel 보정을 트리에도 적용: tree_pred + along accel 보정
        # 트리는 base 위의 residual이므로, 트리에도 같은 along 보정을 더한다.
        tree_plus_accel = tree + (g * a_along)[:, None] * adir
        print(f"tree + accel_corr  hit@1cm = {hit(tree_plus_accel, target):.4f}")

        # 블렌드 후보
        blend_ta = 0.5 * tree + 0.5 * accel_corr
        print(f"0.5*tree+0.5*accel hit@1cm = {hit(blend_ta, target):.4f}")

        print(" -- 직교성 검증 (per-fold paired) --")
        fold_compare("tree", tree, "accel_corrected", accel_corr, target, fold)
        fold_compare("tree", tree, "tree+accel_corr", tree_plus_accel, target, fold)
        fold_compare("accel_corrected", accel_corr, "tree+accel_corr", tree_plus_accel, target, fold)


if __name__ == "__main__":
    main()
