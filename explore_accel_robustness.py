"""accel-corrected + tree 블렌드의 robustness(과적합 knife-edge 여부)와 speed-bin 효과 검증.

- 블렌드 가중 w를 sweep해 hit@1cm가 넓은 평탄 구간을 갖는지(=robust) 본다.
- 선택 블렌드를 speed bin별로 분해해 약점이던 fast 구간이 개선되는지 본다.
- 게인 g 민감도도 함께 본다.
모두 5-fold OOF 기준. 라벨로 가중을 '최적화'하지 않고 robustness만 평가한다.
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
    speed = df["recent_speed_3d"].to_numpy(dtype=float)
    tree_oof = pd.read_csv("artifacts/models/tree_models/oof_predictions.csv")
    tree = df[["id"]].merge(tree_oof[["id", "pred_x", "pred_y", "pred_z"]], on="id", how="left")[
        ["pred_x", "pred_y", "pred_z"]].to_numpy(dtype=float)
    return coords, target, fold, speed, tree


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


def main():
    coords, target, fold, speed, tree = load()
    base = base_pred(coords)
    adir = along_dir(coords)
    a_along = along_accel(coords, adir, 3)
    g = 0.0025
    accel_corr = base + (g * a_along)[:, None] * adir

    # 블렌드 가중 sweep
    print(f"블렌드 가중 sweep: w*tree + (1-w)*accel_corrected (g={g})")
    print(f"{'w_tree':>7} {'hit@1cm':>9}")
    for w in np.round(np.arange(0.0, 1.0001, 0.1), 1):
        pred = w * tree + (1 - w) * accel_corr
        print(f"{w:>7.1f} {hit(pred, target):>9.4f}")

    # 게인 민감도 (w=0.5 고정)
    print(f"\n게인 민감도 (w_tree=0.5 고정):")
    for gg in [0.0015, 0.0020, 0.0025, 0.0030, 0.0035, 0.0040]:
        ac = base + (gg * a_along)[:, None] * adir
        pred = 0.5 * tree + 0.5 * ac
        print(f"  g={gg:.4f}  hit@1cm={hit(pred, target):.4f}")

    # speed bin 분해 (w=0.5, g=0.0025)
    blend = 0.5 * tree + 0.5 * accel_corr
    sb = pd.qcut(pd.Series(speed).rank(method="first"), q=5, labels=False).to_numpy()
    print(f"\nspeed bin별 hit@1cm (w=0.5, g={g}):")
    print(f"{'bin':>4} {'base':>8} {'tree':>8} {'accel':>8} {'blend':>8}")
    for b in range(5):
        m = sb == b
        print(f"{b:>4} {hit(base[m],target[m]):>8.4f} {hit(tree[m],target[m]):>8.4f} "
              f"{hit(accel_corr[m],target[m]):>8.4f} {hit(blend[m],target[m]):>8.4f}")

    # 전체 + per-fold 안정성 (w=0.5)
    print(f"\nblend(w=0.5,g={g}) per-fold:")
    fb = []
    for f in sorted(np.unique(fold)):
        m = fold == f
        fb.append((hit(tree[m], target[m]), hit(blend[m], target[m])))
    for i, (ht, hbl) in enumerate(fb):
        print(f"  fold {i}: tree={ht:.4f} blend={hbl:.4f} Δ={hbl-ht:+.4f}")
    deltas = np.array([hbl - ht for ht, hbl in fb])
    se = deltas.std(ddof=1) / np.sqrt(len(deltas))
    print(f"  Δ mean={deltas.mean():+.4f} se={se:.4f} t={deltas.mean()/se:.2f}")
    print(f"  overall: tree={hit(tree,target):.4f} blend={hit(blend,target):.4f}")


if __name__ == "__main__":
    main()
