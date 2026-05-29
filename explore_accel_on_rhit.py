"""along-track accel 직교 보정을 현재 best 후보(rhit_best, rhit_speed_aware)에 적용 검증.

직교 신호라면 기존 어떤 예측 위에 더해도 hit@1cm가 오를 것이다.
각 후보에 대해 alone / +accel(물리게인) / 0.5블렌드(accel_corrected base와)를 OOF 비교.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DT = 0.04
G = 0.0032  # 물리 앵커 게인 (튜닝 아님)


def load():
    df = pd.read_parquet("artifacts/features/train_features.parquet")
    coords = np.stack(
        [np.stack([df[f"{axis}_t{t:02d}"].to_numpy(dtype=float) for t in range(11)], axis=1)
         for axis in ["x", "y", "z"]], axis=2)
    target = df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    fold = df[["id"]].merge(
        pd.read_parquet("artifacts/validation/split_assignments.parquet"), on="id", how="left"
    )["random_kfold"].to_numpy()

    def oof(path):
        o = pd.read_csv(path)
        return df[["id"]].merge(o[["id", "pred_x", "pred_y", "pred_z"]], on="id", how="left")[
            ["pred_x", "pred_y", "pred_z"]].to_numpy(dtype=float)

    preds = {
        "legacy_tree": oof("artifacts/models/tree_models/oof_predictions.csv"),
        "rhit_speed_aware": oof("artifacts/models/rhit_ensemble/oof_predictions.csv"),
        "rhit_best": oof("artifacts/models/rhit_tree_models/oof_predictions.csv"),
    }
    return df, coords, target, fold, preds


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


def per_fold_delta(a, b, target, fold):
    d = np.array([hit(b[fold == f], target[fold == f]) - hit(a[fold == f], target[fold == f])
                  for f in sorted(np.unique(fold))])
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), se, (d.mean() / se if se > 0 else float("nan")), (d > 0).all()


def main():
    df, coords, target, fold, preds = load()
    base = base_pred(coords)
    adir = along_dir(coords)
    a_along = along_accel(coords, adir, 3)
    correction = (G * a_along)[:, None] * adir
    accel_corr_base = base + correction

    print(f"물리 게인 G={G}, along accel last_k=3\n")
    print(f"{'candidate':<18} {'alone':>8} {'+accel':>8} {'.5blend':>8}  "
          f"{'+accel Δ/t/allfold':>24}")
    print("-" * 78)
    for name, pred in preds.items():
        alone = hit(pred, target)
        plus = hit(pred + correction, target)
        blend = hit(0.5 * pred + 0.5 * accel_corr_base, target)
        dm, se, t, allf = per_fold_delta(pred, pred + correction, target, fold)
        print(f"{name:<18} {alone:>8.4f} {plus:>8.4f} {blend:>8.4f}  "
              f"Δ={dm:+.4f} t={t:>5.2f} all={allf}")

    print(f"\naccel_corrected base alone hit@1cm = {hit(accel_corr_base, target):.4f}")
    # 최고 조합 탐색(가중은 0.5 고정, 후보만 비교)
    best = max(
        [("rhit_best+accel", preds["rhit_best"] + correction),
         ("rhit_best .5blend accel_base", 0.5 * preds["rhit_best"] + 0.5 * accel_corr_base),
         ("legacy_tree .5blend accel_base", 0.5 * preds["legacy_tree"] + 0.5 * accel_corr_base)],
        key=lambda kv: hit(kv[1], target),
    )
    print(f"best 조합: {best[0]} → hit@1cm={hit(best[1], target):.4f}")


if __name__ == "__main__":
    main()
