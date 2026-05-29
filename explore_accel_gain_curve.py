"""along-track accel 보정의 gain vs hit@1cm 곡선 + fold별 일반화 검증.

목적: explore_persample_accel에서 last_k=3, 고정 물리 게인이 hit@1cm를 올린 것이
진짜 신호인지 우연인지 가린다.
- gain sweep으로 hit@1cm 곡선을 그린다. 물리값(0.0032) 근처에서 봉우리면 신뢰.
- 선택한 게인을 5-fold에 적용해 모든 fold에서 개선되는지(일반화) 본다.
- 게인은 hit가 아니라 '물리값'으로 고정하므로 라벨 튜닝이 아니다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DT = 0.04
T = 0.08


def load(feature_path, split_path):
    df = pd.read_parquet(feature_path)
    coords = np.stack(
        [np.stack([df[f"{axis}_t{t:02d}"].to_numpy(dtype=float) for t in range(11)], axis=1)
         for axis in ["x", "y", "z"]], axis=2)
    target = df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    speed = df["recent_speed_3d"].to_numpy(dtype=float)
    fold = df[["id"]].merge(pd.read_parquet(split_path), on="id", how="left")["random_kfold"].to_numpy()
    return coords, target, speed, fold


def base_pred(coords):
    return coords[:, -1, :] + 2.0 * (coords[:, -1, :] - coords[:, -2, :])


def along_dir(coords):
    v = (coords[:, -1, :] - coords[:, -2, :]) / DT
    s = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(s > 1e-9, v / (s + 1e-12), np.array([1.0, 0.0, 0.0]))


def along_accel(coords, adir, last_k):
    vel = (coords[:, 1:, :] - coords[:, :-1, :]) / DT
    seg = vel[:, -last_k:, :]
    v_along = np.einsum("nkc,nc->nk", seg, adir)
    tk = (np.arange(last_k) - (last_k - 1)) * DT
    tk = tk - tk.mean()
    return (v_along * tk).sum(axis=1) / (tk**2).sum()


def hit(pred, target, r=0.01):
    return float((np.linalg.norm(pred - target, axis=1) <= r).mean())


def main():
    coords, target, speed, fold = load(
        Path("artifacts/features/train_features.parquet"),
        Path("artifacts/validation/split_assignments.parquet"),
    )
    base = base_pred(coords)
    adir = along_dir(coords)

    print(f"base hit@1cm = {hit(base, target):.4f}\n")
    for last_k in [3, 4]:
        a_along = along_accel(coords, adir, last_k)
        print(f"=== last_k={last_k}, gain sweep (hit@1cm) ===")
        gains = np.round(np.arange(-0.002, 0.0121, 0.001), 4)
        best_g, best_h = 0.0, hit(base, target)
        for g in gains:
            pred = base + (g * a_along)[:, None] * adir
            h = hit(pred, target)
            mark = "  <== physics 0.0032" if abs(g - 0.0032) < 1e-9 else ""
            if h > best_h:
                best_g, best_h = g, h
            print(f"  gain={g:+.4f}  hit@1cm={h:.4f}{mark}")
        print(f"  best gain={best_g:+.4f} hit={best_h:.4f}")

        # fold별 일반화: 고정 물리 게인 0.0032
        g_fixed = 0.0032
        print(f"  -- fold별 (고정 게인 {g_fixed}) --")
        all_improve = True
        for f in sorted(np.unique(fold)):
            m = fold == f
            hb = hit(base[m], target[m])
            hc = hit(base[m] + (g_fixed * a_along[m])[:, None] * adir[m], target[m])
            flag = "+" if hc > hb else "-"
            if hc <= hb:
                all_improve = False
            print(f"     fold {f}: base={hb:.4f} corr={hc:.4f} [{flag}]")
        print(f"  모든 fold 개선? {all_improve}\n")


if __name__ == "__main__":
    main()
