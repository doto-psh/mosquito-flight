"""cross-track(선회) / vertical 방향에도 직교 가속 신호가 있는지 탐색.

along-track 감속 보정이 큰 신호였다. 같은 원리(관측 가속도의 frame축 투영 보정)를
cross(수평 수직방향=선회/구심)와 vert(수직)에도 적용해 추가 직교 이득이 있는지 본다.

시작점 = along-corrected base (이미 along 보정 적용). 그 위에 각 축 보정을 더해
gain-vs-hit 곡선과 5-fold 일관성을 본다. 봉우리가 매끈하고 전 fold 개선이면 새 신호.
물리 게인 0.5*T^2=0.0032 기준.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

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
    return coords, target, fold


def base_pred(coords):
    return coords[:, -1, :] + 2.0 * (coords[:, -1, :] - coords[:, -2, :])


def frame_axes(coords):
    """along(진행), cross(수평 횡), vert(보완) 정규직교 단위벡터."""
    v = (coords[:, -1, :] - coords[:, -2, :]) / DT
    s = np.linalg.norm(v, axis=1, keepdims=True)
    along = np.where(s > 1e-9, v / (s + 1e-12), np.array([1.0, 0.0, 0.0]))
    up = np.tile(np.array([0.0, 0.0, 1.0]), (coords.shape[0], 1))
    cross = np.cross(up, along)
    cn = np.linalg.norm(cross, axis=1, keepdims=True)
    cross = np.where(cn > 1e-9, cross / (cn + 1e-12), np.array([0.0, 1.0, 0.0]))
    vert = np.cross(along, cross)
    return along, cross, vert


def axis_accel(coords, axis_vec, last_k=3):
    vel = (coords[:, 1:, :] - coords[:, :-1, :]) / DT
    seg = vel[:, -last_k:, :]
    proj = np.einsum("nkc,nc->nk", seg, axis_vec)
    tk = (np.arange(last_k) - (last_k - 1)) * DT
    tk = tk - tk.mean()
    return (proj * tk).sum(axis=1) / (tk**2).sum()


def hit(pred, target, r=0.01):
    return float((np.linalg.norm(pred - target, axis=1) <= r).mean())


def main():
    coords, target, fold = load()
    base = base_pred(coords)
    along, cross, vert = frame_axes(coords)

    a_along = axis_accel(coords, along)
    a_cross = axis_accel(coords, cross)
    a_vert = axis_accel(coords, vert)

    # along-corrected base (이미 검증된 새 base)
    along_corr = base + (G_PHYS * a_along)[:, None] * along
    print(f"base hit@1cm            = {hit(base, target):.4f}")
    print(f"along-corrected hit@1cm = {hit(along_corr, target):.4f}  (시작점)\n")

    for axis_name, a_axis, axis_vec in [("cross", a_cross, cross), ("vert", a_vert, vert)]:
        print(f"=== {axis_name} 축 가속 보정 (along-corrected 위에 추가) ===")
        best_g, best_h = 0.0, hit(along_corr, target)
        for g in np.round(np.arange(-0.004, 0.0081, 0.001), 4):
            pred = along_corr + (g * a_axis)[:, None] * axis_vec
            h = hit(pred, target)
            mark = " <-- physics" if abs(g - G_PHYS) < 1e-9 else ""
            if h > best_h + 1e-12:
                best_g, best_h = g, h
            print(f"  g={g:+.4f}  hit={h:.4f}{mark}")
        # 물리 게인 전 fold 검증
        g = G_PHYS
        deltas = []
        for f in sorted(np.unique(fold)):
            m = fold == f
            h0 = hit(along_corr[m], target[m])
            h1 = hit(along_corr[m] + (g * a_axis[m])[:, None] * axis_vec[m], target[m])
            deltas.append(h1 - h0)
        deltas = np.array(deltas)
        se = deltas.std(ddof=1) / np.sqrt(len(deltas))
        print(f"  best gain={best_g:+.4f} hit={best_h:.4f} | physics-gain 전fold Δ="
              f"{deltas.mean():+.4f} t={deltas.mean()/se if se>0 else float('nan'):.2f} "
              f"all_improve={(deltas>0).all()}\n")

    # 세 축 동시 물리 보정
    full = base.copy()
    for a_axis, axis_vec in [(a_along, along), (a_cross, cross), (a_vert, vert)]:
        full = full + (G_PHYS * a_axis)[:, None] * axis_vec
    print(f"3축 동시 물리 보정 hit@1cm = {hit(full, target):.4f} "
          f"(along-only {hit(along_corr, target):.4f})")


if __name__ == "__main__":
    main()
