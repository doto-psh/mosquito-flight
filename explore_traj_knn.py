"""궤적 kNN — 정규화 운동 특징 공간에서 유사 궤적의 실제 잔차를 비모수적으로 예측.

설계 (누수·분포 이동에 강하도록):
- 유사도 특징: 회전·위치 불변 운동 스칼라 (frame 투영 속도/가속, 속도 크기, turn).
  절대 좌표를 쓰지 않으므로 train/test 위치 분포 차이에 강하다.
- 타깃: residual = target - recent_velocity_2step 을 '각 샘플 고유 frame(along/cross/vert)'
  스칼라로 분해. 이는 회전 불변량이라 이웃 간 평균이 의미를 갖는다.
- OOF: query fold의 이웃은 반드시 다른 fold에서만 검색(누수 차단). 스케일러도 train fold로 적합.
- 예측: pred = base + (mean_along)*along_q + (mean_cross)*cross_q + (mean_vert)*vert_q.

검증: hit@1cm 전 fold 일관성, k robustness, 그리고 직교성(accel_corrected/tree 위 추가 이득).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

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
    tree = df[["id"]].merge(
        pd.read_csv("artifacts/models/tree_models/oof_predictions.csv")[
            ["id", "pred_x", "pred_y", "pred_z"]], on="id", how="left"
    )[["pred_x", "pred_y", "pred_z"]].to_numpy(dtype=float)
    return df, coords, target, fold, tree


def base_pred(coords):
    return coords[:, -1, :] + 2.0 * (coords[:, -1, :] - coords[:, -2, :])


def frame_axes(coords):
    v = (coords[:, -1, :] - coords[:, -2, :]) / DT
    s = np.linalg.norm(v, axis=1, keepdims=True)
    along = np.where(s > 1e-9, v / (s + 1e-12), np.array([1.0, 0.0, 0.0]))
    up = np.tile(np.array([0.0, 0.0, 1.0]), (coords.shape[0], 1))
    cross = np.cross(up, along)
    cn = np.linalg.norm(cross, axis=1, keepdims=True)
    cross = np.where(cn > 1e-9, cross / (cn + 1e-12), np.array([0.0, 1.0, 0.0]))
    vert = np.cross(along, cross)
    return along, cross, vert


def motion_features(coords, along, cross, vert):
    """회전 불변 운동 특징: 최근 step-velocity를 frame에 투영 + 속도/가속 스칼라."""
    vel = (coords[:, 1:, :] - coords[:, :-1, :]) / DT  # (n,10,3)
    last = vel[:, -5:, :]  # 최근 5개
    # 각 step velocity를 frame 3축에 투영 (n,5,3) -> 15
    proj_along = np.einsum("nkc,nc->nk", last, along)
    proj_cross = np.einsum("nkc,nc->nk", last, cross)
    proj_vert = np.einsum("nkc,nc->nk", last, vert)
    speed = np.linalg.norm(vel, axis=2)  # (n,10)
    feats = np.column_stack([
        proj_along, proj_cross, proj_vert,
        speed[:, -1], speed.mean(axis=1), speed.max(axis=1),
        speed[:, -1] - speed[:, -5],  # 최근 속도 추세(감속 신호)
    ])
    return feats


def hit(pred, target, r=0.01):
    return float((np.linalg.norm(pred - target, axis=1) <= r).mean())


def per_fold(pred, target, fold):
    return np.array([hit(pred[fold == f], target[fold == f]) for f in sorted(np.unique(fold))])


def knn_oof(feats, frame_resid, dirs, base, fold, k, weighted=True):
    """누수 없는 OOF kNN. frame_resid=(n,3) [along,cross,vert] 잔차 스칼라."""
    along, cross, vert = dirs
    pred_corr = np.zeros((len(base), 3))
    for f in sorted(np.unique(fold)):
        tr, va = fold != f, fold == f
        scaler = StandardScaler().fit(feats[tr])
        Xtr, Xva = scaler.transform(feats[tr]), scaler.transform(feats[va])
        nn = NearestNeighbors(n_neighbors=k).fit(Xtr)
        dist, idx = nn.kneighbors(Xva)  # idx는 tr 내부 인덱스
        tr_resid = frame_resid[tr]  # (ntr,3)
        if weighted:
            w = 1.0 / (dist + 1e-6)
            w = w / w.sum(axis=1, keepdims=True)
            mean_fr = np.einsum("qk,qkc->qc", w, tr_resid[idx])
        else:
            mean_fr = tr_resid[idx].mean(axis=1)
        # query frame으로 재구성
        corr = (mean_fr[:, 0:1] * along[va] + mean_fr[:, 1:2] * cross[va]
                + mean_fr[:, 2:3] * vert[va])
        pred_corr[va] = base[va] + corr
    return pred_corr


def main():
    df, coords, target, fold, tree = load()
    base = base_pred(coords)
    along, cross, vert = frame_axes(coords)
    resid = target - base
    frame_resid = np.column_stack([
        np.sum(resid * along, axis=1),
        np.sum(resid * cross, axis=1),
        np.sum(resid * vert, axis=1),
    ])
    feats = motion_features(coords, along, cross, vert)

    # along-corrected base (직교성 비교용)
    vel = (coords[:, 1:, :] - coords[:, :-1, :]) / DT
    seg = vel[:, -3:, :]
    proj = np.einsum("nkc,nc->nk", seg, along)
    tk = (np.arange(3) - 2) * DT
    tk = tk - tk.mean()
    aa = (proj * tk).sum(axis=1) / (tk**2).sum()
    accel_corr = base + (G_PHYS * aa)[:, None] * along

    print(f"base           hit@1cm = {hit(base, target):.4f}")
    print(f"accel_corrected hit@1cm = {hit(accel_corr, target):.4f}")
    print(f"tree(ExtraTrees) hit@1cm = {hit(tree, target):.4f}\n")

    print("k sweep (distance-weighted OOF kNN):")
    best = None
    for k in [25, 50, 100, 200, 400]:
        pk = knn_oof(feats, frame_resid, (along, cross, vert), base, fold, k, weighted=True)
        h = hit(pk, target)
        pf = per_fold(pk, target, fold)
        base_pf = per_fold(base, target, fold)
        print(f"  k={k:>3}  hit@1cm={h:.4f}  allfold>base={ (pf > base_pf).all() }  "
              f"folds={[round(x,4) for x in pf]}")
        if best is None or h > best[1]:
            best = (k, h, pk)

    k_b, h_b, pk_b = best
    print(f"\nbest kNN: k={k_b} hit={h_b:.4f}")
    print("\n직교성 검증 (best kNN):")
    for name, other in [("accel_corrected", accel_corr), ("tree", tree)]:
        blend = 0.5 * pk_b + 0.5 * other
        print(f"  0.5*kNN + 0.5*{name:<15} hit@1cm = {hit(blend, target):.4f} "
              f"(kNN {h_b:.4f}, {name} {hit(other,target):.4f})")
    # 3자 블렌드
    tri = (pk_b + accel_corr + tree) / 3.0
    print(f"  (kNN+accel+tree)/3            hit@1cm = {hit(tri, target):.4f}")
    print(f"  0.5*tree+0.5*accel (기존 best) hit@1cm = {hit(0.5*tree+0.5*accel_corr, target):.4f}")

    # 가장 유리한 통합: accel 보정 '이후' 남은 잔차를 kNN으로 (트리 대체/보강 가능성)
    print("\nkNN on post-accel residual (트리 대체/보강 검증):")
    resid_post = target - accel_corr
    frame_resid_post = np.column_stack([
        np.sum(resid_post * along, axis=1),
        np.sum(resid_post * cross, axis=1),
        np.sum(resid_post * vert, axis=1),
    ])
    for k in [100, 200]:
        pk_post = knn_oof(feats, frame_resid_post, (along, cross, vert), accel_corr, fold, k)
        h = hit(pk_post, target)
        print(f"  accel + kNN_post(k={k})          hit@1cm = {h:.4f}")
        print(f"  0.5*(accel+kNN_post) + 0.5*tree   hit@1cm = "
              f"{hit(0.5*pk_post + 0.5*tree, target):.4f}")


if __name__ == "__main__":
    main()
