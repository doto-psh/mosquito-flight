"""Boundary-weighting 검증 (goal ①) — 상대 노트북(PB 0.6822)의 핵심 메트릭 정렬 기법.

아이디어: hit@1cm는 1cm 경계를 넘나드는 샘플에서만 점수가 바뀐다. 따라서 residual 학습 시
  - boundary 샘플(base 오차 err∈[low,high]=[0.007,0.017]) weight=1.0
  - easy 샘플(err<low) weight=0.20  (이미 hit, 건드릴 필요 적음)
  - far 샘플(err>high) weight=0.04  (어차피 회수 불가, 노이즈만 키움)
로 가중하면 모델 용량이 '경계 회수'에 집중되어 hit@1cm에 직접 정렬된다.

검증 설계 (누수 없는 5-fold OOF):
  base = frenet_best (현재 최강 결정론 0.6296).
  residual = target - base 를 Frenet local frame(t,n,b) 스칼라로 변환, cap=0.006로 제한.
  ExtraTrees가 local residual을 학습 → 재구성·cap 후 base에 더함.
  uniform weight vs boundary weight 만 바꿔 hit@1cm 비교. base 단독도 대조.
판정: boundary-weight가 (a) uniform을 넘고 (b) base(0.6296)를 전 fold에서 넘으면 양성.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from train_first_ml_model import feature_columns

EPS = 1e-9
R_HIT = 0.01
CAP = 0.006
LOW, HIGH, FAR_W = 0.007, 0.017, 0.04
HORIZON = 2.0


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


def frenet_best(coords):
    p0 = coords[:, -1, :]
    d1 = coords[:, -1, :] - coords[:, -2, :]
    d2 = coords[:, -2, :] - coords[:, -3, :]
    acc = d1 - d2
    tangent = d1 / (np.linalg.norm(d1, axis=1, keepdims=True) + EPS)
    acc_par = np.sum(acc * tangent, axis=1, keepdims=True) * tangent
    acc_perp = acc - acc_par
    return p0 + 1.98 * d1 + 0.96 * acc_par - 0.08 * acc_perp


def local_frame(coords):
    d1 = coords[:, -1, :] - coords[:, -2, :]
    d2 = coords[:, -2, :] - coords[:, -3, :]
    acc = d1 - d2
    t = d1 / (np.linalg.norm(d1, axis=1, keepdims=True) + EPS)
    acc_perp = acc - np.sum(acc * t, axis=1, keepdims=True) * t
    n_norm = np.linalg.norm(acc_perp, axis=1, keepdims=True)
    n = acc_perp / (n_norm + EPS)
    fb = np.zeros_like(n)
    ax = np.argmin(np.abs(t), axis=1)
    fb[np.arange(len(coords)), ax] = 1.0
    fb = fb - np.sum(fb * t, axis=1, keepdims=True) * t
    fb /= np.linalg.norm(fb, axis=1, keepdims=True) + EPS
    n = np.where(n_norm > 1e-6, n, fb)
    b = np.cross(t, n)
    b /= np.linalg.norm(b, axis=1, keepdims=True) + EPS
    speed = np.linalg.norm(d1, axis=1, keepdims=True)
    return t, n, b, speed


def to_local(vec, basis, scale):
    t, n, b = basis
    comp = np.stack([np.sum(vec * t, axis=1), np.sum(vec * n, axis=1), np.sum(vec * b, axis=1)], axis=1)
    return comp / (scale + EPS)


def from_local(local, basis, scale):
    t, n, b = basis
    return (local[:, 0:1] * t + local[:, 1:2] * n + local[:, 2:3] * b) * scale


def cap_vec(vec, cap):
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    return vec * np.minimum(1.0, cap / (norm + EPS))


def boundary_weights(err):
    w = np.full_like(err, FAR_W)
    w[err < LOW] = 0.20
    w[(err >= LOW) & (err <= HIGH)] = 1.0
    return w


def hit(pred, target):
    return float((np.linalg.norm(pred - target, axis=1) <= R_HIT).mean())


def per_fold(pred, target, fold):
    return np.array([hit(pred[fold == f], target[fold == f]) for f in sorted(np.unique(fold))])


def run(X, Yloc, base, basis, scale, fold, sample_w=None):
    """누수 없는 OOF: local residual 학습→재구성·cap→base+corr."""
    oof = np.zeros_like(base)
    for f in sorted(np.unique(fold)):
        tr, va = fold != f, fold == f
        m = ExtraTreesRegressor(n_estimators=400, max_depth=20, min_samples_leaf=4,
                                max_features=0.7, random_state=42, n_jobs=-1)
        m.fit(X[tr], Yloc[tr], sample_weight=None if sample_w is None else sample_w[tr])
        pred_loc = m.predict(X[va])
        corr = from_local(pred_loc, (basis[0][va], basis[1][va], basis[2][va]), scale[va])
        corr = cap_vec(corr, CAP)
        oof[va] = base[va] + corr
    return oof


def main():
    df, coords, target, fold = load()
    base = frenet_best(coords)
    t, n, b, speed = local_frame(coords)
    scale = np.maximum(speed * HORIZON, EPS)  # (n,1)

    resid = cap_vec(target - base, CAP)
    Yloc = to_local(resid, (t, n, b), scale)

    X = df[feature_columns(df)].to_numpy(dtype=float)
    err = np.linalg.norm(target - base, axis=1)
    bw = boundary_weights(err)

    print(f"base (frenet_best)           hit@1cm = {hit(base, target):.4f}")
    print(f"  boundary band [{LOW},{HIGH}] 비율 = {((err>=LOW)&(err<=HIGH)).mean():.3f}, "
          f"easy(<{LOW}) = {(err<LOW).mean():.3f}, far(>{HIGH}) = {(err>HIGH).mean():.3f}\n")

    uni = run(X, Yloc, base, (t, n, b), scale, fold, sample_w=None)
    bnd = run(X, Yloc, base, (t, n, b), scale, fold, sample_w=bw)

    pf_base = per_fold(base, target, fold)
    for name, pred in [("uniform-weight tree", uni), ("boundary-weight tree", bnd)]:
        pf = per_fold(pred, target, fold)
        print(f"{name:<24} hit@1cm = {hit(pred, target):.4f}  "
              f"all>base={(pf>pf_base).all()}  folds={[round(x,4) for x in pf]}")

    # 대조: boundary-weight를 기존 base(recent_velocity_2step)에도 적용해 일관성 확인
    print("\n(대조) base=recent_velocity_2step에서:")
    base2 = coords[:, -1, :] + 2.0 * (coords[:, -1, :] - coords[:, -2, :])
    resid2 = cap_vec(target - base2, CAP)
    Yloc2 = to_local(resid2, (t, n, b), scale)
    err2 = np.linalg.norm(target - base2, axis=1)
    bw2 = boundary_weights(err2)
    uni2 = run(X, Yloc2, base2, (t, n, b), scale, fold, sample_w=None)
    bnd2 = run(X, Yloc2, base2, (t, n, b), scale, fold, sample_w=bw2)
    print(f"  base2 hit={hit(base2,target):.4f}  uniform={hit(uni2,target):.4f}  boundary={hit(bnd2,target):.4f}")


if __name__ == "__main__":
    main()
