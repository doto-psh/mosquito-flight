"""소규모 정규화 candidate selector (goal ③) — 노트북 PB 0.6822의 핵심 구조를 경량 재현.

과적합 방어 원리(내 기존 발견 '자유 selector는 과적합' 정조준):
  1) 출력은 물리 후보들의 convex combination(softmax 가중평균)으로 제한 → 자유 좌표 회귀 금지.
  2) rotation-invariant context feature만 사용(절대 좌표 X) → 위치 분포 이동에 강함.
  3) boundary-weight로 1cm 경계 샘플에 집중(메트릭 정렬).
  4) 얕은 학습기 + frenet_best prior 블렌드 → 거친 선택 억제.
  5) 누수 없는 5-fold OOF, 후보별 거리 예측 → softmax(-err/tau).

후보군: 결정론 물리 후보(base/frenet/latency/turn). tree 포함 변형도 비교(오라클 0.72).
판정: soft/argmax/prior-blend 중 frenet_best(0.6296)·frenet+resid(0.6442)를 넘고 전 fold 일관이면 양성.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

EPS = 1e-9
R_HIT = 0.01
LOW, HIGH, FAR_W = 0.007, 0.017, 0.04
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
    tree = df[["id"]].merge(
        pd.read_csv("artifacts/models/tree_models/oof_predictions.csv")[
            ["id", "pred_x", "pred_y", "pred_z"]], on="id", how="left"
    )[["pred_x", "pred_y", "pred_z"]].to_numpy(dtype=float)
    return df, coords, target, fold, tree


def motion(coords):
    p0 = coords[:, -1, :]
    d1 = coords[:, -1, :] - coords[:, -2, :]
    d2 = coords[:, -2, :] - coords[:, -3, :]
    d3 = coords[:, -3, :] - coords[:, -4, :]
    acc = d1 - d2
    jerk = acc - (d2 - d3)
    tangent = d1 / (np.linalg.norm(d1, axis=1, keepdims=True) + EPS)
    acc_par = np.sum(acc * tangent, axis=1, keepdims=True) * tangent
    acc_perp = acc - acc_par
    return p0, d1, d2, acc, jerk, acc_par, acc_perp, tangent


def cand(coords, d1c, par, perp, ts=1.0):
    p0, d1, d2, acc, jerk, acc_par, acc_perp, _ = motion(coords)
    return p0 + d1c * ts * d1 + par * ts**2 * acc_par + perp * ts**2 * acc_perp


def build_candidates(coords):
    specs = [
        ("base", 2.0, 0.0, 0.0, 1.0),
        ("frenet_best", 1.98, 0.96, -0.08, 1.0),
        ("frenet_par100", 1.98, 1.00, 0.00, 1.0),
        ("frenet_par090", 1.98, 0.90, 0.00, 1.0),
        ("lat_092", 1.98, 0.96, -0.08, 0.92),
        ("lat_108", 1.98, 0.96, -0.08, 1.08),
        ("turn_neg", 1.98, 1.10, -0.20, 1.0),
        ("turn_pos", 1.98, 0.90, 0.20, 1.0),
    ]
    names = [s[0] for s in specs]
    C = np.stack([cand(coords, d, p, q, ts) for _, d, p, q, ts in specs], axis=1)
    return names, C


def context_features(coords):
    """rotation-invariant 운동 특징."""
    p0, d1, d2, acc, jerk, acc_par, acc_perp, tang = motion(coords)
    sp = np.linalg.norm(d1, axis=1) / DT
    sp2 = np.linalg.norm(d2, axis=1) / DT
    vel = (coords[:, 1:, :] - coords[:, :-1, :]) / DT
    spseq = np.linalg.norm(vel, axis=2)
    apar = np.sum(acc * tang, axis=1)
    aperp = np.linalg.norm(acc_perp, axis=1)
    turn_cos = np.sum(d1 * d2, axis=1) / (np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1) + EPS)
    curv = np.linalg.norm(np.cross(d1, d2), axis=1) / (np.linalg.norm(d1, axis=1) ** 3 + EPS)
    feats = np.column_stack([
        sp, sp2, sp / (sp2 + EPS),
        np.linalg.norm(acc, axis=1), apar, aperp,
        apar / (sp + EPS), aperp / (sp + EPS),
        np.linalg.norm(jerk, axis=1),
        turn_cos, curv,
        spseq.mean(axis=1), spseq.max(axis=1), spseq[:, -1] - spseq[:, 0],
    ])
    return feats


def hit(pred, target):
    return float((np.linalg.norm(pred - target, axis=1) <= R_HIT).mean())


def per_fold(pred, target, fold):
    return np.array([hit(pred[fold == f], target[fold == f]) for f in sorted(np.unique(fold))])


def boundary_weights(err):
    w = np.full_like(err, FAR_W)
    w[err < LOW] = 0.20
    w[(err >= LOW) & (err <= HIGH)] = 1.0
    return w


def softmax(z, axis=1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def selector_oof(F, C, target, fold, tau=0.0045, max_depth=3, max_iter=200, l2=1.0):
    """후보별 거리를 얕은 HistGBM로 예측(boundary-weight)→softmax(-err/tau) 가중평균. 누수 없는 OOF."""
    n, k, _ = C.shape
    err = np.linalg.norm(target[:, None, :] - C, axis=2)  # (n,k)
    bw = boundary_weights(np.linalg.norm(target - C[:, 1, :], axis=1))  # frenet_best 기준 경계
    proba = np.zeros((n, k))
    for f in sorted(np.unique(fold)):
        tr, va = fold != f, fold == f
        for c in range(k):
            m = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.05,
                                              max_depth=max_depth, l2_regularization=l2,
                                              random_state=42)
            m.fit(F[tr], err[tr, c], sample_weight=bw[tr])
            proba[va, c] = m.predict(F[va])
    w = softmax(-proba / tau, axis=1)  # 거리 작을수록 큰 가중
    soft = np.einsum("nk,nkc->nc", w, C)
    argmax = C[np.arange(n), np.argmin(proba, axis=1)]
    return soft, argmax, w


def main():
    df, coords, target, fold, tree = load()
    names, C = build_candidates(coords)
    F = context_features(coords)
    fb = C[:, names.index("frenet_best"), :]

    err = np.linalg.norm(target[:, None, :] - C, axis=2)
    oracle = float((err.min(axis=1) <= R_HIT).mean())
    print(f"후보군 {names}")
    print(f"단일 best(frenet_best)={hit(fb,target):.4f}  oracle(결정론 {C.shape[1]}후보)={oracle:.4f}")
    Ct = np.concatenate([C, tree[:, None, :]], axis=1)
    err_t = np.linalg.norm(target[:, None, :] - Ct, axis=2)
    print(f"oracle(+tree)={float((err_t.min(axis=1)<=R_HIT).mean()):.4f}\n")

    pf_fb = per_fold(fb, target, fold)
    for tau in [0.002, 0.0045, 0.008]:
        soft, argmax, w = selector_oof(F, C, target, fold, tau=tau)
        # prior blend: selector soft를 frenet_best와 섞어 거친 선택 억제
        for pw in [0.0, 0.3]:
            blended = (1 - pw) * soft + pw * fb
            pf = per_fold(blended, target, fold)
            tag = f"soft(tau={tau}) prior={pw}"
            print(f"  {tag:<26} hit={hit(blended,target):.4f}  all>frenet={(pf>pf_fb).all()}")
        print(f"  argmax(tau={tau})            hit={hit(argmax,target):.4f}")
    print()

    # tree 포함 후보군 (오라클 0.72)
    print("=== tree 포함 후보군 ===")
    namesT = names + ["tree"]
    soft, argmax, w = selector_oof(F, Ct, target, fold, tau=0.0045)
    pf = per_fold(soft, target, fold)
    print(f"  soft(+tree, tau=0.0045)   hit={hit(soft,target):.4f}  all>frenet={(pf>pf_fb).all()}")
    print(f"  argmax(+tree)             hit={hit(argmax,target):.4f}")
    blended = 0.7 * soft + 0.3 * fb
    print(f"  0.7*soft+0.3*frenet       hit={hit(blended,target):.4f}")


if __name__ == "__main__":
    main()
