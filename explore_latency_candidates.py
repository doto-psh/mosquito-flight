"""Latency(time-scale) 후보 직교성 OOF 테스트 — 상대 노트북(PB 0.6822)의 latency family 검증.

배경: 공유 코드는 LiDAR/추적 지연을 'time_scale'로 외삽 시간축을 늘리거나 줄여 후보화한다.
  cand = p0 + d1*(v_scale*ts) + d2*... + par*(acc_scale*ts^2)*acc_par + perp*(...)*acc_perp + jerk*...
  (horizon=2 → v_scale=1, acc_scale=1)
나(accel 신호)는 이 축을 한 번도 보지 않았다. accel 신호 검증과 동일한 잣대로 새 직교 신호인지 본다.

판정 잣대 (accel 때와 동일):
  1) 전역 time_scale sweep: hit vs ts가 매끈한 봉우리인가, 봉우리가 ts=1과 유의하게 다른가.
  2) 전 5-fold 일관성: 최적 ts에서 모든 fold가 base보다 개선되는가.
  3) 직교성/오라클 headroom: accel_corr(검증된 새 base) 위에 latency 후보를 더했을 때
     per-sample 오라클이 얼마나 더 오르는가. headroom이 크고 선택이 예측 가능하면
     ③(정규화 selector)가 정당화된다. headroom이 미미하면 latency는 죽은 축이다.

누수 없는 OOF: fold별로 평가. 결정론적 후보라 라벨 튜닝이 없지만, oracle은 상한선임을 명시.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DT = 0.04
T = 0.08
G_PHYS = 0.5 * T**2
EPS = 1e-9
R_HIT = 0.01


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


def motion_terms(coords):
    """상대 노트북과 동일: p0, d1, d2, acc, jerk, acc_par, acc_perp."""
    p0 = coords[:, -1, :]
    d1 = coords[:, -1, :] - coords[:, -2, :]
    d2 = coords[:, -2, :] - coords[:, -3, :]
    d3 = coords[:, -3, :] - coords[:, -4, :]
    acc = d1 - d2
    prev_acc = d2 - d3
    jerk = acc - prev_acc
    tangent = d1 / (np.linalg.norm(d1, axis=1, keepdims=True) + EPS)
    acc_par = np.sum(acc * tangent, axis=1, keepdims=True) * tangent
    acc_perp = acc - acc_par
    return p0, d1, d2, acc, jerk, acc_par, acc_perp


def candidate(coords, d1c, par, perp, d2c=0.0, jerk_c=0.0, ts=1.0, horizon=2):
    """상대 노트북 make_candidates 한 후보 (시간축 ts 스케일 포함)."""
    p0, d1, d2, acc, jerk, acc_par, acc_perp = motion_terms(coords)
    v_scale = (horizon / 2.0) * ts
    a_scale = (horizon / 2.0) ** 2 * (ts ** 2)
    return (p0 + d1c * v_scale * d1 + d2c * v_scale * d2
            + par * a_scale * acc_par + perp * a_scale * acc_perp + jerk_c * a_scale * jerk)


def accel_corrected_base(coords):
    """내 검증된 새 base: recent_velocity_2step + G*a_along*along (last_k=3)."""
    p0 = coords[:, -1, :]
    d1 = coords[:, -1, :] - coords[:, -2, :]
    base = p0 + 2.0 * d1
    v = d1 / DT
    s = np.linalg.norm(v, axis=1, keepdims=True)
    adir = np.where(s > 1e-9, v / (s + 1e-12), np.array([1.0, 0.0, 0.0]))
    vel = (coords[:, 1:, :] - coords[:, :-1, :]) / DT
    seg = vel[:, -3:, :]
    proj = np.einsum("nkc,nc->nk", seg, adir)
    tk = (np.arange(3) - 2) * DT
    tk = tk - tk.mean()
    aa = (proj * tk).sum(axis=1) / (tk**2).sum()
    return base + (G_PHYS * aa)[:, None] * adir


def hit(pred, target, r=R_HIT):
    return float((np.linalg.norm(pred - target, axis=1) <= r).mean())


def per_fold(pred, target, fold):
    return np.array([hit(pred[fold == f], target[fold == f]) for f in sorted(np.unique(fold))])


def oracle(cands, target):
    """후보 스택 (n,k,3)에서 per-sample 최소거리 후보 선택 시 hit (상한선)."""
    err = np.linalg.norm(target[:, None, :] - cands, axis=2)
    best = err.min(axis=1)
    return float((best <= R_HIT).mean())


def main():
    df, coords, target, fold, tree = load()
    base = candidate(coords, 2.0, 0.0, 0.0)  # = recent_velocity_2step = p0_2d1
    accel = accel_corrected_base(coords)
    frenet_best = candidate(coords, 1.98, 0.96, -0.08)

    print("=== 단일 후보 hit@1cm (전역) ===")
    print(f"base (p0_2d1, recent_velocity_2step) = {hit(base, target):.4f}")
    print(f"accel_corrected (내 새 base)          = {hit(accel, target):.4f}")
    print(f"frenet_best (par0.96 perp-0.08)       = {hit(frenet_best, target):.4f}")
    print(f"tree (ExtraTrees)                     = {hit(tree, target):.4f}\n")

    # 1) time_scale sweep on frenet_best (latency 축)
    print("=== (1) time_scale sweep on frenet_best ===")
    ts_grid = np.round(np.arange(0.80, 1.211, 0.02), 3)
    best_ts, best_h = 1.0, hit(frenet_best, target)
    for ts in ts_grid:
        c = candidate(coords, 1.98, 0.96, -0.08, ts=ts)
        h = hit(c, target)
        mark = " <-- ts=1.0" if abs(ts - 1.0) < 1e-9 else ""
        if h > best_h:
            best_ts, best_h = ts, h
        print(f"  ts={ts:.2f}  hit={h:.4f}{mark}")
    print(f"  best ts={best_ts:.2f} hit={best_h:.4f}\n")

    # 2) 전 fold 일관성 at best_ts vs base, vs accel
    print("=== (2) 전 fold 일관성 (best_ts frenet vs accel_corr) ===")
    c_best = candidate(coords, 1.98, 0.96, -0.08, ts=best_ts)
    pf_b = per_fold(base, target, fold)
    pf_a = per_fold(accel, target, fold)
    pf_c = per_fold(c_best, target, fold)
    print(f"  base    folds={[round(x,4) for x in pf_b]}")
    print(f"  accel   folds={[round(x,4) for x in pf_a]}")
    print(f"  latency folds={[round(x,4) for x in pf_c]}  all>base={(pf_c>pf_b).all()} all>accel={(pf_c>pf_a).all()}\n")

    # 3) 오라클 headroom: latency 후보를 더하면 per-sample 선택 상한이 얼마나 오르나
    print("=== (3) 오라클 headroom (per-sample 선택 상한) ===")
    lat_ts = [0.85, 0.92, 1.0, 1.08, 1.15]
    lat_cands = [candidate(coords, 1.98, 0.96, -0.08, ts=ts) for ts in lat_ts]
    turn_cands = [
        candidate(coords, 1.98, 1.10, -0.20),  # turn neg
        candidate(coords, 1.98, 0.90, 0.20),   # turn pos
    ]

    def stk(lst):
        return np.stack(lst, axis=1)

    sets = {
        "base only": stk([base]),
        "base+accel": stk([base, accel]),
        "base+accel+frenet_best": stk([base, accel, frenet_best]),
        "base+accel+latency(5)": stk([base, accel] + lat_cands),
        "base+accel+latency+turn": stk([base, accel] + lat_cands + turn_cands),
        "+tree": stk([base, accel, tree] + lat_cands + turn_cands),
    }
    for name, cs in sets.items():
        print(f"  oracle[{name:<28}] = {oracle(cs, target):.4f}  (n_cand={cs.shape[1]})")

    # 직교성: accel 위 latency 단순 평균/블렌드가 도움 되나 (selector 없이)
    print("\n=== 직교성 빠른 체크 (selector 없이) ===")
    lat_mean = stk(lat_cands).mean(axis=1)
    print(f"  latency(5) 평균              hit={hit(lat_mean, target):.4f}")
    print(f"  0.5*accel + 0.5*frenet_best  hit={hit(0.5*accel+0.5*frenet_best, target):.4f}")
    print(f"  0.5*accel + 0.5*tree (기존)  hit={hit(0.5*accel+0.5*tree, target):.4f}")


if __name__ == "__main__":
    main()
