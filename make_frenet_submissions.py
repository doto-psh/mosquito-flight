"""Frenet 후보 기반 제출 생성 — 상대 노트북(PB 0.6822)의 frenet_best 후보가
내 모든 결정론/블렌드 후보를 OOF에서 능가(0.6296)함을 확인하고 제출 후보로 생성.

후보 정의(상대 노트북 make_candidates와 동일, horizon=2):
  pred = p0 + d1c*d1 + par*acc_par + perp*acc_perp
  acc = d1 - d2, acc_par = (acc·tangent)tangent, acc_perp = acc - acc_par.

생성:
1. submission_frenet_best.csv  : par0.96 perp-0.08 d1=1.98 (단일 후보 OOF 0.6296, 최강 결정론).
2. submission_frenet_par100.csv: par1.00 perp0.00 d1=1.98 (OOF 0.6283, 더 단순/보수적).

모두 결정론(라벨 튜닝 없음, 계수는 물리 후보 설계값) → 전이율 높을 것으로 기대.
sample_submission의 id 순서/컬럼 유지, NaN/inf 검증.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EPS = 1e-9


def coords_from_features(df: pd.DataFrame) -> np.ndarray:
    return np.stack(
        [np.stack([df[f"{axis}_t{t:02d}"].to_numpy(dtype=float) for t in range(11)], axis=1)
         for axis in ["x", "y", "z"]], axis=2)


def frenet_candidate(coords: np.ndarray, d1c: float, par: float, perp: float) -> np.ndarray:
    p0 = coords[:, -1, :]
    d1 = coords[:, -1, :] - coords[:, -2, :]
    d2 = coords[:, -2, :] - coords[:, -3, :]
    acc = d1 - d2
    tangent = d1 / (np.linalg.norm(d1, axis=1, keepdims=True) + EPS)
    acc_par = np.sum(acc * tangent, axis=1, keepdims=True) * tangent
    acc_perp = acc - acc_par
    return p0 + d1c * d1 + par * acc_par + perp * acc_perp


def make_submission(sample: pd.DataFrame, test_ids: pd.Series, pred: np.ndarray) -> pd.DataFrame:
    pm = pd.DataFrame({"id": test_ids, "x": pred[:, 0], "y": pred[:, 1], "z": pred[:, 2]})
    ordered = pm.set_index("id").loc[sample["id"], ["x", "y", "z"]].reset_index()
    out = sample.copy()
    out[["x", "y", "z"]] = ordered[["x", "y", "z"]].to_numpy(dtype=float)
    return out


def validate(name: str, sub: pd.DataFrame, sample: pd.DataFrame) -> None:
    if list(sub.columns) != ["id", "x", "y", "z"]:
        raise ValueError(f"{name}: bad columns {list(sub.columns)}")
    if not sub["id"].equals(sample["id"]):
        raise ValueError(f"{name}: id order differs from sample.")
    c = sub[["x", "y", "z"]].to_numpy(dtype=float)
    if np.isnan(c).any() or np.isinf(c).any():
        raise ValueError(f"{name}: NaN/inf present.")


def main() -> None:
    test = pd.read_parquet("artifacts/features/test_features.parquet")
    sample = pd.read_csv("data/sample_submission.csv")
    if set(test["id"]) != set(sample["id"]):
        raise ValueError("test feature ids != sample submission ids")
    coords = coords_from_features(test)

    candidates = {
        "submission_frenet_best.csv": frenet_candidate(coords, 1.98, 0.96, -0.08),
        "submission_frenet_par100.csv": frenet_candidate(coords, 1.98, 1.00, 0.00),
    }
    outdir = Path("submissions")
    for name, pred in candidates.items():
        sub = make_submission(sample, test["id"], pred)
        validate(name, sub, sample)
        sub.to_csv(outdir / name, index=False)
        mag = np.linalg.norm(pred - coords[:, -1, :], axis=1)
        print(f"wrote {name}  step_mag mean={mag.mean():.4f} p95={np.quantile(mag,0.95):.4f}")


if __name__ == "__main__":
    main()
