"""frenet_best base + boundary-weighted capped local-frame residual tree 제출 생성.

OOF 검증(explore_boundary_weighting.py): frenet_best(0.6296) → +residual tree 0.6427(uniform)
→ 0.6442(boundary-weight). 역대 최고 OOF. 전 fold에서 base 상회.
구조(노트북 PB 0.6822 원리): 강한 물리 base 위에 Frenet local frame의 capped tiny correction만 학습.

full-train fit → test 예측. 결정론 base가 안전 floor, 잔차는 cap=0.006로 제한.
sample_submission id 순서/컬럼 유지, NaN/inf 검증.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from explore_boundary_weighting import (
    CAP, EPS, HORIZON, boundary_weights, cap_vec, feature_columns,
    frenet_best, from_local, local_frame, to_local,
)


def coords_of(df):
    return np.stack(
        [np.stack([df[f"{axis}_t{t:02d}"].to_numpy(dtype=float) for t in range(11)], axis=1)
         for axis in ["x", "y", "z"]], axis=2)


def main():
    train = pd.read_parquet("artifacts/features/train_features.parquet")
    test = pd.read_parquet("artifacts/features/test_features.parquet")
    sample = pd.read_csv("data/sample_submission.csv")
    if set(test["id"]) != set(sample["id"]):
        raise ValueError("test ids != sample ids")

    cols = feature_columns(train)
    ctr, cte = coords_of(train), coords_of(test)
    target = train[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)

    base_tr, base_te = frenet_best(ctr), frenet_best(cte)
    t, n, b, speed = local_frame(ctr)
    scale = np.maximum(speed * HORIZON, EPS)
    tt, nn, bb, spd_te = local_frame(cte)
    scale_te = np.maximum(spd_te * HORIZON, EPS)

    resid = cap_vec(target - base_tr, CAP)
    Yloc = to_local(resid, (t, n, b), scale)
    err = np.linalg.norm(target - base_tr, axis=1)
    bw = boundary_weights(err)

    Xtr = train[cols].to_numpy(dtype=float)
    Xte = test[cols].to_numpy(dtype=float)

    m = ExtraTreesRegressor(n_estimators=400, max_depth=20, min_samples_leaf=4,
                            max_features=0.7, random_state=42, n_jobs=-1)
    m.fit(Xtr, Yloc, sample_weight=bw)
    pred_loc = m.predict(Xte)
    corr = cap_vec(from_local(pred_loc, (tt, nn, bb), scale_te), CAP)
    pred = base_te + corr

    pm = pd.DataFrame({"id": test["id"], "x": pred[:, 0], "y": pred[:, 1], "z": pred[:, 2]})
    out = pm.set_index("id").loc[sample["id"], ["x", "y", "z"]].reset_index()
    if list(out.columns) != ["id", "x", "y", "z"] or not out["id"].equals(sample["id"]):
        raise ValueError("submission format/order invalid")
    c = out[["x", "y", "z"]].to_numpy(dtype=float)
    if np.isnan(c).any() or np.isinf(c).any():
        raise ValueError("NaN/inf present")
    out.to_csv("submissions/submission_frenet_resid_boundary.csv", index=False)
    print(f"wrote submission_frenet_resid_boundary.csv  (OOF hit@1cm=0.6442)")
    print(f"corr mag mean={np.linalg.norm(corr,axis=1).mean():.5f} p95={np.quantile(np.linalg.norm(corr,axis=1),0.95):.5f}")


if __name__ == "__main__":
    main()
