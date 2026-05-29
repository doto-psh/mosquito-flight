"""정규화 selector(argmax) 제출 생성 (goal ③).

OOF(explore_selector.py): soft 가중평균은 frenet+resid(0.6442)에 못 미치나, argmax(per-sample 단일
후보 선택)는 0.6443(결정론 8후보)/0.6464(+tree). hit@1cm은 후보 평균이 아니라 commit을 선호.
출력이 항상 '물리 후보 중 하나'(또는 tree)이므로 자유 회귀보다 전이가 안정적.

구조: 후보별 거리를 얕은 HistGBM(boundary-weight)로 예측 → 최소 예측거리 후보 선택.
full-train fit → test 예측. 결정론 후보군(primary)과 +tree 변형 둘 다 생성.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from explore_selector import (
    boundary_weights, build_candidates, context_features, R_HIT,
)


def coords_of(df):
    return np.stack(
        [np.stack([df[f"{axis}_t{t:02d}"].to_numpy(dtype=float) for t in range(11)], axis=1)
         for axis in ["x", "y", "z"]], axis=2)


def fit_predict_argmax(Ftr, Ctr, target, Fte, Cte):
    k = Ctr.shape[1]
    err = np.linalg.norm(target[:, None, :] - Ctr, axis=2)
    bw = boundary_weights(np.linalg.norm(target - Ctr[:, 1, :], axis=1))  # frenet_best 경계
    pred_err = np.zeros((Fte.shape[0], k))
    for c in range(k):
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3,
                                          l2_regularization=1.0, random_state=42)
        m.fit(Ftr, err[:, c], sample_weight=bw)
        pred_err[:, c] = m.predict(Fte)
    idx = np.argmin(pred_err, axis=1)
    return Cte[np.arange(len(idx)), idx], idx


def write(name, ids, pred, sample):
    pm = pd.DataFrame({"id": ids, "x": pred[:, 0], "y": pred[:, 1], "z": pred[:, 2]})
    out = pm.set_index("id").loc[sample["id"], ["x", "y", "z"]].reset_index()
    c = out[["x", "y", "z"]].to_numpy(dtype=float)
    if list(out.columns) != ["id", "x", "y", "z"] or not out["id"].equals(sample["id"]):
        raise ValueError("format/order invalid")
    if np.isnan(c).any() or np.isinf(c).any():
        raise ValueError("NaN/inf")
    out.to_csv(f"submissions/{name}", index=False)


def main():
    train = pd.read_parquet("artifacts/features/train_features.parquet")
    test = pd.read_parquet("artifacts/features/test_features.parquet")
    sample = pd.read_csv("data/sample_submission.csv")
    ctr, cte = coords_of(train), coords_of(test)
    target = train[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)

    names, Ctr = build_candidates(ctr)
    _, Cte = build_candidates(cte)
    Ftr, Fte = context_features(ctr), context_features(cte)

    pred, idx = fit_predict_argmax(Ftr, Ctr, target, Fte, Cte)
    write("submission_selector_argmax.csv", test["id"], pred, sample)
    dist = pd.Series(idx).value_counts().sort_index()
    print("submission_selector_argmax.csv (OOF 0.6443) 후보 선택 분포:")
    for i, cnt in dist.items():
        print(f"  {names[i]:<14} {cnt}")

    # +tree 변형
    tree_oof = train[["id"]].merge(
        pd.read_csv("artifacts/models/tree_models/oof_predictions.csv")[["id", "pred_x", "pred_y", "pred_z"]],
        on="id", how="left")[["pred_x", "pred_y", "pred_z"]].to_numpy(dtype=float)
    tree_test = pd.read_csv("submissions/submission_extratrees_residual_deeper.csv").set_index("id").loc[
        test["id"], ["x", "y", "z"]].to_numpy(dtype=float)
    CtrT = np.concatenate([Ctr, tree_oof[:, None, :]], axis=1)
    CteT = np.concatenate([Cte, tree_test[:, None, :]], axis=1)
    predT, idxT = fit_predict_argmax(Ftr, CtrT, target, Fte, CteT)
    write("submission_selector_argmax_tree.csv", test["id"], predT, sample)
    print("submission_selector_argmax_tree.csv (OOF 0.6464) 생성")


if __name__ == "__main__":
    main()
