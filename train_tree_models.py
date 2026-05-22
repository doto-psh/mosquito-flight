from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

from eda_report import table_markdown
from train_first_ml_model import baseline_predictions, calculate_errors, feature_columns
from validation_strategy import SPLIT_COLUMNS, metric_row


TARGET_SPECS = {
    "target_residual_recent_velocity_2step": {
        "target_cols": [
            "target_residual_recent_velocity_2step_x",
            "target_residual_recent_velocity_2step_y",
            "target_residual_recent_velocity_2step_z",
        ],
        "base_cols": [
            "recent_velocity_2step_pred_x",
            "recent_velocity_2step_pred_y",
            "recent_velocity_2step_pred_z",
        ],
    },
    "target_delta_last": {
        "target_cols": ["target_delta_x", "target_delta_y", "target_delta_z"],
        "base_cols": ["last_x", "last_y", "last_z"],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and validate tree-based models.")
    parser.add_argument(
        "--feature-path",
        type=Path,
        default=Path("artifacts/features/train_features.parquet"),
    )
    parser.add_argument(
        "--split-path",
        type=Path,
        default=Path("artifacts/validation/split_assignments.parquet"),
    )
    parser.add_argument(
        "--ridge-comparison-path",
        type=Path,
        default=Path("reports/first_ml_model/baseline_comparison.csv"),
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("artifacts/models/tree_models"),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports/tree_models"),
    )
    parser.add_argument("--primary-split", default="random_kfold")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    return parser.parse_args()


def model_configs(seed: int, n_jobs: int) -> list[dict[str, object]]:
    return [
        {
            "name": "extratrees_residual_regularized",
            "target_type": "target_residual_recent_velocity_2step",
            "model": ExtraTreesRegressor(
                n_estimators=500,
                max_depth=12,
                min_samples_leaf=8,
                max_features=0.7,
                random_state=seed,
                n_jobs=n_jobs,
            ),
        },
        {
            "name": "extratrees_residual_deeper",
            "target_type": "target_residual_recent_velocity_2step",
            "model": ExtraTreesRegressor(
                n_estimators=500,
                max_depth=20,
                min_samples_leaf=4,
                max_features=0.7,
                random_state=seed,
                n_jobs=n_jobs,
            ),
        },
        {
            "name": "extratrees_delta_regularized",
            "target_type": "target_delta_last",
            "model": ExtraTreesRegressor(
                n_estimators=500,
                max_depth=12,
                min_samples_leaf=8,
                max_features=0.7,
                random_state=seed,
                n_jobs=n_jobs,
            ),
        },
        {
            "name": "randomforest_residual_regularized",
            "target_type": "target_residual_recent_velocity_2step",
            "model": RandomForestRegressor(
                n_estimators=400,
                max_depth=14,
                min_samples_leaf=6,
                max_features=0.7,
                random_state=seed,
                n_jobs=n_jobs,
            ),
        },
    ]


def validate_inputs(features: pd.DataFrame, splits: pd.DataFrame, primary_split: str) -> None:
    if len(features) != 10000:
        raise ValueError(f"Expected 10000 feature rows, got {len(features)}.")
    if len(splits) != 10000:
        raise ValueError(f"Expected 10000 split rows, got {len(splits)}.")
    if primary_split not in splits.columns:
        raise ValueError(f"Missing split column: {primary_split}")
    if set(features["id"]) != set(splits["id"]):
        raise ValueError("Feature ids and split ids do not match.")


def final_prediction(df: pd.DataFrame, target_type: str, predicted_target: np.ndarray) -> np.ndarray:
    base_cols = TARGET_SPECS[target_type]["base_cols"]
    return df[base_cols].to_numpy(dtype=float) + predicted_target


def summarize_prediction(
    model_name: str,
    pred: np.ndarray,
    target: np.ndarray,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {"model": model_name}
    if extra:
        row.update(extra)
    row.update(metric_row(pd.Series(calculate_errors(pred, target))))
    return row


def make_prediction_frame(
    df: pd.DataFrame,
    pred: np.ndarray,
    model_name: str,
    target_type: str,
) -> pd.DataFrame:
    target = df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    err = pred - target
    baseline_error = calculate_errors(baseline_predictions(df)["recent_velocity_2step"], target)
    error_3d = calculate_errors(pred, target)
    return pd.DataFrame(
        {
            "id": df["id"],
            "model": model_name,
            "target_type": target_type,
            "pred_x": pred[:, 0],
            "pred_y": pred[:, 1],
            "pred_z": pred[:, 2],
            "target_x": target[:, 0],
            "target_y": target[:, 1],
            "target_z": target[:, 2],
            "err_x": err[:, 0],
            "err_y": err[:, 1],
            "err_z": err[:, 2],
            "error_3d": error_3d,
            "baseline_recent_velocity_error_3d": baseline_error,
            "improvement_vs_recent_velocity": baseline_error - error_3d,
            "recent_speed_3d": df["recent_speed_3d"],
            "last_x": df["last_x"],
            "last_y": df["last_y"],
            "last_z": df["last_z"],
            "target_distance_from_last": df["target_distance_from_last"],
        }
    )


def clone_model(model: object, seed: int, n_jobs: int) -> object:
    params = model.get_params()
    if "random_state" in params:
        params["random_state"] = seed
    if "n_jobs" in params:
        params["n_jobs"] = n_jobs
    return model.__class__(**params)


def run_oof(
    df: pd.DataFrame,
    splits: pd.DataFrame,
    feature_cols: list[str],
    config: dict[str, object],
    primary_split: str,
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    target_type = str(config["target_type"])
    x = df[feature_cols].to_numpy(dtype=float)
    y = df[TARGET_SPECS[target_type]["target_cols"]].to_numpy(dtype=float)
    fold_values = splits[primary_split].to_numpy()
    oof_target_pred = np.zeros((len(df), 3), dtype=float)
    fold_rows = []

    for fold in sorted(np.unique(fold_values)):
        valid_mask = fold_values == fold
        train_mask = ~valid_mask
        model = clone_model(config["model"], seed, n_jobs)
        model.fit(x[train_mask], y[train_mask])
        oof_target_pred[valid_mask] = model.predict(x[valid_mask])

        valid_df = df.loc[valid_mask].reset_index(drop=True)
        valid_pred = final_prediction(valid_df, target_type, oof_target_pred[valid_mask])
        valid_target = valid_df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
        fold_rows.append(
            summarize_prediction(
                str(config["name"]),
                valid_pred,
                valid_target,
                {
                    "target_type": target_type,
                    "fold": int(fold),
                },
            )
        )

    return final_prediction(df, target_type, oof_target_pred), pd.DataFrame(fold_rows)


def stress_summary(prediction_frame: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    joined = prediction_frame[["id", "model", "error_3d"]].merge(
        splits, on="id", how="left", validate="one_to_one"
    )
    rows = []
    for split_name in SPLIT_COLUMNS:
        for (model_name, fold), group in joined.groupby(["model", split_name]):
            row = {"model": model_name, "split_name": split_name, "fold": int(fold)}
            row.update(metric_row(group["error_3d"]))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["model", "split_name", "fold"]).reset_index(drop=True)


def improvement_summary(prediction_frame: pd.DataFrame) -> pd.DataFrame:
    improved = prediction_frame["improvement_vs_recent_velocity"] > 0
    return pd.DataFrame(
        [
            {
                "model": prediction_frame["model"].iloc[0],
                "improved_count": int(improved.sum()),
                "worsened_count": int((~improved).sum()),
                "improved_rate": float(improved.mean()),
                "mean_improvement": float(prediction_frame["improvement_vs_recent_velocity"].mean()),
                "median_improvement": float(
                    prediction_frame["improvement_vs_recent_velocity"].median()
                ),
            }
        ]
    )


def validate_outputs(oof: pd.DataFrame, feature_count: int) -> None:
    if len(oof) != 10000:
        raise ValueError(f"Expected 10000 OOF rows, got {len(oof)}.")
    if feature_count != 218:
        raise ValueError(f"Expected 218 feature columns, got {feature_count}.")
    numeric = oof.drop(columns=["id", "model", "target_type"]).to_numpy(dtype=float)
    if np.isnan(numeric).any() or np.isinf(numeric).any():
        raise ValueError("OOF predictions contain NaN or inf values.")


def feature_importance(model: object, feature_cols: list[str]) -> pd.DataFrame:
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return pd.DataFrame(columns=["feature", "importance"])
    return (
        pd.DataFrame({"feature": feature_cols, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def write_summary(
    report_dir: Path,
    cv_summary: pd.DataFrame,
    baseline_comparison: pd.DataFrame,
    fold_summary: pd.DataFrame,
    stress: pd.DataFrame,
    improvement: pd.DataFrame,
    importance: pd.DataFrame,
    top_errors: pd.DataFrame,
) -> None:
    best = cv_summary.iloc[0]
    best_name = best["model"]
    best_folds = fold_summary[fold_summary["model"] == best_name]
    speed_stress = stress[
        (stress["model"] == best_name) & (stress["split_name"] == "recent_speed_quantile")
    ]
    lines = [
        "# Tree-Based Models",
        "",
        f"- best_model: `{best_name}`",
        f"- best_target_type: `{best['target_type']}`",
        f"- best_mean_error: {best['mean_error']:.6f} m",
        "",
        "## CV Summary",
        table_markdown(cv_summary, include_index=False),
        "",
        "## Baseline Comparison",
        table_markdown(baseline_comparison, include_index=False),
        "",
        "## Best Model Fold Summary",
        table_markdown(best_folds, include_index=False),
        "",
        "## Best Model Recent Speed Stress",
        table_markdown(speed_stress, include_index=False),
        "",
        "## Improvement Summary",
        table_markdown(improvement, include_index=False),
        "",
        "## Top Feature Importance",
        table_markdown(importance.head(50), include_index=False),
        "",
        "## Top Errors",
        table_markdown(top_errors.head(20), include_index=False),
        "",
    ]
    (report_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def append_results(
    results_path: Path,
    cv_summary: pd.DataFrame,
    baseline_comparison: pd.DataFrame,
    stress: pd.DataFrame,
    importance: pd.DataFrame,
) -> None:
    best = cv_summary.iloc[0]
    recent = baseline_comparison.loc[
        baseline_comparison["model"] == "baseline_recent_velocity_2step"
    ].iloc[0]
    ridge = baseline_comparison.loc[baseline_comparison["model"] == "best_ridge"].iloc[0]
    best_row = baseline_comparison.loc[baseline_comparison["model"] == best["model"]].iloc[0]
    speed_stress = stress[
        (stress["model"] == best["model"]) & (stress["split_name"] == "recent_speed_quantile")
    ]
    worst_speed = speed_stress.loc[speed_stress["mean_error"].idxmax()]
    top_features = ", ".join(importance.head(5)["feature"].tolist())
    lines = [
        "",
        "## 2026-05-22: Tree-Based Models",
        "",
        "### 실행",
        "",
        "```bash",
        "uv run python train_tree_models.py",
        "```",
        "",
        "주요 산출물:",
        "",
        "- `artifacts/models/tree_models/model.joblib`",
        "- `artifacts/models/tree_models/model_metadata.json`",
        "- `artifacts/models/tree_models/oof_predictions.csv`",
        "- `reports/tree_models/cv_summary.csv`",
        "- `reports/tree_models/baseline_comparison.csv`",
        "- `reports/tree_models/stress_split_summary.csv`",
        "- `reports/tree_models/feature_importance.csv`",
        "- `reports/tree_models/summary.md`",
        "",
        "### 결과",
        "",
        f"- best tree model: `{best['model']}`",
        f"- best target formulation: `{best['target_type']}`",
        f"- best tree mean error: `{best_row['mean_error']:.6f} m`",
        f"- `recent_velocity_2step` mean error: `{recent['mean_error']:.6f} m`",
        f"- best Ridge mean error: `{ridge['mean_error']:.6f} m`",
        f"- best tree p95/p99: `{best_row['p95_error']:.6f}` / `{best_row['p99_error']:.6f}`",
        f"- best tree hit@5cm: `{best_row['hit_rate_0.05m']:.4f}`",
        f"- recent speed stress worst fold: `{int(worst_speed['fold'])}` / mean `{worst_speed['mean_error']:.6f} m`",
        f"- top feature importance: {top_features}",
        "",
        "### 해석",
        "",
        "- Tree model은 baseline residual의 비선형 패턴을 학습할 수 있는지 확인하기 위한 단계다.",
        "- 평균 error가 `recent_velocity_2step`보다 낮으면 tree residual 보정이 실전 후보가 된다.",
        "- 평균이 낮지 않더라도 p95/p99와 hit@5cm가 개선된다면 ensemble/postprocessing 후보로 유지할 수 있다.",
        "- feature importance는 다음 단계에서 어떤 운동량 feature가 실제로 유용한지 판단하는 근거로 사용한다.",
    ]
    with results_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def main() -> None:
    args = parse_args()
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    print("# Tree-based models")
    print(f"feature_path: {args.feature_path}")
    print(f"split_path: {args.split_path}")

    features = pd.read_parquet(args.feature_path)
    splits = pd.read_parquet(args.split_path)
    validate_inputs(features, splits, args.primary_split)
    splits = features[["id"]].merge(splits, on="id", how="left", validate="one_to_one")
    feature_cols = feature_columns(features)
    target = features[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)

    cv_rows = []
    fold_frames = []
    prediction_frames: dict[str, pd.DataFrame] = {}
    configs = model_configs(args.seed, args.n_jobs)

    for config in configs:
        print(f"running: {config['name']}")
        pred, fold_summary = run_oof(
            features,
            splits,
            feature_cols,
            config,
            args.primary_split,
            args.seed,
            args.n_jobs,
        )
        cv_rows.append(
            summarize_prediction(
                str(config["name"]),
                pred,
                target,
                {"target_type": str(config["target_type"])},
            )
        )
        fold_frames.append(fold_summary)
        prediction_frames[str(config["name"])] = make_prediction_frame(
            features,
            pred,
            str(config["name"]),
            str(config["target_type"]),
        )

    cv_summary = pd.DataFrame(cv_rows).sort_values("mean_error").reset_index(drop=True)
    fold_summary = pd.concat(fold_frames, ignore_index=True)
    best_name = str(cv_summary.iloc[0]["model"])
    best_config = next(config for config in configs if config["name"] == best_name)
    best_oof = prediction_frames[best_name]
    validate_outputs(best_oof, len(feature_cols))

    baseline_rows = []
    for name, pred in baseline_predictions(features).items():
        baseline_rows.append(
            summarize_prediction(
                f"baseline_{name}",
                pred,
                target,
                {"target_type": "baseline"},
            )
        )
    ridge_path = args.ridge_comparison_path
    if ridge_path.exists():
        ridge = pd.read_csv(ridge_path)
        ridge_best = ridge.loc[ridge["model"] == "best_ridge"].iloc[0].to_dict()
        baseline_rows.append(ridge_best)
    baseline_rows.append(
        summarize_prediction(best_name, best_oof[["pred_x", "pred_y", "pred_z"]].to_numpy(), target, {"target_type": best_config["target_type"]})
    )
    baseline_comparison = (
        pd.DataFrame(baseline_rows)
        .sort_values("mean_error")
        .reset_index(drop=True)
    )

    stress = stress_summary(best_oof, splits)
    improvement = improvement_summary(best_oof)
    top_errors = best_oof.sort_values("error_3d", ascending=False).head(100)

    final_model = clone_model(best_config["model"], args.seed, args.n_jobs)
    y_full = features[TARGET_SPECS[str(best_config["target_type"])]["target_cols"]].to_numpy(
        dtype=float
    )
    final_model.fit(features[feature_cols].to_numpy(dtype=float), y_full)
    importance = feature_importance(final_model, feature_cols)

    metadata = {
        "model": best_name,
        "target_type": str(best_config["target_type"]),
        "seed": args.seed,
        "primary_split": args.primary_split,
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        "cv_mean_error": float(cv_summary.iloc[0]["mean_error"]),
        "cv_p95_error": float(cv_summary.iloc[0]["p95_error"]),
        "cv_p99_error": float(cv_summary.iloc[0]["p99_error"]),
        "baseline_recent_velocity_2step_mean_error": float(
            baseline_comparison.loc[
                baseline_comparison["model"] == "baseline_recent_velocity_2step",
                "mean_error",
            ].iloc[0]
        ),
    }

    joblib.dump(final_model, args.artifact_dir / "model.joblib")
    (args.artifact_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    best_oof.to_csv(args.artifact_dir / "oof_predictions.csv", index=False)
    cv_summary.to_csv(args.report_dir / "cv_summary.csv", index=False)
    fold_summary.to_csv(args.report_dir / "fold_summary.csv", index=False)
    baseline_comparison.to_csv(args.report_dir / "baseline_comparison.csv", index=False)
    stress.to_csv(args.report_dir / "stress_split_summary.csv", index=False)
    improvement.to_csv(args.report_dir / "improvement_summary.csv", index=False)
    importance.to_csv(args.report_dir / "feature_importance.csv", index=False)
    top_errors.to_csv(args.report_dir / "top_errors.csv", index=False)
    write_summary(
        args.report_dir,
        cv_summary,
        baseline_comparison,
        fold_summary,
        stress,
        improvement,
        importance,
        top_errors,
    )
    append_results(Path("results.md"), cv_summary, baseline_comparison, stress, importance)

    print("\n## CV summary")
    print(cv_summary.round(6).to_string(index=False))
    print("\n## Baseline comparison")
    print(baseline_comparison.round(6).to_string(index=False))
    print("\n## Top feature importance")
    print(importance.head(20).round(6).to_string(index=False))
    print(f"\nWrote model artifacts to: {args.artifact_dir}")
    print(f"Wrote reports to: {args.report_dir}")


if __name__ == "__main__":
    main()
