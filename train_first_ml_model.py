from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eda_report import table_markdown
from validation_strategy import HIT_THRESHOLDS, SPLIT_COLUMNS, metric_row


ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
TARGET_SPECS = {
    "target_position": {
        "target_cols": ["target_x", "target_y", "target_z"],
        "base_cols": None,
    },
    "target_delta_last": {
        "target_cols": ["target_delta_x", "target_delta_y", "target_delta_z"],
        "base_cols": ["last_x", "last_y", "last_z"],
    },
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
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and validate the first Ridge regression model."
    )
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
        "--artifact-dir",
        type=Path,
        default=Path("artifacts/models/first_ml_model"),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports/first_ml_model"),
    )
    parser.add_argument("--primary-split", default="random_kfold")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col != "id" and not col.startswith("target_")]


def ensure_valid_inputs(features: pd.DataFrame, splits: pd.DataFrame, primary_split: str) -> None:
    if len(features) != 10000:
        raise ValueError(f"Expected 10000 feature rows, got {len(features)}.")
    if len(splits) != 10000:
        raise ValueError(f"Expected 10000 split rows, got {len(splits)}.")
    if primary_split not in splits.columns:
        raise ValueError(f"Missing primary split column: {primary_split}")
    if features["id"].duplicated().any():
        raise ValueError("Features contain duplicate ids.")
    if splits["id"].duplicated().any():
        raise ValueError("Splits contain duplicate ids.")
    missing = set(features["id"]) ^ set(splits["id"])
    if missing:
        raise ValueError("Feature ids and split ids do not match.")


def make_model(alpha: float) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )


def final_prediction(df: pd.DataFrame, target_type: str, predicted_target: np.ndarray) -> np.ndarray:
    base_cols = TARGET_SPECS[target_type]["base_cols"]
    if base_cols is None:
        return predicted_target
    return df[base_cols].to_numpy(dtype=float) + predicted_target


def calculate_errors(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred - target, axis=1)


def summarize_prediction(
    name: str,
    pred: np.ndarray,
    target: np.ndarray,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    errors = pd.Series(calculate_errors(pred, target))
    row: dict[str, object] = {"model": name}
    if extra:
        row.update(extra)
    row.update(metric_row(errors))
    return row


def run_oof(
    df: pd.DataFrame,
    splits: pd.DataFrame,
    feature_cols: list[str],
    target_type: str,
    alpha: float,
    primary_split: str,
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    joined = df[["id"]].merge(splits[["id", primary_split]], on="id", how="left")
    if joined[primary_split].isna().any():
        raise ValueError("Some rows are missing primary split assignments.")

    x = df[feature_cols].to_numpy(dtype=float)
    y = df[TARGET_SPECS[target_type]["target_cols"]].to_numpy(dtype=float)
    oof_target_pred = np.zeros((len(df), 3), dtype=float)
    fold_rows = []

    for fold in sorted(joined[primary_split].unique()):
        valid_mask = joined[primary_split].to_numpy() == fold
        train_mask = ~valid_mask
        model = make_model(alpha)
        model.fit(x[train_mask], y[train_mask])
        oof_target_pred[valid_mask] = model.predict(x[valid_mask])

        valid_df = df.loc[valid_mask].reset_index(drop=True)
        valid_pred = final_prediction(valid_df, target_type, oof_target_pred[valid_mask])
        valid_target = valid_df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
        fold_rows.append(
            summarize_prediction(
                "ridge",
                valid_pred,
                valid_target,
                {
                    "target_type": target_type,
                    "alpha": alpha,
                    "fold": int(fold),
                    "seed": seed,
                },
            )
        )

    oof_pred = final_prediction(df, target_type, oof_target_pred)
    return oof_pred, pd.DataFrame(fold_rows)


def baseline_predictions(df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "recent_velocity_2step": df[
            [
                "recent_velocity_2step_pred_x",
                "recent_velocity_2step_pred_y",
                "recent_velocity_2step_pred_z",
            ]
        ].to_numpy(dtype=float),
        "damped_velocity": df[
            [
                "damped_velocity_pred_x",
                "damped_velocity_pred_y",
                "damped_velocity_pred_z",
            ]
        ].to_numpy(dtype=float),
    }


def make_prediction_frame(
    df: pd.DataFrame,
    pred: np.ndarray,
    model_name: str,
    target_type: str,
    alpha: float,
) -> pd.DataFrame:
    target = df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    err = pred - target
    baseline_error = calculate_errors(
        baseline_predictions(df)["recent_velocity_2step"],
        target,
    )
    error_3d = calculate_errors(pred, target)
    return pd.DataFrame(
        {
            "id": df["id"],
            "model": model_name,
            "target_type": target_type,
            "alpha": alpha,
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


def stress_summary(
    prediction_frame: pd.DataFrame,
    splits: pd.DataFrame,
    model_label: str,
) -> pd.DataFrame:
    joined = prediction_frame[["id", "error_3d"]].merge(splits, on="id", how="left")
    rows = []
    for split_name in SPLIT_COLUMNS:
        for fold, group in joined.groupby(split_name):
            row = {
                "model": model_label,
                "split_name": split_name,
                "fold": int(fold),
            }
            row.update(metric_row(group["error_3d"]))
            rows.append(row)
    return pd.DataFrame(rows)


def validate_outputs(oof: pd.DataFrame, feature_count: int) -> None:
    if len(oof) != 10000:
        raise ValueError(f"Expected 10000 OOF rows, got {len(oof)}.")
    if feature_count != 218:
        raise ValueError(f"Expected 218 feature columns, got {feature_count}.")
    numeric = oof.drop(columns=["id", "model", "target_type"]).to_numpy(dtype=float)
    if np.isnan(numeric).any():
        raise ValueError("OOF predictions contain NaN values.")
    if np.isinf(numeric).any():
        raise ValueError("OOF predictions contain inf values.")


def write_summary(
    report_dir: Path,
    cv_summary: pd.DataFrame,
    baseline_comparison: pd.DataFrame,
    fold_summary: pd.DataFrame,
    stress: pd.DataFrame,
    top_errors: pd.DataFrame,
) -> None:
    best = cv_summary.iloc[0]
    selected_fold_summary = fold_summary[
        (fold_summary["target_type"] == best["target_type"])
        & (fold_summary["alpha"] == best["alpha"])
    ]
    recent_speed_stress = stress[
        (stress["split_name"] == "recent_speed_quantile")
        & (stress["model"] == "best_ridge")
    ]
    lines = [
        "# First ML Model",
        "",
        f"- best_target_type: `{best['target_type']}`",
        f"- best_alpha: `{best['alpha']}`",
        f"- best_mean_error: {best['mean_error']:.6f} m",
        "",
        "## CV Summary",
        table_markdown(cv_summary.head(12), include_index=False),
        "",
        "## Baseline Comparison",
        table_markdown(baseline_comparison, include_index=False),
        "",
        "## Best Model Fold Summary",
        table_markdown(selected_fold_summary, include_index=False),
        "",
        "## Best Model Recent Speed Stress",
        table_markdown(recent_speed_stress, include_index=False),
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
) -> None:
    best = cv_summary.iloc[0]
    recent = baseline_comparison.loc[
        baseline_comparison["model"] == "baseline_recent_velocity_2step"
    ].iloc[0]
    damped = baseline_comparison.loc[
        baseline_comparison["model"] == "baseline_damped_velocity"
    ].iloc[0]
    ridge = baseline_comparison.loc[baseline_comparison["model"] == "best_ridge"].iloc[0]
    speed_stress = stress[
        (stress["model"] == "best_ridge")
        & (stress["split_name"] == "recent_speed_quantile")
    ]
    worst_speed = speed_stress.loc[speed_stress["mean_error"].idxmax()]

    lines = [
        "",
        "## 2026-05-22: First ML Model",
        "",
        "### 실행",
        "",
        "```bash",
        "uv run python train_first_ml_model.py",
        "```",
        "",
        "주요 산출물:",
        "",
        "- `artifacts/models/first_ml_model/model.joblib`",
        "- `artifacts/models/first_ml_model/model_metadata.json`",
        "- `artifacts/models/first_ml_model/oof_predictions.csv`",
        "- `reports/first_ml_model/cv_summary.csv`",
        "- `reports/first_ml_model/fold_summary.csv`",
        "- `reports/first_ml_model/baseline_comparison.csv`",
        "- `reports/first_ml_model/stress_split_summary.csv`",
        "- `reports/first_ml_model/top_errors.csv`",
        "- `reports/first_ml_model/summary.md`",
        "",
        "### 결과",
        "",
        f"- best target formulation: `{best['target_type']}`",
        f"- best alpha: `{best['alpha']}`",
        f"- best Ridge mean error: `{ridge['mean_error']:.6f} m`",
        f"- `recent_velocity_2step` mean error: `{recent['mean_error']:.6f} m`",
        f"- `damped_velocity` mean error: `{damped['mean_error']:.6f} m`",
        f"- best Ridge hit@5cm: `{ridge['hit_rate_0.05m']:.4f}`",
        f"- recent speed stress worst fold: `{int(worst_speed['fold'])}` / mean `{worst_speed['mean_error']:.6f} m`",
        "",
        "### 해석",
        "",
        "- Ridge는 선형 residual 보정이 baseline을 안정적으로 이길 수 있는지 확인하기 위한 첫 ML 기준선이다.",
        "- best Ridge가 `recent_velocity_2step`보다 평균 error를 낮추면, feature table에 baseline residual을 설명하는 신호가 있다는 뜻이다.",
        "- 반대로 평균은 좋아져도 p95/p99 또는 hit-rate가 악화되면 대회 목표에는 위험할 수 있으므로 tail metric을 함께 본다.",
        "- Ridge가 충분히 개선하지 못하는 경우 다음 단계의 tree-based model이 비선형 보정 가능성을 확인하는 역할을 한다.",
    ]
    with results_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def main() -> None:
    args = parse_args()
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    print("# First ML model")
    print(f"feature_path: {args.feature_path}")
    print(f"split_path: {args.split_path}")
    print(f"primary_split: {args.primary_split}")

    features = pd.read_parquet(args.feature_path)
    splits = pd.read_parquet(args.split_path)
    ensure_valid_inputs(features, splits, args.primary_split)
    splits = features[["id"]].merge(splits, on="id", how="left", validate="one_to_one")
    feature_cols = feature_columns(features)
    target = features[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)

    cv_rows = []
    fold_frames = []
    prediction_frames: dict[tuple[str, float], pd.DataFrame] = {}

    for target_type in TARGET_SPECS:
        for alpha in ALPHAS:
            pred, fold_summary = run_oof(
                features,
                splits,
                feature_cols,
                target_type,
                alpha,
                args.primary_split,
                args.seed,
            )
            cv_rows.append(
                summarize_prediction(
                    "ridge",
                    pred,
                    target,
                    {
                        "target_type": target_type,
                        "alpha": alpha,
                        "seed": args.seed,
                    },
                )
            )
            fold_frames.append(fold_summary)
            prediction_frames[(target_type, alpha)] = make_prediction_frame(
                features,
                pred,
                "ridge",
                target_type,
                alpha,
            )

    cv_summary = pd.DataFrame(cv_rows).sort_values("mean_error").reset_index(drop=True)
    fold_summary = pd.concat(fold_frames, ignore_index=True)
    best = cv_summary.iloc[0]
    best_key = (str(best["target_type"]), float(best["alpha"]))
    best_oof = prediction_frames[best_key].copy()
    best_oof["model"] = "best_ridge"

    baseline_rows = []
    for name, pred in baseline_predictions(features).items():
        baseline_rows.append(
            summarize_prediction(
                f"baseline_{name}",
                pred,
                target,
                {"target_type": "baseline", "alpha": np.nan, "seed": args.seed},
            )
        )
    baseline_rows.append(
        summarize_prediction(
            "best_ridge",
            best_oof[["pred_x", "pred_y", "pred_z"]].to_numpy(dtype=float),
            target,
            {
                "target_type": best["target_type"],
                "alpha": best["alpha"],
                "seed": args.seed,
            },
        )
    )
    baseline_comparison = pd.DataFrame(baseline_rows).sort_values("mean_error").reset_index(
        drop=True
    )

    stress = stress_summary(best_oof, splits, "best_ridge")
    top_errors = best_oof.sort_values("error_3d", ascending=False).head(100)
    validate_outputs(best_oof, len(feature_cols))

    best_model = make_model(float(best["alpha"]))
    y_full = features[TARGET_SPECS[str(best["target_type"])]["target_cols"]].to_numpy(
        dtype=float
    )
    best_model.fit(features[feature_cols].to_numpy(dtype=float), y_full)
    metadata = {
        "model": "ridge",
        "target_type": str(best["target_type"]),
        "alpha": float(best["alpha"]),
        "seed": args.seed,
        "primary_split": args.primary_split,
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        "cv_mean_error": float(best["mean_error"]),
        "cv_p95_error": float(best["p95_error"]),
        "cv_p99_error": float(best["p99_error"]),
        "baseline_recent_velocity_2step_mean_error": float(
            baseline_comparison.loc[
                baseline_comparison["model"] == "baseline_recent_velocity_2step",
                "mean_error",
            ].iloc[0]
        ),
    }

    joblib.dump(best_model, args.artifact_dir / "model.joblib")
    (args.artifact_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    best_oof.to_csv(args.artifact_dir / "oof_predictions.csv", index=False)
    cv_summary.to_csv(args.report_dir / "cv_summary.csv", index=False)
    fold_summary.to_csv(args.report_dir / "fold_summary.csv", index=False)
    baseline_comparison.to_csv(args.report_dir / "baseline_comparison.csv", index=False)
    stress.to_csv(args.report_dir / "stress_split_summary.csv", index=False)
    top_errors.to_csv(args.report_dir / "top_errors.csv", index=False)
    write_summary(args.report_dir, cv_summary, baseline_comparison, fold_summary, stress, top_errors)
    append_results(Path("results.md"), cv_summary, baseline_comparison, stress)

    print("\n## CV summary")
    print(cv_summary.head(12).round(6).to_string(index=False))
    print("\n## Baseline comparison")
    print(baseline_comparison.round(6).to_string(index=False))
    print(f"\nWrote model artifacts to: {args.artifact_dir}")
    print(f"Wrote reports to: {args.report_dir}")


if __name__ == "__main__":
    main()
