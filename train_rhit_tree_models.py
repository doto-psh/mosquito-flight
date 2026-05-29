from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

from eda_report import table_markdown
from train_first_ml_model import calculate_errors, feature_columns
from validation_strategy import SPLIT_COLUMNS


TARGET_SPECS = {
    "target_position": {
        "target_cols": ["target_x", "target_y", "target_z"],
        "base_cols": None,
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
    "target_delta_last": {
        "target_cols": ["target_delta_x", "target_delta_y", "target_delta_z"],
        "base_cols": ["last_x", "last_y", "last_z"],
    },
}
HIT_THRESHOLDS = [0.01, 0.02, 0.03, 0.05, 0.10]
CURRENT_TREE_HIT = 0.5975
CURRENT_RHIT_ENSEMBLE_HIT = 0.6109


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tree models selected by R-Hit@1cm.")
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
        "--rhit-ensemble-oof",
        type=Path,
        default=Path("artifacts/models/rhit_ensemble/oof_predictions.csv"),
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("artifacts/models/rhit_tree_models"),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports/rhit_tree_models"),
    )
    parser.add_argument("--primary-split", default="random_kfold")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    return parser.parse_args()


def pred_cols(prefix: str) -> list[str]:
    return [f"{prefix}_x", f"{prefix}_y", f"{prefix}_z"]


def baseline_pred(df: pd.DataFrame) -> np.ndarray:
    return df[pred_cols("recent_velocity_2step_pred")].to_numpy(dtype=float)


def metric_row(errors: pd.Series) -> dict[str, float | int]:
    row: dict[str, float | int] = {
        "count": int(errors.count()),
        "mean_error": float(errors.mean()),
        "std_error": float(errors.std(ddof=1)),
        "median_error": float(errors.quantile(0.50)),
        "p90_error": float(errors.quantile(0.90)),
        "p95_error": float(errors.quantile(0.95)),
        "p99_error": float(errors.quantile(0.99)),
        "max_error": float(errors.max()),
    }
    for threshold in HIT_THRESHOLDS:
        row[f"hit_rate_{threshold:.2f}m"] = float((errors <= threshold).mean())
    return row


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


def model_configs(seed: int, n_jobs: int) -> list[dict[str, object]]:
    return [
        {
            "name": "extratrees_residual_deeper_repro",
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
            "name": "extratrees_residual_depth16_leaf4",
            "target_type": "target_residual_recent_velocity_2step",
            "model": ExtraTreesRegressor(
                n_estimators=500,
                max_depth=16,
                min_samples_leaf=4,
                max_features=0.7,
                random_state=seed,
                n_jobs=n_jobs,
            ),
        },
        {
            "name": "extratrees_residual_depth16_leaf8",
            "target_type": "target_residual_recent_velocity_2step",
            "model": ExtraTreesRegressor(
                n_estimators=500,
                max_depth=16,
                min_samples_leaf=8,
                max_features=0.7,
                random_state=seed,
                n_jobs=n_jobs,
            ),
        },
        {
            "name": "extratrees_residual_depth24_leaf2",
            "target_type": "target_residual_recent_velocity_2step",
            "model": ExtraTreesRegressor(
                n_estimators=500,
                max_depth=24,
                min_samples_leaf=2,
                max_features=0.7,
                random_state=seed,
                n_jobs=n_jobs,
            ),
        },
        {
            "name": "extratrees_residual_none_leaf3",
            "target_type": "target_residual_recent_velocity_2step",
            "model": ExtraTreesRegressor(
                n_estimators=500,
                max_depth=None,
                min_samples_leaf=3,
                max_features=0.7,
                random_state=seed,
                n_jobs=n_jobs,
            ),
        },
        {
            "name": "extratrees_residual_bootstrap_leaf4",
            "target_type": "target_residual_recent_velocity_2step",
            "model": ExtraTreesRegressor(
                n_estimators=500,
                max_depth=20,
                min_samples_leaf=4,
                max_features=0.7,
                bootstrap=True,
                random_state=seed,
                n_jobs=n_jobs,
            ),
        },
        {
            "name": "randomforest_residual_depth20_leaf3",
            "target_type": "target_residual_recent_velocity_2step",
            "model": RandomForestRegressor(
                n_estimators=400,
                max_depth=20,
                min_samples_leaf=3,
                max_features=0.7,
                random_state=seed,
                n_jobs=n_jobs,
            ),
        },
        {
            "name": "randomforest_residual_depth16_leaf6",
            "target_type": "target_residual_recent_velocity_2step",
            "model": RandomForestRegressor(
                n_estimators=400,
                max_depth=16,
                min_samples_leaf=6,
                max_features=0.9,
                random_state=seed,
                n_jobs=n_jobs,
            ),
        },
        {
            "name": "extratrees_delta_depth16_leaf8",
            "target_type": "target_delta_last",
            "model": ExtraTreesRegressor(
                n_estimators=500,
                max_depth=16,
                min_samples_leaf=8,
                max_features=0.7,
                random_state=seed,
                n_jobs=n_jobs,
            ),
        },
        {
            "name": "extratrees_position_depth16_leaf8",
            "target_type": "target_position",
            "model": ExtraTreesRegressor(
                n_estimators=500,
                max_depth=16,
                min_samples_leaf=8,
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
    if features["id"].duplicated().any() or splits["id"].duplicated().any():
        raise ValueError("Duplicate ids found in features or splits.")
    if set(features["id"]) != set(splits["id"]):
        raise ValueError("Feature ids and split ids do not match.")


def final_prediction(df: pd.DataFrame, target_type: str, predicted_target: np.ndarray) -> np.ndarray:
    base_cols = TARGET_SPECS[target_type]["base_cols"]
    if base_cols is None:
        return predicted_target
    return df[base_cols].to_numpy(dtype=float) + predicted_target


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
                    "candidate_type": "raw_model",
                },
            )
        )
    return final_prediction(df, target_type, oof_target_pred), pd.DataFrame(fold_rows)


def shrink_prediction(baseline: np.ndarray, pred: np.ndarray, shrink: float) -> np.ndarray:
    return baseline + shrink * (pred - baseline)


def speed_bin_shrink(
    baseline: np.ndarray,
    pred: np.ndarray,
    target: np.ndarray,
    speed_bins: np.ndarray,
    shrink_values: np.ndarray,
) -> tuple[np.ndarray, dict[str, float], pd.DataFrame]:
    out = np.zeros_like(pred)
    rules: dict[str, float] = {}
    rows = []
    for speed_bin in sorted(np.unique(speed_bins)):
        mask = speed_bins == speed_bin
        scored = []
        for shrink in shrink_values:
            candidate = shrink_prediction(baseline[mask], pred[mask], float(shrink))
            errors = calculate_errors(candidate, target[mask])
            scored.append((float((errors <= 0.01).mean()), float(errors.mean()), float(shrink), candidate))
        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        hit, mean_error, shrink, candidate = scored[0]
        out[mask] = candidate
        rules[str(int(speed_bin))] = shrink
        rows.append(
            {
                "recent_speed_quantile": int(speed_bin),
                "best_shrink": shrink,
                "bin_hit_rate_0.01m": hit,
                "bin_mean_error": mean_error,
                "count": int(mask.sum()),
            }
        )
    return out, rules, pd.DataFrame(rows)


def make_prediction_frame(
    df: pd.DataFrame,
    pred: np.ndarray,
    model_name: str,
    target_type: str,
    candidate_type: str,
    base_model: str,
) -> pd.DataFrame:
    target = df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    err = pred - target
    error_3d = calculate_errors(pred, target)
    baseline_error = calculate_errors(baseline_pred(df), target)
    return pd.DataFrame(
        {
            "id": df["id"],
            "model": model_name,
            "target_type": target_type,
            "candidate_type": candidate_type,
            "base_model": base_model,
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
            "hit_0.01m": error_3d <= 0.01,
            "baseline_recent_velocity_error_3d": baseline_error,
            "improvement_vs_recent_velocity": baseline_error - error_3d,
            "recent_speed_3d": df["recent_speed_3d"],
            "target_distance_from_last": df["target_distance_from_last"],
        }
    )


def stress_summary(best_oof: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    joined = best_oof[["id", "model", "error_3d"]].merge(
        splits,
        on="id",
        how="left",
        validate="one_to_one",
    )
    rows = []
    for split_name in SPLIT_COLUMNS:
        for (model, fold), group in joined.groupby(["model", split_name]):
            row: dict[str, object] = {"model": model, "split_name": split_name, "fold": int(fold)}
            row.update(metric_row(group["error_3d"]))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["split_name", "fold"]).reset_index(drop=True)


def feature_importance(model: object, feature_cols: list[str]) -> pd.DataFrame:
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return pd.DataFrame(columns=["feature", "importance"])
    return (
        pd.DataFrame({"feature": feature_cols, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def load_rhit_ensemble(path: Path, target: np.ndarray) -> dict[str, object] | None:
    if not path.exists():
        return None
    oof = pd.read_csv(path)
    pred = oof[["pred_x", "pred_y", "pred_z"]].to_numpy(dtype=float)
    row = summarize_prediction(
        "rhit_ensemble_speed_bin_best_tree_baseline_blend",
        pred,
        target,
        {"candidate_type": "benchmark", "target_type": "ensemble"},
    )
    return row


def validate_outputs(
    cv_summary: pd.DataFrame,
    hit_summary: pd.DataFrame,
    best_oof: pd.DataFrame,
    feature_count: int,
    metadata: dict[str, object],
) -> None:
    if feature_count != 218:
        raise ValueError(f"Expected 218 feature columns, got {feature_count}.")
    repro = cv_summary[cv_summary["model"] == "extratrees_residual_deeper_repro"]
    if repro.empty or not np.isclose(float(repro.iloc[0]["hit_rate_0.01m"]), CURRENT_TREE_HIT, atol=1e-12):
        raise ValueError("Current ExtraTrees hit@1cm was not reproduced.")
    if len(best_oof) != 10000:
        raise ValueError(f"Expected 10000 OOF rows, got {len(best_oof)}.")
    numeric = best_oof.drop(
        columns=["id", "model", "target_type", "candidate_type", "base_model"]
    ).to_numpy(dtype=float)
    if np.isnan(numeric).any() or np.isinf(numeric).any():
        raise ValueError("Best OOF contains NaN or inf values.")
    metadata_hit = float(metadata["hit_rate_0.01m"])
    oof_hit = float(best_oof["hit_0.01m"].mean())
    if not np.isclose(metadata_hit, oof_hit, atol=1e-12):
        raise ValueError("Metadata hit rate does not match best OOF.")
    if hit_summary.iloc[0]["candidate_type"] == "benchmark":
        raise ValueError("Benchmark row must not be selected as trainable best candidate.")


def write_summary(
    report_dir: Path,
    cv_summary: pd.DataFrame,
    hit_summary: pd.DataFrame,
    shrink_summary: pd.DataFrame,
    stress: pd.DataFrame,
    importance: pd.DataFrame,
    top_errors: pd.DataFrame,
    benchmark_rows: pd.DataFrame,
) -> None:
    best = hit_summary.iloc[0]
    speed_stress = stress[stress["split_name"] == "recent_speed_quantile"]
    lines = [
        "# Hit@1cm-Focused Tree Models",
        "",
        f"- best_model: `{best['model']}`",
        f"- best_candidate_type: `{best['candidate_type']}`",
        f"- best_hit_rate_0.01m: {best['hit_rate_0.01m']:.4f}",
        f"- best_mean_error: {best['mean_error']:.6f} m",
        "",
        "## Raw Model CV Summary",
        table_markdown(cv_summary, include_index=False),
        "",
        "## Hit Summary",
        table_markdown(hit_summary.head(40), include_index=False),
        "",
        "## Residual Shrink Summary",
        table_markdown(shrink_summary.head(60), include_index=False),
        "",
        "## Benchmark Rows",
        table_markdown(benchmark_rows, include_index=False),
        "",
        "## Best Model Recent Speed Stress",
        table_markdown(speed_stress, include_index=False),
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
    hit_summary: pd.DataFrame,
    benchmark_rows: pd.DataFrame,
    stress: pd.DataFrame,
) -> None:
    best = hit_summary.iloc[0]
    raw_best = cv_summary.iloc[0]
    benchmark = benchmark_rows[
        benchmark_rows["model"] == "rhit_ensemble_speed_bin_best_tree_baseline_blend"
    ]
    ensemble_hit = float(benchmark.iloc[0]["hit_rate_0.01m"]) if not benchmark.empty else CURRENT_RHIT_ENSEMBLE_HIT
    speed_stress = stress[stress["split_name"] == "recent_speed_quantile"]
    fast_fold = speed_stress[speed_stress["fold"] == 4].iloc[0]
    lines = [
        "",
        "## 2026-05-29: Hit@1cm-Focused Model Training",
        "",
        "### 실행",
        "",
        "```bash",
        "uv run python train_rhit_tree_models.py",
        "```",
        "",
        "주요 산출물:",
        "",
        "- `reports/rhit_tree_models/cv_summary.csv`",
        "- `reports/rhit_tree_models/hit_summary.csv`",
        "- `reports/rhit_tree_models/stress_split_summary.csv`",
        "- `reports/rhit_tree_models/residual_shrink_summary.csv`",
        "- `reports/rhit_tree_models/feature_importance.csv`",
        "- `artifacts/models/rhit_tree_models/model.joblib`",
        "- `artifacts/models/rhit_tree_models/model_metadata.json`",
        "- `artifacts/models/rhit_tree_models/oof_predictions.csv`",
        "",
        "### 결과",
        "",
        f"- best candidate: `{best['model']}` / `{best['candidate_type']}`",
        f"- best hit@1cm: `{best['hit_rate_0.01m']:.4f}`",
        f"- best mean error: `{best['mean_error']:.6f} m`",
        f"- best raw model: `{raw_best['model']}` / hit `{raw_best['hit_rate_0.01m']:.4f}`",
        f"- 9번 best ensemble hit@1cm: `{ensemble_hit:.4f}`",
        f"- best - 9번 ensemble: `{float(best['hit_rate_0.01m']) - ensemble_hit:+.4f}`",
        f"- best fast speed fold hit@1cm: `{fast_fold['hit_rate_0.01m']:.4f}`",
        "",
        "### 해석",
        "",
        "- 이번 단계는 모델 자체를 `R-Hit@1cm` 기준으로 다시 선택했다.",
        "- raw 모델과 residual shrink 후보를 분리해 봤기 때문에, 단일 모델 개선과 후처리 개선을 구분할 수 있다.",
        "- 9번 ensemble보다 낮으면 제출 후보 승격보다는 모델링 방향 분석 자료로 사용한다.",
        "- 9번 ensemble보다 높으면 11번 submission 후보에서 `submission_rhit_tree_best.csv`로 생성할 가치가 있다.",
    ]
    with results_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def main() -> None:
    args = parse_args()
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    print("# Hit@1cm-focused tree models")
    features = pd.read_parquet(args.feature_path)
    splits = pd.read_parquet(args.split_path)
    validate_inputs(features, splits, args.primary_split)
    splits = features[["id"]].merge(splits, on="id", how="left", validate="one_to_one")

    feature_cols = feature_columns(features)
    target = features[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    baseline = baseline_pred(features)
    speed_bins = splits["recent_speed_quantile"].to_numpy(dtype=int)
    shrink_values = np.round(np.arange(0.50, 1.1001, 0.02), 2)

    cv_rows = []
    fold_frames = []
    candidate_rows = []
    shrink_rows = []
    prediction_frames: dict[str, pd.DataFrame] = {}
    config_lookup: dict[str, dict[str, object]] = {}

    configs = model_configs(args.seed, args.n_jobs)
    for config in configs:
        model_name = str(config["name"])
        target_type = str(config["target_type"])
        config_lookup[model_name] = config
        print(f"running: {model_name}")
        pred, fold_summary = run_oof(
            features,
            splits,
            feature_cols,
            config,
            args.primary_split,
            args.seed,
            args.n_jobs,
        )
        raw_row = summarize_prediction(
            model_name,
            pred,
            target,
            {"target_type": target_type, "candidate_type": "raw_model", "base_model": model_name},
        )
        cv_rows.append(raw_row)
        candidate_rows.append(raw_row)
        fold_frames.append(fold_summary)
        prediction_frames[model_name] = make_prediction_frame(
            features,
            pred,
            model_name,
            target_type,
            "raw_model",
            model_name,
        )

        if target_type == "target_residual_recent_velocity_2step":
            for shrink in shrink_values:
                shrunk = shrink_prediction(baseline, pred, float(shrink))
                name = f"{model_name}_global_shrink_{shrink:.2f}"
                row = summarize_prediction(
                    name,
                    shrunk,
                    target,
                    {
                        "target_type": target_type,
                        "candidate_type": "global_shrink",
                        "base_model": model_name,
                        "shrink": float(shrink),
                    },
                )
                candidate_rows.append(row)
                shrink_rows.append(row)
                prediction_frames[name] = make_prediction_frame(
                    features,
                    shrunk,
                    name,
                    target_type,
                    "global_shrink",
                    model_name,
                )

            speed_shrunk, speed_rules, speed_detail = speed_bin_shrink(
                baseline,
                pred,
                target,
                speed_bins,
                shrink_values,
            )
            name = f"{model_name}_speed_bin_shrink"
            row = summarize_prediction(
                name,
                speed_shrunk,
                target,
                {
                    "target_type": target_type,
                    "candidate_type": "speed_bin_shrink",
                    "base_model": model_name,
                    "speed_bin_shrink_rules": json.dumps(speed_rules, sort_keys=True),
                },
            )
            candidate_rows.append(row)
            shrink_rows.append(row)
            detail = speed_detail.copy()
            detail.insert(0, "model", name)
            detail.insert(1, "base_model", model_name)
            shrink_rows.extend(detail.to_dict("records"))
            prediction_frames[name] = make_prediction_frame(
                features,
                speed_shrunk,
                name,
                target_type,
                "speed_bin_shrink",
                model_name,
            )

    cv_summary = pd.DataFrame(cv_rows).sort_values(
        ["hit_rate_0.01m", "mean_error"],
        ascending=[False, True],
    ).reset_index(drop=True)
    hit_summary = pd.DataFrame(candidate_rows).sort_values(
        ["hit_rate_0.01m", "mean_error", "p95_error"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    shrink_summary = pd.DataFrame(shrink_rows).sort_values(
        [col for col in ["hit_rate_0.01m", "bin_hit_rate_0.01m", "mean_error"] if col in pd.DataFrame(shrink_rows).columns],
        ascending=[False, False, True][: len([col for col in ["hit_rate_0.01m", "bin_hit_rate_0.01m", "mean_error"] if col in pd.DataFrame(shrink_rows).columns])],
    ).reset_index(drop=True)
    fold_summary = pd.concat(fold_frames, ignore_index=True)

    benchmark_rows = [
        summarize_prediction(
            "baseline_recent_velocity_2step",
            baseline,
            target,
            {"candidate_type": "benchmark", "target_type": "baseline"},
        )
    ]
    rhit_ensemble_row = load_rhit_ensemble(args.rhit_ensemble_oof, target)
    if rhit_ensemble_row is not None:
        benchmark_rows.append(rhit_ensemble_row)
    benchmark_summary = pd.DataFrame(benchmark_rows)

    best = hit_summary.iloc[0]
    best_name = str(best["model"])
    best_oof = prediction_frames[best_name]
    best_base_model = str(best["base_model"])
    best_config = config_lookup[best_base_model]
    stress = stress_summary(best_oof, splits)
    top_errors = best_oof.sort_values("error_3d", ascending=False).head(100)

    final_model = clone_model(best_config["model"], args.seed, args.n_jobs)
    y_full = features[TARGET_SPECS[str(best_config["target_type"])]["target_cols"]].to_numpy(
        dtype=float
    )
    final_model.fit(features[feature_cols].to_numpy(dtype=float), y_full)
    importance = feature_importance(final_model, feature_cols)

    metadata = {
        "model": best_name,
        "base_model": best_base_model,
        "candidate_type": str(best["candidate_type"]),
        "target_type": str(best_config["target_type"]),
        "seed": args.seed,
        "primary_split": args.primary_split,
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        "primary_metric": "hit_rate_0.01m",
        "hit_rate_0.01m": float(best["hit_rate_0.01m"]),
        "mean_error": float(best["mean_error"]),
        "p95_error": float(best["p95_error"]),
        "p99_error": float(best["p99_error"]),
        "postprocess": {
            "type": str(best["candidate_type"]),
            "shrink": None if pd.isna(best.get("shrink", np.nan)) else float(best["shrink"]),
            "speed_bin_shrink_rules": json.loads(best["speed_bin_shrink_rules"])
            if "speed_bin_shrink_rules" in best and isinstance(best["speed_bin_shrink_rules"], str)
            else None,
        },
        "benchmarks": {
            "current_tree_hit_rate_0.01m": CURRENT_TREE_HIT,
            "rhit_ensemble_hit_rate_0.01m": CURRENT_RHIT_ENSEMBLE_HIT,
        },
    }
    validate_outputs(cv_summary, hit_summary, best_oof, len(feature_cols), metadata)

    joblib.dump(final_model, args.artifact_dir / "model.joblib")
    (args.artifact_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    best_oof.to_csv(args.artifact_dir / "oof_predictions.csv", index=False)
    cv_summary.to_csv(args.report_dir / "cv_summary.csv", index=False)
    hit_summary.to_csv(args.report_dir / "hit_summary.csv", index=False)
    fold_summary.to_csv(args.report_dir / "fold_summary.csv", index=False)
    stress.to_csv(args.report_dir / "stress_split_summary.csv", index=False)
    shrink_summary.to_csv(args.report_dir / "residual_shrink_summary.csv", index=False)
    importance.to_csv(args.report_dir / "feature_importance.csv", index=False)
    top_errors.to_csv(args.report_dir / "top_errors.csv", index=False)
    benchmark_summary.to_csv(args.report_dir / "benchmark_summary.csv", index=False)
    write_summary(
        args.report_dir,
        cv_summary,
        hit_summary,
        shrink_summary,
        stress,
        importance,
        top_errors,
        benchmark_summary,
    )
    append_results(Path("results.md"), cv_summary, hit_summary, benchmark_summary, stress)

    print("\n## Raw CV summary")
    print(cv_summary.head(20).round(6).to_string(index=False))
    print("\n## Hit summary")
    print(hit_summary.head(20).round(6).to_string(index=False))
    print("\n## Benchmarks")
    print(benchmark_summary.round(6).to_string(index=False))
    print(f"\nWrote model artifacts to: {args.artifact_dir}")
    print(f"Wrote reports to: {args.report_dir}")


if __name__ == "__main__":
    main()
