from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eda_report import table_markdown


MODEL_ORDER = [
    "baseline_recent_velocity_2step",
    "baseline_damped_velocity",
    "best_ridge",
    "extratrees_residual_deeper",
    "fast_shrink_tree_vs_baseline_0.5",
]
HIT_THRESHOLDS = [0.01, 0.02, 0.03, 0.05, 0.10]
BOUNDARY_FEATURES = [
    "recent_speed_3d",
    "recent_accel_3d",
    "min_cos_turn",
    "recent_cos_turn",
    "last_x",
    "last_y",
    "last_z",
    "target_distance_from_last",
    "target_distance_from_recent_velocity_2step",
    "tree_vs_baseline_distance",
    "ensemble_vs_baseline_distance",
    "tree_vs_ridge_distance",
]
TRANSITION_PAIRS = [
    ("baseline_recent_velocity_2step", "extratrees_residual_deeper"),
    ("extratrees_residual_deeper", "fast_shrink_tree_vs_baseline_0.5"),
    ("baseline_recent_velocity_2step", "fast_shrink_tree_vs_baseline_0.5"),
    ("baseline_damped_velocity", "fast_shrink_tree_vs_baseline_0.5"),
    ("best_ridge", "fast_shrink_tree_vs_baseline_0.5"),
]
EXPECTED_HIT_RATES = {
    "baseline_recent_velocity_2step": 0.5788,
    "extratrees_residual_deeper": 0.5975,
    "fast_shrink_tree_vs_baseline_0.5": 0.6050,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze R-Hit@1cm failure modes.")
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
        "--ridge-oof",
        type=Path,
        default=Path("artifacts/models/first_ml_model/oof_predictions.csv"),
    )
    parser.add_argument(
        "--tree-oof",
        type=Path,
        default=Path("artifacts/models/tree_models/oof_predictions.csv"),
    )
    parser.add_argument(
        "--ensemble-oof",
        type=Path,
        default=Path("artifacts/models/ensemble/oof_predictions.csv"),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports/rhit_analysis"),
    )
    parser.add_argument("--results-path", type=Path, default=Path("results.md"))
    return parser.parse_args()


def pred_cols(prefix: str) -> list[str]:
    return [f"{prefix}_x", f"{prefix}_y", f"{prefix}_z"]


def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=1)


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


def validate_base_inputs(features: pd.DataFrame, splits: pd.DataFrame) -> None:
    if len(features) != 10000:
        raise ValueError(f"Expected 10000 feature rows, got {len(features)}.")
    if len(splits) != 10000:
        raise ValueError(f"Expected 10000 split rows, got {len(splits)}.")
    if features["id"].duplicated().any():
        raise ValueError("Feature table contains duplicate ids.")
    if splits["id"].duplicated().any():
        raise ValueError("Split assignments contain duplicate ids.")
    if set(features["id"]) != set(splits["id"]):
        raise ValueError("Feature ids and split ids do not match.")


def validate_oof_targets(features: pd.DataFrame, oof: pd.DataFrame, name: str) -> None:
    required = {"id", "pred_x", "pred_y", "pred_z", "target_x", "target_y", "target_z"}
    missing = required - set(oof.columns)
    if missing:
        raise ValueError(f"{name} OOF is missing columns: {sorted(missing)}")
    if len(oof) != 10000:
        raise ValueError(f"Expected 10000 {name} OOF rows, got {len(oof)}.")
    if oof["id"].duplicated().any():
        raise ValueError(f"{name} OOF contains duplicate ids.")
    joined = features[["id", "target_x", "target_y", "target_z"]].merge(
        oof[["id", "target_x", "target_y", "target_z"]],
        on="id",
        suffixes=("_feature", "_oof"),
        how="left",
        validate="one_to_one",
    )
    if joined.isna().any().any():
        raise ValueError(f"{name} OOF has missing ids.")
    for axis in ["x", "y", "z"]:
        left = joined[f"target_{axis}_feature"].to_numpy(dtype=float)
        right = joined[f"target_{axis}_oof"].to_numpy(dtype=float)
        if not np.allclose(left, right, atol=1e-12):
            raise ValueError(f"{name} OOF target_{axis} does not match features.")


def prediction_source(oof: pd.DataFrame, prefix: str) -> pd.DataFrame:
    return oof[["id", "pred_x", "pred_y", "pred_z"]].rename(
        columns={
            "pred_x": f"{prefix}_x",
            "pred_y": f"{prefix}_y",
            "pred_z": f"{prefix}_z",
        }
    )


def load_analysis_frame(
    features: pd.DataFrame,
    splits: pd.DataFrame,
    ridge_oof: pd.DataFrame,
    tree_oof: pd.DataFrame,
    ensemble_oof: pd.DataFrame,
) -> pd.DataFrame:
    validate_base_inputs(features, splits)
    validate_oof_targets(features, ridge_oof, "ridge")
    validate_oof_targets(features, tree_oof, "tree")
    validate_oof_targets(features, ensemble_oof, "ensemble")

    cols = [
        "id",
        "target_x",
        "target_y",
        "target_z",
        "recent_velocity_2step_pred_x",
        "recent_velocity_2step_pred_y",
        "recent_velocity_2step_pred_z",
        "damped_velocity_pred_x",
        "damped_velocity_pred_y",
        "damped_velocity_pred_z",
        "recent_speed_3d",
        "recent_accel_3d",
        "min_cos_turn",
        "recent_cos_turn",
        "last_x",
        "last_y",
        "last_z",
        "target_distance_from_last",
        "target_distance_from_recent_velocity_2step",
    ]
    frame = features[cols].copy()
    frame = frame.merge(splits, on="id", how="left", validate="one_to_one")
    frame = frame.merge(prediction_source(ridge_oof, "best_ridge"), on="id", validate="one_to_one")
    frame = frame.merge(
        prediction_source(tree_oof, "extratrees_residual_deeper"),
        on="id",
        validate="one_to_one",
    )
    frame = frame.merge(
        prediction_source(ensemble_oof, "fast_shrink_tree_vs_baseline_0.5"),
        on="id",
        validate="one_to_one",
    )
    frame = frame.rename(
        columns={
            "recent_velocity_2step_pred_x": "baseline_recent_velocity_2step_x",
            "recent_velocity_2step_pred_y": "baseline_recent_velocity_2step_y",
            "recent_velocity_2step_pred_z": "baseline_recent_velocity_2step_z",
            "damped_velocity_pred_x": "baseline_damped_velocity_x",
            "damped_velocity_pred_y": "baseline_damped_velocity_y",
            "damped_velocity_pred_z": "baseline_damped_velocity_z",
        }
    )

    numeric = frame.drop(columns=["id"]).to_numpy(dtype=float)
    if np.isnan(numeric).any() or np.isinf(numeric).any():
        raise ValueError("Analysis frame contains NaN or inf values.")
    return frame


def add_model_errors(frame: pd.DataFrame) -> pd.DataFrame:
    target = frame[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    out = frame.copy()
    for model in MODEL_ORDER:
        pred = out[pred_cols(model)].to_numpy(dtype=float)
        err_vec = pred - target
        out[f"{model}_err_x"] = err_vec[:, 0]
        out[f"{model}_err_y"] = err_vec[:, 1]
        out[f"{model}_err_z"] = err_vec[:, 2]
        out[f"{model}_error_3d"] = distance(pred, target)
        out[f"{model}_hit_0.01m"] = out[f"{model}_error_3d"] <= 0.01

    baseline = out[pred_cols("baseline_recent_velocity_2step")].to_numpy(dtype=float)
    tree = out[pred_cols("extratrees_residual_deeper")].to_numpy(dtype=float)
    ensemble = out[pred_cols("fast_shrink_tree_vs_baseline_0.5")].to_numpy(dtype=float)
    ridge = out[pred_cols("best_ridge")].to_numpy(dtype=float)
    out["tree_vs_baseline_distance"] = distance(tree, baseline)
    out["ensemble_vs_baseline_distance"] = distance(ensemble, baseline)
    out["tree_vs_ridge_distance"] = distance(tree, ridge)
    return out


def summarize_models(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        row: dict[str, object] = {"model": model}
        errors = frame[f"{model}_error_3d"]
        row.update(metric_row(errors))
        row["near_hit_count_0.008_0.010m"] = int(((errors >= 0.008) & (errors <= 0.010)).sum())
        row["near_miss_count_0.010_0.015m"] = int(((errors > 0.010) & (errors <= 0.015)).sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["hit_rate_0.01m", "mean_error"], ascending=[False, True]
    ).reset_index(drop=True)


def summarize_speed_quantiles(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        for fold, group in frame.groupby("recent_speed_quantile"):
            row: dict[str, object] = {
                "model": model,
                "recent_speed_quantile": int(fold),
            }
            row.update(metric_row(group[f"{model}_error_3d"]))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["recent_speed_quantile", "hit_rate_0.01m", "mean_error"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def boundary_band(errors: pd.Series) -> pd.Series:
    return pd.cut(
        errors,
        bins=[-np.inf, 0.008, 0.010, 0.015, np.inf],
        labels=["clear_hit", "near_hit", "near_miss", "hard_miss"],
        right=True,
    ).astype(str)


def extract_boundary_samples(frame: pd.DataFrame) -> pd.DataFrame:
    reference = "fast_shrink_tree_vs_baseline_0.5"
    out = frame.copy()
    out["reference_boundary_band"] = boundary_band(out[f"{reference}_error_3d"])
    mask = out[f"{reference}_error_3d"].between(0.008, 0.015, inclusive="both")
    base_cols = [
        "id",
        "reference_boundary_band",
        "recent_speed_quantile",
        "recent_speed_3d",
        "recent_accel_3d",
        "min_cos_turn",
        "recent_cos_turn",
        "last_x",
        "last_y",
        "last_z",
        "target_distance_from_last",
        "target_distance_from_recent_velocity_2step",
        "tree_vs_baseline_distance",
        "ensemble_vs_baseline_distance",
        "tree_vs_ridge_distance",
        "target_x",
        "target_y",
        "target_z",
    ]
    model_cols = []
    for model in MODEL_ORDER:
        model_cols.extend(
            [
                *pred_cols(model),
                f"{model}_error_3d",
                f"{model}_hit_0.01m",
            ]
        )
    return out.loc[mask, base_cols + model_cols].sort_values(
        f"{reference}_error_3d"
    ).reset_index(drop=True)


def summarize_boundary_features(frame: pd.DataFrame) -> pd.DataFrame:
    reference = "fast_shrink_tree_vs_baseline_0.5"
    work = frame.copy()
    work["reference_boundary_band"] = boundary_band(work[f"{reference}_error_3d"])
    rows = []
    for (band, speed_quantile), group in work.groupby(
        ["reference_boundary_band", "recent_speed_quantile"],
        observed=False,
    ):
        for feature in BOUNDARY_FEATURES:
            values = group[feature]
            rows.append(
                {
                    "reference_boundary_band": str(band),
                    "recent_speed_quantile": int(speed_quantile),
                    "feature": feature,
                    "count": int(values.count()),
                    "mean": float(values.mean()),
                    "median": float(values.median()),
                    "p10": float(values.quantile(0.10)),
                    "p90": float(values.quantile(0.90)),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["reference_boundary_band", "recent_speed_quantile", "feature"]
    ).reset_index(drop=True)


def summarize_transitions(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for before, after in TRANSITION_PAIRS:
        before_hit = frame[f"{before}_hit_0.01m"]
        after_hit = frame[f"{after}_hit_0.01m"]
        rows.append(
            {
                "before_model": before,
                "after_model": after,
                "both_hit": int((before_hit & after_hit).sum()),
                "hit_to_miss": int((before_hit & ~after_hit).sum()),
                "miss_to_hit": int((~before_hit & after_hit).sum()),
                "both_miss": int((~before_hit & ~after_hit).sum()),
                "net_hit_gain": int((~before_hit & after_hit).sum() - (before_hit & ~after_hit).sum()),
                "before_hit_rate_0.01m": float(before_hit.mean()),
                "after_hit_rate_0.01m": float(after_hit.mean()),
            }
        )
    return pd.DataFrame(rows)


def validate_outputs(model_summary: pd.DataFrame, boundary_samples: pd.DataFrame) -> None:
    hit_rates = dict(zip(model_summary["model"], model_summary["hit_rate_0.01m"], strict=False))
    for model, expected in EXPECTED_HIT_RATES.items():
        actual = hit_rates.get(model)
        if actual is None or not np.isclose(actual, expected, atol=1e-12):
            raise ValueError(f"{model} hit@1cm mismatch: expected {expected}, got {actual}")
    if len(boundary_samples) == 0:
        raise ValueError("Boundary sample extraction produced no rows.")


def write_summary(
    report_dir: Path,
    model_summary: pd.DataFrame,
    speed_summary: pd.DataFrame,
    boundary_samples: pd.DataFrame,
    boundary_features: pd.DataFrame,
    transitions: pd.DataFrame,
) -> None:
    best_hit = model_summary.iloc[0]
    best_mean = model_summary.sort_values("mean_error").iloc[0]
    fast_speed = speed_summary[speed_summary["recent_speed_quantile"] == 4].copy()
    band_counts = (
        boundary_samples["reference_boundary_band"]
        .value_counts()
        .rename_axis("reference_boundary_band")
        .reset_index(name="count")
    )
    lines = [
        "# R-Hit@1cm Analysis",
        "",
        f"- best_hit_model: `{best_hit['model']}`",
        f"- best_hit_rate_0.01m: {best_hit['hit_rate_0.01m']:.4f}",
        f"- best_mean_model: `{best_mean['model']}`",
        f"- best_mean_error: {best_mean['mean_error']:.6f} m",
        f"- boundary_sample_count: {len(boundary_samples)}",
        "",
        "## Model Hit Summary",
        table_markdown(model_summary, include_index=False),
        "",
        "## Recent Speed Quantile 4",
        table_markdown(fast_speed, include_index=False),
        "",
        "## Boundary Band Counts",
        table_markdown(band_counts, include_index=False),
        "",
        "## Hit/Miss Transitions",
        table_markdown(transitions, include_index=False),
        "",
        "## Boundary Feature Summary Preview",
        table_markdown(boundary_features.head(40), include_index=False),
        "",
    ]
    (report_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def append_results(
    results_path: Path,
    model_summary: pd.DataFrame,
    speed_summary: pd.DataFrame,
    boundary_samples: pd.DataFrame,
    transitions: pd.DataFrame,
) -> None:
    best_hit = model_summary.iloc[0]
    best_mean = model_summary.sort_values("mean_error").iloc[0]
    baseline = model_summary.loc[
        model_summary["model"] == "baseline_recent_velocity_2step"
    ].iloc[0]
    tree = model_summary.loc[model_summary["model"] == "extratrees_residual_deeper"].iloc[0]
    ensemble = model_summary.loc[
        model_summary["model"] == "fast_shrink_tree_vs_baseline_0.5"
    ].iloc[0]
    fast_speed = speed_summary[speed_summary["recent_speed_quantile"] == 4]
    fast_best = fast_speed.sort_values(["hit_rate_0.01m", "mean_error"], ascending=[False, True]).iloc[0]
    tree_to_ensemble = transitions[
        (transitions["before_model"] == "extratrees_residual_deeper")
        & (transitions["after_model"] == "fast_shrink_tree_vs_baseline_0.5")
    ].iloc[0]
    public_delta = 0.625 - float(ensemble["hit_rate_0.01m"])
    lines = [
        "",
        "## 2026-05-29: R-Hit@1cm Improvement Root-Cause Analysis",
        "",
        "### 실행",
        "",
        "```bash",
        "uv run python rhit_analysis.py",
        "```",
        "",
        "주요 산출물:",
        "",
        "- `reports/rhit_analysis/model_hit_summary.csv`",
        "- `reports/rhit_analysis/speed_quantile_hit_summary.csv`",
        "- `reports/rhit_analysis/boundary_samples.csv`",
        "- `reports/rhit_analysis/boundary_feature_summary.csv`",
        "- `reports/rhit_analysis/model_transition_summary.csv`",
        "- `reports/rhit_analysis/summary.md`",
        "",
        "### 결과",
        "",
        f"- OOF hit@1cm best: `{best_hit['model']}` / `{best_hit['hit_rate_0.01m']:.4f}`",
        f"- OOF mean error best: `{best_mean['model']}` / `{best_mean['mean_error']:.6f} m`",
        f"- recent velocity baseline hit@1cm: `{baseline['hit_rate_0.01m']:.4f}`",
        f"- ExtraTrees hit@1cm: `{tree['hit_rate_0.01m']:.4f}`",
        f"- current ensemble hit@1cm: `{ensemble['hit_rate_0.01m']:.4f}`",
        f"- current ensemble public score: `0.6250` / OOF 대비 `{public_delta:+.4f}`",
        f"- ensemble 기준 0.008m~0.015m 경계 샘플 수: `{len(boundary_samples)}`",
        f"- recent speed quantile 4 hit@1cm best: `{fast_best['model']}` / `{fast_best['hit_rate_0.01m']:.4f}`",
        f"- tree -> ensemble net hit gain: `{int(tree_to_ensemble['net_hit_gain'])}`",
        "",
        "### 해석",
        "",
        "- 현재 후보 중 OOF `R-Hit@1cm` 최고와 평균 error 최고는 모두 `fast_shrink_tree_vs_baseline_0.5`다.",
        "- 단, ExtraTrees에서 ensemble로 넘어가며 1cm hit가 순증한 폭은 제한적이다.",
        f"  - tree hit를 miss로 바꾼 샘플: `{int(tree_to_ensemble['hit_to_miss'])}`",
        f"  - tree miss를 hit로 바꾼 샘플: `{int(tree_to_ensemble['miss_to_hit'])}`",
        f"  - 순증: `{int(tree_to_ensemble['net_hit_gain'])}`",
        "- public score는 OOF보다 높게 나왔으므로, 현재 validation은 public subset에 대해 약간 보수적으로 보인다.",
        "- 그러나 최고권 0.7까지 가려면 전체 평균을 조금 줄이는 정도로는 부족하고, 1cm 근처 near-miss를 hit로 바꾸는 후처리 탐색이 필요하다.",
        "- 특히 speed quantile별 hit@1cm 순위와 boundary sample의 feature 분포를 사용해 다음 단계 ensemble grid를 `hit_rate_0.01m` 기준으로 다시 설계해야 한다.",
        "",
        "### 다음 판단",
        "",
        "- 다음 작업은 `9. Hit@1cm-Oriented Ensemble Search`다.",
        "- 기존 ensemble grid를 mean error가 아니라 hit@1cm 기준으로 재정렬하고, speed-aware/disagreement-aware/boundary-aware rule을 추가 탐색한다.",
    ]
    with results_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def main() -> None:
    args = parse_args()
    args.report_dir.mkdir(parents=True, exist_ok=True)

    print("# R-Hit@1cm analysis")
    features = pd.read_parquet(args.feature_path)
    splits = pd.read_parquet(args.split_path)
    ridge_oof = pd.read_csv(args.ridge_oof)
    tree_oof = pd.read_csv(args.tree_oof)
    ensemble_oof = pd.read_csv(args.ensemble_oof)

    frame = load_analysis_frame(features, splits, ridge_oof, tree_oof, ensemble_oof)
    frame = add_model_errors(frame)

    model_summary = summarize_models(frame)
    speed_summary = summarize_speed_quantiles(frame)
    boundary_samples = extract_boundary_samples(frame)
    boundary_features = summarize_boundary_features(frame)
    transitions = summarize_transitions(frame)
    validate_outputs(model_summary, boundary_samples)

    model_summary.to_csv(args.report_dir / "model_hit_summary.csv", index=False)
    speed_summary.to_csv(args.report_dir / "speed_quantile_hit_summary.csv", index=False)
    boundary_samples.to_csv(args.report_dir / "boundary_samples.csv", index=False)
    boundary_features.to_csv(args.report_dir / "boundary_feature_summary.csv", index=False)
    transitions.to_csv(args.report_dir / "model_transition_summary.csv", index=False)
    write_summary(
        args.report_dir,
        model_summary,
        speed_summary,
        boundary_samples,
        boundary_features,
        transitions,
    )
    append_results(args.results_path, model_summary, speed_summary, boundary_samples, transitions)

    print("\n## Model hit summary")
    print(table_markdown(model_summary, include_index=False))
    print("\n## Hit/miss transitions")
    print(table_markdown(transitions, include_index=False))
    print(f"\nWrote reports to {args.report_dir}")


if __name__ == "__main__":
    main()
