from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eda_report import table_markdown
from train_first_ml_model import calculate_errors
from validation_strategy import HIT_THRESHOLDS, SPLIT_COLUMNS, metric_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ensemble and postprocessing rules.")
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
        "--artifact-dir",
        type=Path,
        default=Path("artifacts/models/ensemble"),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports/ensemble"),
    )
    return parser.parse_args()


def pred_cols(prefix: str) -> list[str]:
    return [f"{prefix}_x", f"{prefix}_y", f"{prefix}_z"]


def load_sources(
    features: pd.DataFrame,
    ridge_oof: pd.DataFrame,
    tree_oof: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    base = features[["id", "target_x", "target_y", "target_z", "recent_speed_3d"]].copy()
    base = base.merge(
        features[["id", *pred_cols("recent_velocity_2step_pred")]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    base = base.merge(
        features[["id", *pred_cols("damped_velocity_pred")]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    base = base.merge(
        ridge_oof[["id", "pred_x", "pred_y", "pred_z"]].rename(
            columns={
                "pred_x": "ridge_pred_x",
                "pred_y": "ridge_pred_y",
                "pred_z": "ridge_pred_z",
            }
        ),
        on="id",
        how="left",
        validate="one_to_one",
    )
    base = base.merge(
        tree_oof[["id", "pred_x", "pred_y", "pred_z"]].rename(
            columns={
                "pred_x": "tree_pred_x",
                "pred_y": "tree_pred_y",
                "pred_z": "tree_pred_z",
            }
        ),
        on="id",
        how="left",
        validate="one_to_one",
    )

    if base.drop(columns=["id"]).isna().any().any():
        raise ValueError("Merged prediction sources contain NaN values.")

    target = base[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    sources = {
        "baseline_recent_velocity_2step": base[
            pred_cols("recent_velocity_2step_pred")
        ].to_numpy(dtype=float),
        "baseline_damped_velocity": base[pred_cols("damped_velocity_pred")].to_numpy(dtype=float),
        "best_ridge": base[pred_cols("ridge_pred")].to_numpy(dtype=float),
        "extratrees_residual_deeper": base[pred_cols("tree_pred")].to_numpy(dtype=float),
    }
    return base, sources, target


def summarize_prediction(
    name: str,
    pred: np.ndarray,
    target: np.ndarray,
    category: str,
    detail: str = "",
) -> dict[str, object]:
    row: dict[str, object] = {
        "model": name,
        "category": category,
        "detail": detail,
    }
    row.update(metric_row(pd.Series(calculate_errors(pred, target))))
    return row


def blend(a: np.ndarray, b: np.ndarray, weight_a: float) -> np.ndarray:
    return weight_a * a + (1.0 - weight_a) * b


def speed_aware_replace(
    tree: np.ndarray,
    replacement: np.ndarray,
    speed_folds: np.ndarray,
    fast_fold: int = 4,
) -> np.ndarray:
    pred = tree.copy()
    pred[speed_folds == fast_fold] = replacement[speed_folds == fast_fold]
    return pred


def speed_aware_blend(
    tree: np.ndarray,
    other: np.ndarray,
    speed_folds: np.ndarray,
    weight_tree: float,
    fast_fold: int = 4,
) -> np.ndarray:
    pred = tree.copy()
    mask = speed_folds == fast_fold
    pred[mask] = blend(tree[mask], other[mask], weight_tree)
    return pred


def residual_shrink(
    baseline: np.ndarray,
    tree: np.ndarray,
    shrink: float,
) -> np.ndarray:
    return baseline + shrink * (tree - baseline)


def speed_aware_shrink(
    baseline: np.ndarray,
    tree: np.ndarray,
    speed_folds: np.ndarray,
    shrink: float,
    fast_fold: int = 4,
) -> np.ndarray:
    pred = tree.copy()
    mask = speed_folds == fast_fold
    pred[mask] = residual_shrink(baseline[mask], tree[mask], shrink)
    return pred


def build_candidates(
    sources: dict[str, np.ndarray],
    speed_folds: np.ndarray,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    tree = sources["extratrees_residual_deeper"]
    baseline = sources["baseline_recent_velocity_2step"]
    damped = sources["baseline_damped_velocity"]
    ridge = sources["best_ridge"]

    candidates: dict[str, np.ndarray] = dict(sources)
    candidates.update(
        {
            "tree_0.75_baseline_0.25": blend(tree, baseline, 0.75),
            "tree_0.50_baseline_0.50": blend(tree, baseline, 0.50),
            "tree_0.75_damped_0.25": blend(tree, damped, 0.75),
            "tree_0.50_damped_0.50": blend(tree, damped, 0.50),
            "tree_0.70_ridge_0.30": blend(tree, ridge, 0.70),
            "tree_0.50_ridge_0.50": blend(tree, ridge, 0.50),
            "fast_replace_baseline": speed_aware_replace(tree, baseline, speed_folds),
            "fast_replace_damped": speed_aware_replace(tree, damped, speed_folds),
            "fast_tree_0.50_baseline_0.50": speed_aware_blend(
                tree, baseline, speed_folds, 0.50
            ),
            "fast_tree_0.50_damped_0.50": speed_aware_blend(tree, damped, speed_folds, 0.50),
        }
    )

    grid_rows = []
    weights = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    for other_name, other in [
        ("baseline_recent_velocity_2step", baseline),
        ("baseline_damped_velocity", damped),
    ]:
        for weight in weights:
            name = f"grid_tree_{weight:.2f}_{other_name}_{1 - weight:.2f}"
            candidates[name] = blend(tree, other, float(weight))
            grid_rows.append(
                {
                    "model": name,
                    "grid_type": f"tree_vs_{other_name}",
                    "tree_weight": float(weight),
                    "other_weight": float(1 - weight),
                }
            )

    for shrink in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        name = f"shrink_tree_vs_baseline_{shrink:.1f}"
        candidates[name] = residual_shrink(baseline, tree, shrink)
        grid_rows.append(
            {
                "model": name,
                "grid_type": "residual_shrink",
                "tree_weight": float(shrink),
                "other_weight": float(1 - shrink),
            }
        )

        fast_name = f"fast_shrink_tree_vs_baseline_{shrink:.1f}"
        candidates[fast_name] = speed_aware_shrink(baseline, tree, speed_folds, shrink)
        grid_rows.append(
            {
                "model": fast_name,
                "grid_type": "fast_residual_shrink",
                "tree_weight": float(shrink),
                "other_weight": float(1 - shrink),
            }
        )

    return candidates, pd.DataFrame(grid_rows)


def evaluate_candidates(
    candidates: dict[str, np.ndarray],
    target: np.ndarray,
    grid_meta: pd.DataFrame,
) -> pd.DataFrame:
    grid_lookup = grid_meta.set_index("model").to_dict("index") if len(grid_meta) else {}
    rows = []
    for name, pred in candidates.items():
        if name in grid_lookup:
            category = grid_lookup[name]["grid_type"]
            detail = f"tree_weight={grid_lookup[name]['tree_weight']:.2f}"
        elif name.startswith("baseline_") or name == "best_ridge" or name == "extratrees_residual_deeper":
            category = "source"
            detail = ""
        elif name.startswith("fast_"):
            category = "speed_aware"
            detail = "recent_speed_quantile=4"
        elif name.startswith("tree_"):
            category = "fixed_blend"
            detail = ""
        else:
            category = "postprocess"
            detail = ""
        rows.append(summarize_prediction(name, pred, target, category, detail))
    return pd.DataFrame(rows).sort_values("mean_error").reset_index(drop=True)


def stress_summary(
    best_name: str,
    best_pred: np.ndarray,
    base: pd.DataFrame,
    splits: pd.DataFrame,
    target: np.ndarray,
) -> pd.DataFrame:
    errors = calculate_errors(best_pred, target)
    joined = base[["id"]].copy()
    joined["error_3d"] = errors
    joined = joined.merge(splits, on="id", how="left", validate="one_to_one")
    rows = []
    for split_name in SPLIT_COLUMNS:
        for fold, group in joined.groupby(split_name):
            row = {"model": best_name, "split_name": split_name, "fold": int(fold)}
            row.update(metric_row(group["error_3d"]))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["split_name", "fold"]).reset_index(drop=True)


def prediction_frame(
    name: str,
    pred: np.ndarray,
    base: pd.DataFrame,
    target: np.ndarray,
    tree_pred: np.ndarray,
) -> pd.DataFrame:
    err = pred - target
    tree_error = calculate_errors(tree_pred, target)
    error_3d = calculate_errors(pred, target)
    return pd.DataFrame(
        {
            "id": base["id"],
            "model": name,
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
            "tree_error_3d": tree_error,
            "improvement_vs_tree": tree_error - error_3d,
            "recent_speed_3d": base["recent_speed_3d"],
        }
    )


def improvement_summary(frame: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    improved = frame["improvement_vs_tree"] > 0
    rows = [
        {
            "scope": "overall",
            "count": len(frame),
            "improved_count": int(improved.sum()),
            "worsened_count": int((~improved).sum()),
            "improved_rate": float(improved.mean()),
            "mean_improvement": float(frame["improvement_vs_tree"].mean()),
            "median_improvement": float(frame["improvement_vs_tree"].median()),
        }
    ]
    joined = frame[["id", "improvement_vs_tree"]].merge(
        splits[["id", "recent_speed_quantile"]], on="id", how="left"
    )
    fast = joined[joined["recent_speed_quantile"] == 4]
    fast_improved = fast["improvement_vs_tree"] > 0
    rows.append(
        {
            "scope": "recent_speed_quantile_4",
            "count": len(fast),
            "improved_count": int(fast_improved.sum()),
            "worsened_count": int((~fast_improved).sum()),
            "improved_rate": float(fast_improved.mean()),
            "mean_improvement": float(fast["improvement_vs_tree"].mean()),
            "median_improvement": float(fast["improvement_vs_tree"].median()),
        }
    )
    return pd.DataFrame(rows)


def validate_outputs(frame: pd.DataFrame, summary: pd.DataFrame) -> None:
    if len(frame) != 10000:
        raise ValueError(f"Expected 10000 ensemble OOF rows, got {len(frame)}.")
    numeric = frame.drop(columns=["id", "model"]).to_numpy(dtype=float)
    if np.isnan(numeric).any() or np.isinf(numeric).any():
        raise ValueError("Ensemble predictions contain NaN or inf values.")
    source_means = dict(zip(summary["model"], summary["mean_error"], strict=False))
    expected = {
        "baseline_recent_velocity_2step": 0.012940614806511964,
        "extratrees_residual_deeper": 0.012382256902243115,
        "best_ridge": 0.013217779712488368,
    }
    for model, expected_mean in expected.items():
        actual = source_means.get(model)
        if actual is None or not np.isclose(actual, expected_mean, atol=1e-12):
            raise ValueError(f"{model} mean mismatch: expected {expected_mean}, got {actual}")


def write_summary(
    report_dir: Path,
    summary: pd.DataFrame,
    stress: pd.DataFrame,
    improvement: pd.DataFrame,
    top_errors: pd.DataFrame,
    grid_results: pd.DataFrame,
) -> None:
    best = summary.iloc[0]
    speed_stress = stress[stress["split_name"] == "recent_speed_quantile"]
    lines = [
        "# Ensemble And Postprocessing",
        "",
        f"- best_model: `{best['model']}`",
        f"- best_category: `{best['category']}`",
        f"- best_mean_error: {best['mean_error']:.6f} m",
        "",
        "## Ensemble Summary",
        table_markdown(summary.head(30), include_index=False),
        "",
        "## Best Model Recent Speed Stress",
        table_markdown(speed_stress, include_index=False),
        "",
        "## Improvement Vs Tree",
        table_markdown(improvement, include_index=False),
        "",
        "## Grid Search Top Results",
        table_markdown(grid_results.head(30), include_index=False),
        "",
        "## Top Errors",
        table_markdown(top_errors.head(20), include_index=False),
        "",
    ]
    (report_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def append_results(
    results_path: Path,
    summary: pd.DataFrame,
    stress: pd.DataFrame,
    improvement: pd.DataFrame,
) -> None:
    best = summary.iloc[0]
    tree = summary.loc[summary["model"] == "extratrees_residual_deeper"].iloc[0]
    baseline = summary.loc[summary["model"] == "baseline_recent_velocity_2step"].iloc[0]
    fast_worst = stress.loc[stress["mean_error"].idxmax()]
    overall_improvement = improvement[improvement["scope"] == "overall"].iloc[0]
    lines = [
        "",
        "## 2026-05-22: Ensemble And Postprocessing",
        "",
        "### 실행",
        "",
        "```bash",
        "uv run python ensemble_postprocess.py",
        "```",
        "",
        "주요 산출물:",
        "",
        "- `artifacts/models/ensemble/oof_predictions.csv`",
        "- `artifacts/models/ensemble/ensemble_metadata.json`",
        "- `reports/ensemble/ensemble_summary.csv`",
        "- `reports/ensemble/stress_split_summary.csv`",
        "- `reports/ensemble/improvement_summary.csv`",
        "- `reports/ensemble/top_errors.csv`",
        "- `reports/ensemble/grid_search_results.csv`",
        "- `reports/ensemble/summary.md`",
        "",
        "### 결과",
        "",
        f"- best ensemble/postprocessing: `{best['model']}`",
        f"- best mean error: `{best['mean_error']:.6f} m`",
        f"- ExtraTrees mean error: `{tree['mean_error']:.6f} m`",
        f"- recent velocity baseline mean error: `{baseline['mean_error']:.6f} m`",
        f"- best p95/p99: `{best['p95_error']:.6f}` / `{best['p99_error']:.6f}`",
        f"- best hit@5cm: `{best['hit_rate_0.05m']:.4f}`",
        f"- worst recent speed stress fold: `{int(fast_worst['fold'])}` / mean `{fast_worst['mean_error']:.6f} m`",
        f"- improvement vs tree: `{overall_improvement['improved_count']}` improved / `{overall_improvement['worsened_count']}` worsened",
        "",
        "### 해석",
        "",
        "- Ensemble/postprocessing은 ExtraTrees 단일 모델 대비 추가 개선 가능성을 확인하는 단계다.",
        "- best 후보가 ExtraTrees보다 mean error를 낮추면 최종 submission 후보로 채택한다.",
        "- mean 개선이 없고 tail만 개선된다면 최종 선택은 대회 hit radius 가정에 따라 달라진다.",
        "- 빠른 속도 구간에서 개선되지 않으면, 다음 단계에서는 ExtraTrees 단일 모델과 best ensemble을 모두 제출 후보로 유지한다.",
    ]
    with results_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def main() -> None:
    args = parse_args()
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    print("# Ensemble and postprocessing")
    features = pd.read_parquet(args.feature_path)
    splits = pd.read_parquet(args.split_path)
    ridge_oof = pd.read_csv(args.ridge_oof)
    tree_oof = pd.read_csv(args.tree_oof)
    splits = features[["id"]].merge(splits, on="id", how="left", validate="one_to_one")

    base, sources, target = load_sources(features, ridge_oof, tree_oof)
    speed_folds = splits["recent_speed_quantile"].to_numpy()
    candidates, grid_meta = build_candidates(sources, speed_folds)
    summary = evaluate_candidates(candidates, target, grid_meta)

    grid_results = summary[summary["model"].isin(set(grid_meta["model"]))].copy()
    best_name = str(summary.iloc[0]["model"])
    best_pred = candidates[best_name]
    frame = prediction_frame(
        best_name,
        best_pred,
        base,
        target,
        sources["extratrees_residual_deeper"],
    )
    stress = stress_summary(best_name, best_pred, base, splits, target)
    improvement = improvement_summary(frame, splits)
    top_errors = frame.sort_values("error_3d", ascending=False).head(100)
    validate_outputs(frame, summary)

    metadata = {
        "model": best_name,
        "category": str(summary.iloc[0]["category"]),
        "detail": str(summary.iloc[0]["detail"]),
        "mean_error": float(summary.iloc[0]["mean_error"]),
        "p95_error": float(summary.iloc[0]["p95_error"]),
        "p99_error": float(summary.iloc[0]["p99_error"]),
        "hit_rate_0.05m": float(summary.iloc[0]["hit_rate_0.05m"]),
    }
    frame.to_csv(args.artifact_dir / "oof_predictions.csv", index=False)
    (args.artifact_dir / "ensemble_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    summary.to_csv(args.report_dir / "ensemble_summary.csv", index=False)
    stress.to_csv(args.report_dir / "stress_split_summary.csv", index=False)
    improvement.to_csv(args.report_dir / "improvement_summary.csv", index=False)
    top_errors.to_csv(args.report_dir / "top_errors.csv", index=False)
    grid_results.to_csv(args.report_dir / "grid_search_results.csv", index=False)
    write_summary(args.report_dir, summary, stress, improvement, top_errors, grid_results)
    append_results(Path("results.md"), summary, stress, improvement)

    print("\n## Ensemble summary")
    print(summary.head(25).round(6).to_string(index=False))
    print("\n## Improvement vs tree")
    print(improvement.round(6).to_string(index=False))
    print(f"\nWrote ensemble artifacts to: {args.artifact_dir}")
    print(f"Wrote reports to: {args.report_dir}")


if __name__ == "__main__":
    main()
