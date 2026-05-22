from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from eda_report import table_markdown


FAST_SPEED_THRESHOLD = 0.926519


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create competition submission files.")
    parser.add_argument(
        "--test-feature-path",
        type=Path,
        default=Path("artifacts/features/test_features.parquet"),
    )
    parser.add_argument(
        "--sample-submission",
        type=Path,
        default=Path("data/sample_submission.csv"),
    )
    parser.add_argument(
        "--tree-model-path",
        type=Path,
        default=Path("artifacts/models/tree_models/model.joblib"),
    )
    parser.add_argument(
        "--tree-metadata-path",
        type=Path,
        default=Path("artifacts/models/tree_models/model_metadata.json"),
    )
    parser.add_argument(
        "--ensemble-metadata-path",
        type=Path,
        default=Path("artifacts/models/ensemble/ensemble_metadata.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("submissions"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/submission"))
    return parser.parse_args()


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def pred_cols(prefix: str) -> list[str]:
    return [f"{prefix}_x", f"{prefix}_y", f"{prefix}_z"]


def validate_inputs(
    test: pd.DataFrame,
    sample: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    if len(test) != 10000:
        raise ValueError(f"Expected 10000 test feature rows, got {len(test)}.")
    if len(sample) != 10000:
        raise ValueError(f"Expected 10000 sample submission rows, got {len(sample)}.")
    if list(sample.columns) != ["id", "x", "y", "z"]:
        raise ValueError(f"Unexpected sample submission columns: {list(sample.columns)}")
    if test["id"].duplicated().any() or sample["id"].duplicated().any():
        raise ValueError("Duplicate ids found in test features or sample submission.")
    if set(test["id"]) != set(sample["id"]):
        raise ValueError("Test feature ids and sample submission ids do not match.")
    missing_features = [col for col in feature_columns if col not in test.columns]
    if missing_features:
        raise ValueError(f"Test features are missing model columns: {missing_features[:10]}")
    numeric = test[feature_columns].to_numpy(dtype=float)
    if np.isnan(numeric).any() or np.isinf(numeric).any():
        raise ValueError("Test model features contain NaN or inf values.")


def make_submission_frame(
    sample: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    pred = predictions.set_index("id").loc[sample["id"], ["x", "y", "z"]].reset_index()
    submission = sample.copy()
    submission[["x", "y", "z"]] = pred[["x", "y", "z"]].to_numpy(dtype=float)
    return submission


def validate_submission(name: str, submission: pd.DataFrame, sample: pd.DataFrame) -> dict[str, object]:
    if list(submission.columns) != ["id", "x", "y", "z"]:
        raise ValueError(f"{name}: invalid columns {list(submission.columns)}")
    if not submission["id"].equals(sample["id"]):
        raise ValueError(f"{name}: id order differs from sample submission.")
    coords = submission[["x", "y", "z"]].to_numpy(dtype=float)
    if np.isnan(coords).any() or np.isinf(coords).any():
        raise ValueError(f"{name}: contains NaN or inf coordinates.")
    return {
        "submission": name,
        "rows": len(submission),
        "x_mean": float(submission["x"].mean()),
        "y_mean": float(submission["y"].mean()),
        "z_mean": float(submission["z"].mean()),
        "x_min": float(submission["x"].min()),
        "x_max": float(submission["x"].max()),
        "y_min": float(submission["y"].min()),
        "y_max": float(submission["y"].max()),
        "z_min": float(submission["z"].min()),
        "z_max": float(submission["z"].max()),
    }


def distance_summary(
    left_name: str,
    left: np.ndarray,
    right_name: str,
    right: np.ndarray,
) -> dict[str, object]:
    distance = np.linalg.norm(left - right, axis=1)
    return {
        "left": left_name,
        "right": right_name,
        "mean_distance": float(distance.mean()),
        "median_distance": float(np.quantile(distance, 0.5)),
        "p95_distance": float(np.quantile(distance, 0.95)),
        "p99_distance": float(np.quantile(distance, 0.99)),
        "max_distance": float(distance.max()),
    }


def write_report(
    report_dir: Path,
    submission_summary: pd.DataFrame,
    shift_summary: pd.DataFrame,
    fast_count: int,
    final_name: str,
) -> None:
    lines = [
        "# Submission Pipeline",
        "",
        f"- final_submission: `{final_name}`",
        f"- fast_speed_threshold: {FAST_SPEED_THRESHOLD:.6f}",
        f"- fast_speed_rule_applied_count: {fast_count}",
        "",
        "## Submission Summary",
        table_markdown(submission_summary, include_index=False),
        "",
        "## Prediction Shift Summary",
        table_markdown(shift_summary, include_index=False),
        "",
    ]
    (report_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def append_results(
    results_path: Path,
    submission_summary: pd.DataFrame,
    shift_summary: pd.DataFrame,
    fast_count: int,
    final_name: str,
) -> None:
    lines = [
        "",
        "## 2026-05-22: Submission Pipeline",
        "",
        "### 실행",
        "",
        "```bash",
        "uv run python make_submission.py",
        "```",
        "",
        "주요 산출물:",
        "",
        "- `submissions/submission_recent_velocity_2step.csv`",
        "- `submissions/submission_extratrees_residual_deeper.csv`",
        "- `submissions/submission_fast_shrink_tree_vs_baseline_0.5.csv`",
        "- `submissions/submission_final.csv`",
        "- `reports/submission/submission_summary.csv`",
        "- `reports/submission/prediction_shift_summary.csv`",
        "- `reports/submission/summary.md`",
        "",
        "### 결과",
        "",
        f"- final submission: `{final_name}`",
        f"- row count: `{int(submission_summary.iloc[0]['rows'])}`",
        f"- fast speed rule 적용 test 샘플 수: `{fast_count}`",
        "- 모든 제출 파일은 `data/sample_submission.csv`의 `id` 순서와 컬럼 순서를 유지한다.",
        "",
        "### 해석",
        "",
        "- `submission_final.csv`는 OOF mean error가 가장 낮았던 ensemble 규칙을 test에 적용한 파일이다.",
        "- 명중률/tail 안정성을 더 우선하는 경우를 대비해 ExtraTrees 단일 모델 제출 파일도 함께 생성했다.",
        "- fast speed rule은 train의 recent speed 상위 20% 기준 threshold를 test에 적용한 deterministic postprocessing이다.",
        "- 다음 단계는 제출 후 리더보드 결과를 `results.md`에 기록하고, public score 기준으로 최종 후보를 선택하는 것이다.",
    ]
    with results_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    print("# Make submissions")
    test = pd.read_parquet(args.test_feature_path)
    sample = pd.read_csv(args.sample_submission)
    tree_metadata = load_json(args.tree_metadata_path)
    ensemble_metadata = load_json(args.ensemble_metadata_path)
    feature_columns = list(tree_metadata["feature_columns"])
    validate_inputs(test, sample, feature_columns)

    model = joblib.load(args.tree_model_path)
    predicted_residual = model.predict(test[feature_columns].to_numpy(dtype=float))
    baseline_pred = test[pred_cols("recent_velocity_2step_pred")].to_numpy(dtype=float)
    damped_pred = test[pred_cols("damped_velocity_pred")].to_numpy(dtype=float)
    tree_pred = baseline_pred + predicted_residual

    fast_mask = test["recent_speed_3d"].to_numpy(dtype=float) >= FAST_SPEED_THRESHOLD
    ensemble_pred = tree_pred.copy()
    ensemble_pred[fast_mask] = 0.5 * tree_pred[fast_mask] + 0.5 * baseline_pred[fast_mask]

    prediction_map = {
        "submission_recent_velocity_2step.csv": baseline_pred,
        "submission_extratrees_residual_deeper.csv": tree_pred,
        "submission_fast_shrink_tree_vs_baseline_0.5.csv": ensemble_pred,
        "submission_final.csv": ensemble_pred,
    }

    submission_rows = []
    frames: dict[str, pd.DataFrame] = {}
    for filename, pred in prediction_map.items():
        predictions = pd.DataFrame(
            {
                "id": test["id"],
                "x": pred[:, 0],
                "y": pred[:, 1],
                "z": pred[:, 2],
            }
        )
        submission = make_submission_frame(sample, predictions)
        summary = validate_submission(filename, submission, sample)
        submission.to_csv(args.output_dir / filename, index=False)
        submission_rows.append(summary)
        frames[filename] = submission

    shift_rows = [
        distance_summary("recent_velocity_2step", baseline_pred, "extratrees", tree_pred),
        distance_summary("extratrees", tree_pred, "ensemble", ensemble_pred),
        distance_summary("recent_velocity_2step", baseline_pred, "ensemble", ensemble_pred),
        distance_summary("damped_velocity", damped_pred, "ensemble", ensemble_pred),
    ]
    submission_summary = pd.DataFrame(submission_rows)
    shift_summary = pd.DataFrame(shift_rows)

    submission_summary.to_csv(args.report_dir / "submission_summary.csv", index=False)
    shift_summary.to_csv(args.report_dir / "prediction_shift_summary.csv", index=False)
    write_report(
        args.report_dir,
        submission_summary,
        shift_summary,
        int(fast_mask.sum()),
        "submission_final.csv",
    )
    append_results(
        Path("results.md"),
        submission_summary,
        shift_summary,
        int(fast_mask.sum()),
        "submission_final.csv",
    )

    print("\n## Submission summary")
    print(submission_summary.round(6).to_string(index=False))
    print("\n## Prediction shift summary")
    print(shift_summary.round(6).to_string(index=False))
    print(f"\nTree model: {tree_metadata['model']}")
    print(f"Ensemble rule: {ensemble_metadata['model']}")
    print(f"Fast speed rule applied count: {int(fast_mask.sum())}")
    print(f"Wrote submissions to: {args.output_dir}")
    print(f"Wrote report to: {args.report_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
