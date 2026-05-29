from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from eda_report import table_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create R-Hit@1cm-focused submission files.")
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
        "--legacy-tree-model",
        type=Path,
        default=Path("artifacts/models/tree_models/model.joblib"),
    )
    parser.add_argument(
        "--legacy-tree-metadata",
        type=Path,
        default=Path("artifacts/models/tree_models/model_metadata.json"),
    )
    parser.add_argument(
        "--rhit-ensemble-metadata",
        type=Path,
        default=Path("artifacts/models/rhit_ensemble/ensemble_metadata.json"),
    )
    parser.add_argument(
        "--rhit-tree-model",
        type=Path,
        default=Path("artifacts/models/rhit_tree_models/model.joblib"),
    )
    parser.add_argument(
        "--rhit-tree-metadata",
        type=Path,
        default=Path("artifacts/models/rhit_tree_models/model_metadata.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("submissions"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/submission_rhit"))
    parser.add_argument("--results-path", type=Path, default=Path("results.md"))
    return parser.parse_args()


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def pred_cols(prefix: str) -> list[str]:
    return [f"{prefix}_x", f"{prefix}_y", f"{prefix}_z"]


def validate_inputs(
    test: pd.DataFrame,
    sample: pd.DataFrame,
    feature_columns: list[str],
    label: str,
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
    missing = [col for col in feature_columns if col not in test.columns]
    if missing:
        raise ValueError(f"{label}: missing model feature columns: {missing[:10]}")
    numeric = test[feature_columns].to_numpy(dtype=float)
    if np.isnan(numeric).any() or np.isinf(numeric).any():
        raise ValueError(f"{label}: model features contain NaN or inf values.")


def make_submission_frame(sample: pd.DataFrame, test_ids: pd.Series, pred: np.ndarray) -> pd.DataFrame:
    predictions = pd.DataFrame(
        {
            "id": test_ids,
            "x": pred[:, 0],
            "y": pred[:, 1],
            "z": pred[:, 2],
        }
    )
    ordered = predictions.set_index("id").loc[sample["id"], ["x", "y", "z"]].reset_index()
    submission = sample.copy()
    submission[["x", "y", "z"]] = ordered[["x", "y", "z"]].to_numpy(dtype=float)
    return submission


def validate_submission(
    filename: str,
    submission: pd.DataFrame,
    sample: pd.DataFrame,
    model_name: str,
    oof_hit: float | None,
    oof_mean_error: float | None,
) -> dict[str, object]:
    if list(submission.columns) != ["id", "x", "y", "z"]:
        raise ValueError(f"{filename}: invalid columns {list(submission.columns)}")
    if not submission["id"].equals(sample["id"]):
        raise ValueError(f"{filename}: id order differs from sample submission.")
    coords = submission[["x", "y", "z"]].to_numpy(dtype=float)
    if np.isnan(coords).any() or np.isinf(coords).any():
        raise ValueError(f"{filename}: contains NaN or inf coordinates.")
    return {
        "submission": filename,
        "model": model_name,
        "rows": int(len(submission)),
        "oof_hit_rate_0.01m": np.nan if oof_hit is None else float(oof_hit),
        "oof_mean_error": np.nan if oof_mean_error is None else float(oof_mean_error),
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


def make_speed_bins(values: pd.Series, thresholds: list[float]) -> np.ndarray:
    bins = np.zeros(len(values), dtype=int)
    arr = values.to_numpy(dtype=float)
    for threshold in thresholds:
        bins += arr > float(threshold)
    return bins


def parse_tree_baseline_weight(rule: str) -> float:
    match = re.fullmatch(
        r"tree_(?P<tree>\d+\.\d+)_baseline_recent_velocity_2step_(?P<baseline>\d+\.\d+)",
        rule,
    )
    if not match:
        raise ValueError(f"Unsupported speed-bin ensemble rule: {rule}")
    return float(match.group("tree"))


def apply_rhit_speed_ensemble(
    baseline: np.ndarray,
    tree: np.ndarray,
    speed_bins: np.ndarray,
    metadata: dict[str, object],
) -> np.ndarray:
    rule = metadata["rule"]
    if not isinstance(rule, dict) or rule.get("type") != "speed_bin_best":
        raise ValueError(f"Unsupported R-Hit ensemble rule: {rule}")
    bin_rules = rule.get("bins")
    if not isinstance(bin_rules, dict):
        raise ValueError("R-Hit ensemble metadata is missing bin rules.")
    pred = np.zeros_like(tree)
    for bin_id, rule_name in bin_rules.items():
        mask = speed_bins == int(bin_id)
        tree_weight = parse_tree_baseline_weight(str(rule_name))
        pred[mask] = tree_weight * tree[mask] + (1.0 - tree_weight) * baseline[mask]
    return pred


def apply_rhit_tree_postprocess(
    baseline: np.ndarray,
    raw_tree: np.ndarray,
    speed_bins: np.ndarray,
    metadata: dict[str, object],
) -> np.ndarray:
    postprocess = metadata.get("postprocess")
    if not isinstance(postprocess, dict):
        raise ValueError("R-Hit tree metadata is missing postprocess.")
    if postprocess.get("type") != "speed_bin_shrink":
        raise ValueError(f"Unsupported R-Hit tree postprocess: {postprocess}")
    rules = postprocess.get("speed_bin_shrink_rules")
    if not isinstance(rules, dict):
        raise ValueError("R-Hit tree metadata is missing speed-bin shrink rules.")
    residual = raw_tree - baseline
    pred = np.zeros_like(raw_tree)
    for bin_id, shrink in rules.items():
        mask = speed_bins == int(bin_id)
        pred[mask] = baseline[mask] + float(shrink) * residual[mask]
    return pred


def distance_summary(left_name: str, left: np.ndarray, right_name: str, right: np.ndarray) -> dict[str, object]:
    dist = np.linalg.norm(left - right, axis=1)
    return {
        "left": left_name,
        "right": right_name,
        "mean_distance": float(dist.mean()),
        "median_distance": float(np.quantile(dist, 0.50)),
        "p95_distance": float(np.quantile(dist, 0.95)),
        "p99_distance": float(np.quantile(dist, 0.99)),
        "max_distance": float(dist.max()),
    }


def write_report(
    report_dir: Path,
    submission_summary: pd.DataFrame,
    shift_summary: pd.DataFrame,
    speed_bin_summary: pd.DataFrame,
    priority: list[str],
) -> None:
    lines = [
        "# R-Hit@1cm Submission Candidates",
        "",
        "## Submission Priority",
        "",
        *[f"{idx + 1}. `{name}`" for idx, name in enumerate(priority)],
        "",
        "## Submission Summary",
        table_markdown(submission_summary, include_index=False),
        "",
        "## Test Speed Bin Summary",
        table_markdown(speed_bin_summary, include_index=False),
        "",
        "## Prediction Shift Summary",
        table_markdown(shift_summary, include_index=False),
        "",
    ]
    (report_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def append_results(
    results_path: Path,
    submission_summary: pd.DataFrame,
    speed_bin_summary: pd.DataFrame,
    priority: list[str],
) -> None:
    best = submission_summary[submission_summary["submission"] == priority[0]].iloc[0]
    speed = submission_summary[
        submission_summary["submission"] == "submission_rhit_speed_aware.csv"
    ].iloc[0]
    lines = [
        "",
        "## 2026-05-29: Hit@1cm Submission Candidates",
        "",
        "### 실행",
        "",
        "```bash",
        "uv run python make_rhit_submissions.py",
        "```",
        "",
        "주요 산출물:",
        "",
        "- `submissions/submission_rhit_best.csv`",
        "- `submissions/submission_rhit_tree_best.csv`",
        "- `submissions/submission_rhit_speed_aware.csv`",
        "- `submissions/submission_extratrees_residual_deeper.csv`",
        "- `submissions/submission_recent_velocity_2step.csv`",
        "- `reports/submission_rhit/submission_summary.csv`",
        "- `reports/submission_rhit/prediction_shift_summary.csv`",
        "- `reports/submission_rhit/speed_bin_summary.csv`",
        "- `reports/submission_rhit/summary.md`",
        "",
        "### 결과",
        "",
        f"- OOF 기준 1순위 제출 파일: `{priority[0]}`",
        f"- 1순위 OOF hit@1cm: `{best['oof_hit_rate_0.01m']:.4f}`",
        f"- speed-aware 후보: `submission_rhit_speed_aware.csv` / OOF `{speed['oof_hit_rate_0.01m']:.4f}`",
        "- 모든 제출 파일은 `data/sample_submission.csv`와 동일한 `id` 순서 및 `id,x,y,z` 컬럼을 유지한다.",
        "",
        "### 해석",
        "",
        "- `submission_rhit_best.csv`는 10번 best tree speed-bin shrink 후보이므로 OOF 기준 최우선 제출 대상이다.",
        "- `submission_rhit_speed_aware.csv`는 9번 best speed-bin ensemble 후보이고, fast speed bin 성능이 상대적으로 좋아 보조 제출 후보로 유지한다.",
        "- 다음 단계는 실제 public score를 `reports/leaderboard/submission_scores.csv`와 `results.md`에 누적하는 것이다.",
        "",
        "### Test Speed Bin Counts",
        "",
        table_markdown(speed_bin_summary, include_index=False),
    ]
    with results_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    print("# Make R-Hit submissions")
    test = pd.read_parquet(args.test_feature_path)
    sample = pd.read_csv(args.sample_submission)
    legacy_metadata = load_json(args.legacy_tree_metadata)
    rhit_ensemble_metadata = load_json(args.rhit_ensemble_metadata)
    rhit_tree_metadata = load_json(args.rhit_tree_metadata)

    legacy_feature_cols = list(legacy_metadata["feature_columns"])
    rhit_feature_cols = list(rhit_tree_metadata["feature_columns"])
    validate_inputs(test, sample, legacy_feature_cols, "legacy_tree")
    validate_inputs(test, sample, rhit_feature_cols, "rhit_tree")

    baseline = test[pred_cols("recent_velocity_2step_pred")].to_numpy(dtype=float)
    legacy_model = joblib.load(args.legacy_tree_model)
    legacy_residual = legacy_model.predict(test[legacy_feature_cols].to_numpy(dtype=float))
    legacy_tree = baseline + legacy_residual

    rhit_model = joblib.load(args.rhit_tree_model)
    rhit_residual = rhit_model.predict(test[rhit_feature_cols].to_numpy(dtype=float))
    rhit_tree_raw = baseline + rhit_residual

    thresholds = rhit_ensemble_metadata["source_metadata"]["speed_thresholds"]
    speed_bins = make_speed_bins(test["recent_speed_3d"], list(thresholds))
    rhit_speed_aware = apply_rhit_speed_ensemble(
        baseline,
        legacy_tree,
        speed_bins,
        rhit_ensemble_metadata,
    )
    rhit_tree_best = apply_rhit_tree_postprocess(
        baseline,
        rhit_tree_raw,
        speed_bins,
        rhit_tree_metadata,
    )

    prediction_map = {
        "submission_rhit_best.csv": (
            rhit_tree_best,
            str(rhit_tree_metadata["model"]),
            float(rhit_tree_metadata["hit_rate_0.01m"]),
            float(rhit_tree_metadata["mean_error"]),
        ),
        "submission_rhit_tree_best.csv": (
            rhit_tree_best,
            str(rhit_tree_metadata["model"]),
            float(rhit_tree_metadata["hit_rate_0.01m"]),
            float(rhit_tree_metadata["mean_error"]),
        ),
        "submission_rhit_speed_aware.csv": (
            rhit_speed_aware,
            str(rhit_ensemble_metadata["model"]),
            float(rhit_ensemble_metadata["hit_rate_0.01m"]),
            float(rhit_ensemble_metadata["mean_error"]),
        ),
        "submission_extratrees_residual_deeper.csv": (
            legacy_tree,
            "extratrees_residual_deeper",
            0.5975,
            0.012382256902243115,
        ),
        "submission_recent_velocity_2step.csv": (
            baseline,
            "baseline_recent_velocity_2step",
            0.5788,
            0.012940614806511964,
        ),
    }

    submission_rows = []
    submission_frames: dict[str, pd.DataFrame] = {}
    for filename, (pred, model_name, oof_hit, oof_mean) in prediction_map.items():
        submission = make_submission_frame(sample, test["id"], pred)
        submission_rows.append(
            validate_submission(filename, submission, sample, model_name, oof_hit, oof_mean)
        )
        submission.to_csv(args.output_dir / filename, index=False)
        submission_frames[filename] = submission

    if not submission_frames["submission_rhit_best.csv"].equals(
        submission_frames["submission_rhit_tree_best.csv"]
    ):
        raise ValueError("submission_rhit_best.csv and submission_rhit_tree_best.csv differ.")

    speed_bin_summary = (
        pd.DataFrame({"recent_speed_bin": speed_bins})
        .value_counts("recent_speed_bin")
        .rename_axis("recent_speed_bin")
        .reset_index(name="count")
        .sort_values("recent_speed_bin")
    )
    shift_summary = pd.DataFrame(
        [
            distance_summary("baseline", baseline, "rhit_tree_best", rhit_tree_best),
            distance_summary("baseline", baseline, "rhit_speed_aware", rhit_speed_aware),
            distance_summary("rhit_speed_aware", rhit_speed_aware, "rhit_tree_best", rhit_tree_best),
            distance_summary("legacy_extratrees", legacy_tree, "rhit_tree_best", rhit_tree_best),
            distance_summary("legacy_extratrees", legacy_tree, "rhit_speed_aware", rhit_speed_aware),
        ]
    )
    submission_summary = pd.DataFrame(submission_rows).sort_values(
        ["oof_hit_rate_0.01m", "oof_mean_error"],
        ascending=[False, True],
    )
    priority = [
        "submission_rhit_best.csv",
        "submission_rhit_speed_aware.csv",
        "submission_extratrees_residual_deeper.csv",
        "submission_recent_velocity_2step.csv",
    ]

    submission_summary.to_csv(args.report_dir / "submission_summary.csv", index=False)
    shift_summary.to_csv(args.report_dir / "prediction_shift_summary.csv", index=False)
    speed_bin_summary.to_csv(args.report_dir / "speed_bin_summary.csv", index=False)
    write_report(args.report_dir, submission_summary, shift_summary, speed_bin_summary, priority)
    append_results(args.results_path, submission_summary, speed_bin_summary, priority)

    print("\n## Submission summary")
    print(submission_summary.round(6).to_string(index=False))
    print("\n## Test speed bin summary")
    print(speed_bin_summary.to_string(index=False))
    print("\n## Prediction shift summary")
    print(shift_summary.round(6).to_string(index=False))
    print(f"\nWrote submissions to: {args.output_dir}")
    print(f"Wrote report to: {args.report_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
