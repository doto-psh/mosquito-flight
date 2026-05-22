from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eda_report import table_markdown


SPLIT_COLUMNS = [
    "random_kfold",
    "last_x_quantile",
    "last_y_quantile",
    "last_z_quantile",
    "recent_speed_quantile",
    "target_distance_quantile_diagnostic",
]
HIT_THRESHOLDS = [0.01, 0.02, 0.03, 0.05, 0.10]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create validation split assignments and baseline validation reports."
    )
    parser.add_argument(
        "--feature-path",
        type=Path,
        default=Path("artifacts/features/train_features.parquet"),
    )
    parser.add_argument(
        "--baseline-errors-path",
        type=Path,
        default=Path("reports/baseline_eval/baseline_errors.csv"),
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("artifacts/validation"),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports/validation"),
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def make_random_kfold(n_rows: int, n_splits: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_rows)
    folds = np.empty(n_rows, dtype=int)
    fold_sizes = np.full(n_splits, n_rows // n_splits, dtype=int)
    fold_sizes[: n_rows % n_splits] += 1
    start = 0
    for fold, size in enumerate(fold_sizes):
        indices = order[start : start + size]
        folds[indices] = fold
        start += size
    return folds


def make_quantile_folds(values: pd.Series, n_splits: int) -> pd.Series:
    ranked = values.rank(method="first")
    return pd.qcut(ranked, q=n_splits, labels=False).astype(int)


def build_split_assignments(features: pd.DataFrame, n_splits: int, seed: int) -> pd.DataFrame:
    assignments = pd.DataFrame({"id": features["id"]})
    assignments["random_kfold"] = make_random_kfold(len(features), n_splits, seed)
    assignments["last_x_quantile"] = make_quantile_folds(features["last_x"], n_splits)
    assignments["last_y_quantile"] = make_quantile_folds(features["last_y"], n_splits)
    assignments["last_z_quantile"] = make_quantile_folds(features["last_z"], n_splits)
    assignments["recent_speed_quantile"] = make_quantile_folds(
        features["recent_speed_3d"], n_splits
    )
    assignments["target_distance_quantile_diagnostic"] = make_quantile_folds(
        features["target_distance_from_last"], n_splits
    )
    return assignments


def validate_assignments(assignments: pd.DataFrame, n_splits: int) -> None:
    if len(assignments) != 10000:
        raise ValueError(f"Expected 10000 split assignment rows, got {len(assignments)}.")
    if assignments["id"].duplicated().any():
        raise ValueError("Split assignments contain duplicate ids.")
    expected_values = set(range(n_splits))
    for col in SPLIT_COLUMNS:
        values = set(assignments[col].dropna().astype(int).unique())
        if values != expected_values:
            raise ValueError(f"{col} has unexpected fold values: {sorted(values)}")
        if assignments[col].isna().any():
            raise ValueError(f"{col} contains missing fold values.")


def validate_baseline_errors(errors: pd.DataFrame) -> None:
    required = {"id", "baseline", "error_3d"}
    missing = required - set(errors.columns)
    if missing:
        raise ValueError(f"baseline_errors is missing columns: {sorted(missing)}")
    if errors["error_3d"].isna().any():
        raise ValueError("baseline_errors contains NaN error_3d values.")
    if (errors["error_3d"] < 0).any():
        raise ValueError("baseline_errors contains negative error_3d values.")
    counts = errors.groupby("baseline")["id"].nunique()
    bad = counts[counts != 10000]
    if len(bad):
        raise ValueError(f"Unexpected baseline id counts: {bad.to_dict()}")


def metric_row(errors: pd.Series) -> dict[str, float | int]:
    row: dict[str, float | int] = {
        "count": int(errors.count()),
        "mean_error": float(errors.mean()),
        "std_error": float(errors.std(ddof=1)),
        "median_error": float(errors.quantile(0.50)),
        "p95_error": float(errors.quantile(0.95)),
        "p99_error": float(errors.quantile(0.99)),
        "max_error": float(errors.max()),
    }
    for threshold in HIT_THRESHOLDS:
        row[f"hit_rate_{threshold:.2f}m"] = float((errors <= threshold).mean())
    return row


def summarize_overall(errors: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for baseline, group in errors.groupby("baseline"):
        row = {"baseline": baseline}
        row.update(metric_row(group["error_3d"]))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean_error").reset_index(drop=True)


def summarize_by_split(errors: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    joined = errors.merge(assignments, on="id", how="left", validate="many_to_one")
    if joined[SPLIT_COLUMNS].isna().any().any():
        raise ValueError("Some baseline error rows did not receive split assignments.")

    rows = []
    for split_name in SPLIT_COLUMNS:
        for (baseline, fold), group in joined.groupby(["baseline", split_name]):
            row = {
                "split_name": split_name,
                "baseline": baseline,
                "fold": int(fold),
            }
            row.update(metric_row(group["error_3d"]))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["split_name", "baseline", "fold"]).reset_index(
        drop=True
    )


def summarize_worst_folds(by_split: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split_name, baseline), group in by_split.groupby(["split_name", "baseline"]):
        worst_mean = group.loc[group["mean_error"].idxmax()]
        worst_p95 = group.loc[group["p95_error"].idxmax()]
        worst_p99 = group.loc[group["p99_error"].idxmax()]
        rows.append(
            {
                "split_name": split_name,
                "baseline": baseline,
                "worst_mean_fold": int(worst_mean["fold"]),
                "worst_mean_error": float(worst_mean["mean_error"]),
                "worst_p95_fold": int(worst_p95["fold"]),
                "worst_p95_error": float(worst_p95["p95_error"]),
                "worst_p99_fold": int(worst_p99["fold"]),
                "worst_p99_error": float(worst_p99["p99_error"]),
            }
        )
    return pd.DataFrame(rows).sort_values(["split_name", "worst_mean_error"]).reset_index(
        drop=True
    )


def split_diagnostics(assignments: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    diagnostic_features = [
        "last_x",
        "last_y",
        "last_z",
        "recent_speed_3d",
        "target_distance_from_last",
        "target_distance_from_recent_velocity_2step",
    ]
    joined = assignments.merge(features[["id", *diagnostic_features]], on="id", how="left")
    rows = []
    for split_name in SPLIT_COLUMNS:
        for fold, group in joined.groupby(split_name):
            row = {
                "split_name": split_name,
                "fold": int(fold),
                "count": len(group),
            }
            for feature in diagnostic_features:
                row[f"{feature}_mean"] = float(group[feature].mean())
                row[f"{feature}_min"] = float(group[feature].min())
                row[f"{feature}_max"] = float(group[feature].max())
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["split_name", "fold"]).reset_index(drop=True)


def assert_baseline_reproduction(overall: pd.DataFrame) -> None:
    row = overall.loc[overall["baseline"] == "recent_velocity_2step"]
    if row.empty:
        raise ValueError("recent_velocity_2step is missing from baseline summary.")
    mean_error = float(row.iloc[0]["mean_error"])
    if not np.isclose(mean_error, 0.012940614806511964, atol=1e-12):
        raise ValueError(
            f"recent_velocity_2step mean mismatch: expected 0.012940614806511964, got {mean_error}"
        )


def write_summary(
    report_dir: Path,
    overall: pd.DataFrame,
    by_split: pd.DataFrame,
    worst: pd.DataFrame,
    diagnostics: pd.DataFrame,
    n_splits: int,
) -> None:
    random_recent = by_split[
        (by_split["split_name"] == "random_kfold")
        & (by_split["baseline"] == "recent_velocity_2step")
    ][["fold", "count", "mean_error", "p95_error", "p99_error", "hit_rate_0.05m"]]
    worst_recent = worst[worst["baseline"] == "recent_velocity_2step"][
        ["split_name", "worst_mean_fold", "worst_mean_error", "worst_p95_error", "worst_p99_error"]
    ]
    diagnostic_counts = diagnostics[["split_name", "fold", "count"]]

    lines = [
        "# Validation Strategy",
        "",
        f"- n_splits: {n_splits}",
        f"- split_count: {len(SPLIT_COLUMNS)}",
        f"- hit_thresholds_m: {', '.join(f'{x:.2f}' for x in HIT_THRESHOLDS)}",
        "",
        "## Overall Baseline Summary",
        table_markdown(overall, include_index=False),
        "",
        "## Random KFold: recent_velocity_2step",
        table_markdown(random_recent, include_index=False),
        "",
        "## Worst Fold Summary: recent_velocity_2step",
        table_markdown(worst_recent, include_index=False),
        "",
        "## Split Fold Counts",
        table_markdown(diagnostic_counts, include_index=False),
        "",
    ]
    (report_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def append_results(
    results_path: Path,
    overall: pd.DataFrame,
    worst: pd.DataFrame,
    by_split: pd.DataFrame,
) -> None:
    best = overall.iloc[0]
    recent = overall.loc[overall["baseline"] == "recent_velocity_2step"].iloc[0]
    damped = overall.loc[overall["baseline"] == "damped_velocity"].iloc[0]
    random_recent = by_split[
        (by_split["split_name"] == "random_kfold")
        & (by_split["baseline"] == "recent_velocity_2step")
    ]
    random_mean_min = random_recent["mean_error"].min()
    random_mean_max = random_recent["mean_error"].max()
    recent_worst = worst[worst["baseline"] == "recent_velocity_2step"].copy()
    hardest = recent_worst.loc[recent_worst["worst_mean_error"].idxmax()]

    lines = [
        "",
        "## 2026-05-22: Validation Strategy",
        "",
        "### 실행",
        "",
        "```bash",
        "uv run python validation_strategy.py",
        "```",
        "",
        "주요 산출물:",
        "",
        "- `artifacts/validation/split_assignments.csv`",
        "- `artifacts/validation/split_assignments.parquet`",
        "- `reports/validation/baseline_overall_summary.csv`",
        "- `reports/validation/baseline_by_split.csv`",
        "- `reports/validation/baseline_worst_fold_summary.csv`",
        "- `reports/validation/split_diagnostics.csv`",
        "- `reports/validation/summary.md`",
        "",
        "### 결과",
        "",
        f"- 전체 기준 최고 baseline: `{best['baseline']}` / mean error `{best['mean_error']:.6f} m`",
        f"- `recent_velocity_2step`: mean `{recent['mean_error']:.6f}`, p95 `{recent['p95_error']:.6f}`, p99 `{recent['p99_error']:.6f}`, hit@5cm `{recent['hit_rate_0.05m']:.4f}`",
        f"- `damped_velocity`: mean `{damped['mean_error']:.6f}`, p95 `{damped['p95_error']:.6f}`, p99 `{damped['p99_error']:.6f}`, hit@5cm `{damped['hit_rate_0.05m']:.4f}`",
        f"- random KFold에서 `recent_velocity_2step` fold mean range: `{random_mean_min:.6f}` ~ `{random_mean_max:.6f}`",
        f"- `recent_velocity_2step`의 worst mean split: `{hardest['split_name']}` fold `{int(hardest['worst_mean_fold'])}` / `{hardest['worst_mean_error']:.6f} m`",
        "",
        "### 해석",
        "",
        "- random KFold는 fold별 평균 오차 범위가 좁으면 안정적인 기본 검증 기준으로 사용할 수 있다.",
        "- 위치/속도 quantile split은 특정 구간에서 baseline이 약해지는지 확인하는 stress test 역할을 한다.",
        "- target distance quantile split은 label 기반이므로 모델 선택용으로 쓰지 않고, 난이도별 진단 지표로만 사용한다.",
        "- 이후 ML 모델은 random KFold 평균 성능을 기본으로 보되, quantile split의 worst fold와 hit-rate proxy도 함께 비교해야 한다.",
        "- 평균 오차만 개선하고 tail error나 hit-rate가 나빠지는 모델은 대회 목표와 맞지 않을 수 있다.",
    ]
    with results_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def main() -> None:
    args = parse_args()
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    print("# Validation strategy")
    print(f"feature_path: {args.feature_path}")
    print(f"baseline_errors_path: {args.baseline_errors_path}")
    print(f"n_splits: {args.n_splits}, seed: {args.seed}")

    features = pd.read_parquet(args.feature_path)
    errors = pd.read_csv(args.baseline_errors_path)
    validate_baseline_errors(errors)

    assignments = build_split_assignments(features, args.n_splits, args.seed)
    validate_assignments(assignments, args.n_splits)

    overall = summarize_overall(errors)
    by_split = summarize_by_split(errors, assignments)
    worst = summarize_worst_folds(by_split)
    diagnostics = split_diagnostics(assignments, features)
    assert_baseline_reproduction(overall)

    assignments.to_csv(args.artifact_dir / "split_assignments.csv", index=False)
    assignments.to_parquet(args.artifact_dir / "split_assignments.parquet", index=False)
    overall.to_csv(args.report_dir / "baseline_overall_summary.csv", index=False)
    by_split.to_csv(args.report_dir / "baseline_by_split.csv", index=False)
    worst.to_csv(args.report_dir / "baseline_worst_fold_summary.csv", index=False)
    diagnostics.to_csv(args.report_dir / "split_diagnostics.csv", index=False)
    write_summary(args.report_dir, overall, by_split, worst, diagnostics, args.n_splits)
    append_results(Path("results.md"), overall, worst, by_split)

    print("\n## Overall baseline summary")
    print(overall.round(6).to_string(index=False))
    print("\n## recent_velocity_2step random KFold")
    print(
        by_split[
            (by_split["split_name"] == "random_kfold")
            & (by_split["baseline"] == "recent_velocity_2step")
        ][["fold", "count", "mean_error", "p95_error", "p99_error", "hit_rate_0.05m"]]
        .round(6)
        .to_string(index=False)
    )
    print(f"\nWrote split assignments to: {args.artifact_dir}")
    print(f"Wrote validation reports to: {args.report_dir}")


if __name__ == "__main__":
    main()
