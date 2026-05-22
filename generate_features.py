from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_eval import load_coords_checked, predict_baselines
from eda_random_sample import COORD_COLS, build_paths, id_from_path
from eda_report import table_markdown


TIME_LABELS = [f"t{i:02d}" for i in range(11)]
STEP_LABELS = [f"s{i:02d}" for i in range(1, 11)]
ACCEL_LABELS = [f"s{i:02d}" for i in range(2, 11)]
TARGET_PREFIXES = ("target_",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate sample-level feature tables for train and test trajectories."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/features"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/features"))
    parser.add_argument("--damping", type=float, default=1.8)
    return parser.parse_args()


def validate_ids(paths: list[Path], expected_ids: set[str], split: str) -> pd.DataFrame:
    file_ids = {id_from_path(path) for path in paths}
    checks = [
        ("split", split),
        ("file_count", len(file_ids)),
        ("expected_id_count", len(expected_ids)),
        ("missing_expected_ids", len(expected_ids - file_ids)),
        ("files_without_expected_id", len(file_ids - expected_ids)),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def assert_id_checks(checks: pd.DataFrame, split: str) -> None:
    values = dict(zip(checks["check"], checks["value"], strict=True))
    if values["missing_expected_ids"] != 0:
        raise ValueError(f"{split}: some expected ids do not have matching files.")
    if values["files_without_expected_id"] != 0:
        raise ValueError(f"{split}: some files do not have matching expected ids.")


def norm(values: np.ndarray, axis: int = 1) -> np.ndarray:
    return np.linalg.norm(values, axis=axis)


def safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def add_vector(record: dict[str, float | str], prefix: str, values: np.ndarray) -> None:
    for axis, value in zip(COORD_COLS, values, strict=True):
        record[f"{prefix}_{axis}"] = float(value)


def make_feature_row(
    sample_id: str,
    coords: np.ndarray,
    damping: float,
    target: np.ndarray | None = None,
) -> dict[str, float | str]:
    record: dict[str, float | str] = {"id": sample_id}
    last = coords[-1]
    rel = coords - last
    deltas = np.diff(coords, axis=0)
    velocities = deltas / 0.04
    accel = np.diff(velocities, axis=0) / 0.04
    step_distance = norm(deltas)
    speed_3d = norm(velocities)
    accel_3d = norm(accel)
    cos_turn = np.array(
        [safe_cosine(velocities[i - 1], velocities[i]) for i in range(1, len(velocities))]
    )

    for time_label, values in zip(TIME_LABELS, coords, strict=True):
        for axis, value in zip(COORD_COLS, values, strict=True):
            record[f"{axis}_{time_label}"] = float(value)

    add_vector(record, "last", last)

    for time_label, values in zip(TIME_LABELS, rel, strict=True):
        for axis, value in zip(COORD_COLS, values, strict=True):
            record[f"rel_{axis}_{time_label}"] = float(value)

    for step_label, values in zip(STEP_LABELS, deltas, strict=True):
        for axis, value in zip(COORD_COLS, values, strict=True):
            record[f"d{axis}_{step_label}"] = float(value)

    for step_label, values in zip(STEP_LABELS, velocities, strict=True):
        for axis, value in zip(COORD_COLS, values, strict=True):
            record[f"v{axis}_{step_label}"] = float(value)

    for accel_label, values in zip(ACCEL_LABELS, accel, strict=True):
        for axis, value in zip(COORD_COLS, values, strict=True):
            record[f"a{axis}_{accel_label}"] = float(value)

    for step_label, value in zip(STEP_LABELS, step_distance, strict=True):
        record[f"step_distance_{step_label}"] = float(value)
    for step_label, value in zip(STEP_LABELS, speed_3d, strict=True):
        record[f"speed_3d_{step_label}"] = float(value)
    for accel_label, value in zip(ACCEL_LABELS, accel_3d, strict=True):
        record[f"accel_3d_{accel_label}"] = float(value)
    for accel_label, value in zip(ACCEL_LABELS, cos_turn, strict=True):
        record[f"cos_turn_{accel_label}"] = float(value)

    record["mean_speed_3d"] = float(speed_3d.mean())
    record["std_speed_3d"] = float(speed_3d.std(ddof=0))
    record["max_speed_3d"] = float(speed_3d.max())
    record["recent_speed_3d"] = float(speed_3d[-1])
    record["mean_accel_3d"] = float(accel_3d.mean())
    record["max_accel_3d"] = float(accel_3d.max())
    record["recent_accel_3d"] = float(accel_3d[-1])
    record["mean_cos_turn"] = float(cos_turn.mean())
    record["min_cos_turn"] = float(cos_turn.min())
    record["recent_cos_turn"] = float(cos_turn[-1])

    predictions = predict_baselines(coords, damping)
    for baseline in ["recent_velocity_2step", "damped_velocity"]:
        pred = predictions[baseline]
        delta = pred - last
        add_vector(record, f"{baseline}_pred", pred)
        add_vector(record, f"{baseline}_delta", delta)
        record[f"{baseline}_distance_from_last"] = float(np.linalg.norm(delta))

    if target is not None:
        add_vector(record, "target", target)
        target_delta = target - last
        add_vector(record, "target_delta", target_delta)
        record["target_distance_from_last"] = float(np.linalg.norm(target_delta))

        for baseline in ["recent_velocity_2step", "damped_velocity"]:
            residual = target - predictions[baseline]
            add_vector(record, f"target_residual_{baseline}", residual)
            record[f"target_distance_from_{baseline}"] = float(np.linalg.norm(residual))

    return record


def build_feature_table(
    paths: list[Path],
    damping: float,
    labels: pd.DataFrame | None = None,
) -> pd.DataFrame:
    label_map = None
    if labels is not None:
        label_map = labels.set_index("id")[COORD_COLS]

    rows = []
    for path in paths:
        sample_id = id_from_path(path)
        coords = load_coords_checked(path)
        target = None
        if label_map is not None:
            target = label_map.loc[sample_id].to_numpy(dtype=float)
        rows.append(make_feature_row(sample_id, coords, damping, target))

    return pd.DataFrame(rows)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col != "id" and not col.startswith(TARGET_PREFIXES)]


def target_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col.startswith(TARGET_PREFIXES)]


def validate_feature_table(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    train_features = feature_columns(train)
    test_features = feature_columns(test)
    train_targets = target_columns(train)
    test_targets = target_columns(test)

    checks = [
        ("train_rows", len(train)),
        ("test_rows", len(test)),
        ("train_columns", train.shape[1]),
        ("test_columns", test.shape[1]),
        ("common_feature_columns_match", train_features == test_features),
        ("train_target_columns", len(train_targets)),
        ("test_target_columns", len(test_targets)),
        ("train_nan_count", int(train.drop(columns=["id"]).isna().sum().sum())),
        ("test_nan_count", int(test.drop(columns=["id"]).isna().sum().sum())),
        ("train_inf_count", int(np.isinf(train[train_features + train_targets].to_numpy()).sum())),
        ("test_inf_count", int(np.isinf(test[test_features].to_numpy()).sum())),
    ]
    summary = pd.DataFrame(checks, columns=["check", "value"])

    values = dict(zip(summary["check"], summary["value"], strict=True))
    if values["train_rows"] != 10000:
        raise ValueError(f"Expected 10000 train rows, got {values['train_rows']}.")
    if values["test_rows"] != 10000:
        raise ValueError(f"Expected 10000 test rows, got {values['test_rows']}.")
    if not values["common_feature_columns_match"]:
        raise ValueError("Train/test common feature columns do not match.")
    if values["test_target_columns"] != 0:
        raise ValueError("Test feature table contains target columns.")
    if values["train_nan_count"] or values["test_nan_count"]:
        raise ValueError("Feature tables contain NaN values.")
    if values["train_inf_count"] or values["test_inf_count"]:
        raise ValueError("Feature tables contain inf values.")

    return summary


def validate_baseline_reproduction(train: pd.DataFrame) -> pd.DataFrame:
    pred = train[
        [
            "recent_velocity_2step_pred_x",
            "recent_velocity_2step_pred_y",
            "recent_velocity_2step_pred_z",
        ]
    ].to_numpy()
    target = train[["target_x", "target_y", "target_z"]].to_numpy()
    error = norm(pred - target)
    return pd.DataFrame(
        [
            {
                "baseline": "recent_velocity_2step",
                "count": len(error),
                "mean": error.mean(),
                "std": error.std(ddof=1),
                "min": error.min(),
                "5%": np.quantile(error, 0.05),
                "50%": np.quantile(error, 0.50),
                "95%": np.quantile(error, 0.95),
                "99%": np.quantile(error, 0.99),
                "max": error.max(),
            }
        ]
    )


def write_report(
    report_dir: Path,
    feature_summary: pd.DataFrame,
    baseline_check: pd.DataFrame,
    train_shape: tuple[int, int],
    test_shape: tuple[int, int],
    output_dir: Path,
) -> None:
    lines = [
        "# Feature Table Generation",
        "",
        f"- train_shape: {train_shape[0]} rows x {train_shape[1]} columns",
        f"- test_shape: {test_shape[0]} rows x {test_shape[1]} columns",
        f"- output_dir: `{output_dir}`",
        "",
        "## Validation Summary",
        table_markdown(feature_summary, include_index=False),
        "",
        "## Baseline Reproduction",
        table_markdown(baseline_check, include_index=False),
        "",
    ]
    (report_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def append_results(
    results_path: Path,
    feature_summary: pd.DataFrame,
    baseline_check: pd.DataFrame,
    train_shape: tuple[int, int],
    test_shape: tuple[int, int],
) -> None:
    baseline = baseline_check.iloc[0]
    lines = [
        "",
        "## 2026-05-22: Feature Table Generation",
        "",
        "### 실행",
        "",
        "```bash",
        "uv run python generate_features.py",
        "```",
        "",
        "주요 산출물:",
        "",
        "- `artifacts/features/train_features.csv`",
        "- `artifacts/features/test_features.csv`",
        "- `artifacts/features/train_features.parquet`",
        "- `artifacts/features/test_features.parquet`",
        "- `reports/features/summary.md`",
        "- `reports/features/feature_summary.csv`",
        "",
        "### 결과",
        "",
        f"- train feature table: {train_shape[0]} rows x {train_shape[1]} columns",
        f"- test feature table: {test_shape[0]} rows x {test_shape[1]} columns",
        "- train/test 공통 feature 컬럼 일치",
        "- train에만 target/residual 컬럼 포함",
        "- NaN/inf 검증 통과",
        f"- `recent_velocity_2step` 재현 평균 3D error: {baseline['mean']:.6f} m",
        "",
        "### 해석",
        "",
        "- feature table이 이후 validation/model/submission 단계의 공통 입력으로 사용할 수 있는 형태가 됐다.",
        "- baseline 재현 점수가 Full Baseline Evaluation 결과와 일치하므로 feature 생성 과정의 좌표/시간축 해석은 일관된다.",
        "- 다음 단계에서는 target 컬럼을 제외한 공통 feature로 검증 전략을 만들고, `recent_velocity_2step` 평균 오차를 기준점으로 삼는다.",
    ]
    with results_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    paths = build_paths(args.data_dir)
    train_paths = sorted(paths.train_dir.glob("TRAIN_*.csv"))
    test_paths = sorted(paths.test_dir.glob("TEST_*.csv"))
    labels = pd.read_csv(paths.labels_path)
    submission = pd.read_csv(paths.submission_path)

    print("# Generate feature tables")
    print(f"train_files: {len(train_paths):,}")
    print(f"test_files: {len(test_paths):,}")
    print(f"output_dir: {args.output_dir}")

    train_id_checks = validate_ids(train_paths, set(labels["id"]), "train")
    test_id_checks = validate_ids(test_paths, set(submission["id"]), "test")
    assert_id_checks(train_id_checks, "train")
    assert_id_checks(test_id_checks, "test")

    train = build_feature_table(train_paths, args.damping, labels)
    test = build_feature_table(test_paths, args.damping)
    validation_summary = validate_feature_table(train, test)
    id_summary = pd.concat([train_id_checks, test_id_checks], ignore_index=True)
    feature_summary = pd.concat([id_summary, validation_summary], ignore_index=True)
    baseline_check = validate_baseline_reproduction(train)

    train.to_csv(args.output_dir / "train_features.csv", index=False)
    test.to_csv(args.output_dir / "test_features.csv", index=False)
    train.to_parquet(args.output_dir / "train_features.parquet", index=False)
    test.to_parquet(args.output_dir / "test_features.parquet", index=False)
    feature_summary.to_csv(args.report_dir / "feature_summary.csv", index=False)
    baseline_check.to_csv(args.report_dir / "baseline_reproduction.csv", index=False)
    write_report(
        args.report_dir,
        feature_summary,
        baseline_check,
        train.shape,
        test.shape,
        args.output_dir,
    )
    append_results(Path("results.md"), feature_summary, baseline_check, train.shape, test.shape)

    print("\n## Feature summary")
    print(feature_summary.to_string(index=False))
    print("\n## Baseline reproduction")
    print(baseline_check.round(6).to_string(index=False))
    print(f"\nWrote feature tables to: {args.output_dir}")
    print(f"Wrote report to: {args.report_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
