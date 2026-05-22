from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eda_random_sample import COORD_COLS, EXPECTED_TIMESTEPS, build_paths, id_from_path, read_sequence
from eda_report import table_markdown


BASELINE_ORDER = [
    "last_position",
    "recent_velocity_2step",
    "mean_velocity_2step",
    "recent_2step_mean_velocity",
    "recent_3step_mean_velocity",
    "recent_accel_2step",
    "damped_velocity",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate physics-based baselines on the full train set."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/baseline_eval"))
    parser.add_argument("--damping", type=float, default=1.8)
    return parser.parse_args()


def validate_id_match(train_paths: list[Path], labels: pd.DataFrame) -> pd.DataFrame:
    train_ids = {id_from_path(path) for path in train_paths}
    label_ids = set(labels["id"])
    checks = [
        ("train_files", len(train_ids)),
        ("label_rows", len(labels)),
        ("label_duplicate_ids", int(labels["id"].duplicated().sum())),
        ("train_files_missing_labels", len(train_ids - label_ids)),
        ("labels_missing_train_files", len(label_ids - train_ids)),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def validate_id_checks(id_checks: pd.DataFrame) -> None:
    values = dict(zip(id_checks["check"], id_checks["value"], strict=True))
    if values["label_duplicate_ids"] != 0:
        raise ValueError("train_labels.csv contains duplicate ids.")
    if values["train_files_missing_labels"] != 0:
        raise ValueError("Some train files do not have labels.")
    if values["labels_missing_train_files"] != 0:
        raise ValueError("Some labels do not have matching train files.")


def predict_baselines(coords: np.ndarray, damping: float) -> dict[str, np.ndarray]:
    deltas = np.diff(coords, axis=0)
    last = coords[-1]
    recent_delta = deltas[-1]
    mean_delta = (coords[-1] - coords[0]) / (len(coords) - 1)
    recent_2step_mean_delta = deltas[-2:].mean(axis=0)
    recent_3step_mean_delta = deltas[-3:].mean(axis=0)
    recent_accel_delta = coords[-1] - 2 * coords[-2] + coords[-3]

    return {
        "last_position": last,
        "recent_velocity_2step": last + 2 * recent_delta,
        "mean_velocity_2step": last + 2 * mean_delta,
        "recent_2step_mean_velocity": last + 2 * recent_2step_mean_delta,
        "recent_3step_mean_velocity": last + 2 * recent_3step_mean_delta,
        "recent_accel_2step": last + 2 * recent_delta + 3 * recent_accel_delta,
        "damped_velocity": last + damping * recent_delta,
    }


def load_coords_checked(path: Path) -> np.ndarray:
    df = read_sequence(path)
    timesteps = df["timestep_ms"].to_numpy()
    if not np.array_equal(timesteps, EXPECTED_TIMESTEPS):
        raise ValueError(f"{path} has unexpected timesteps: {timesteps.tolist()}")
    if len(df) != len(EXPECTED_TIMESTEPS):
        raise ValueError(f"{path} has unexpected row count: {len(df)}")
    if df[COORD_COLS].isna().any().any():
        raise ValueError(f"{path} contains missing coordinate values.")
    return df[COORD_COLS].to_numpy(dtype=float)


def evaluate_all(train_paths: list[Path], labels: pd.DataFrame, damping: float) -> pd.DataFrame:
    label_map = labels.set_index("id")[COORD_COLS]
    rows = []

    for path in train_paths:
        sample_id = id_from_path(path)
        coords = load_coords_checked(path)
        target = label_map.loc[sample_id].to_numpy(dtype=float)
        predictions = predict_baselines(coords, damping)

        for baseline in BASELINE_ORDER:
            pred = predictions[baseline]
            err = pred - target
            rows.append(
                {
                    "id": sample_id,
                    "baseline": baseline,
                    "pred_x": pred[0],
                    "pred_y": pred[1],
                    "pred_z": pred[2],
                    "target_x": target[0],
                    "target_y": target[1],
                    "target_z": target[2],
                    "err_x": err[0],
                    "err_y": err[1],
                    "err_z": err[2],
                    "error_3d": float(np.linalg.norm(err)),
                }
            )

    return pd.DataFrame(rows)


def summarize_errors(errors: pd.DataFrame) -> pd.DataFrame:
    summary = (
        errors.groupby("baseline")["error_3d"]
        .describe(percentiles=[0.05, 0.5, 0.95, 0.99])
        .reindex(BASELINE_ORDER)
    )
    return summary.sort_values("mean")


def validate_errors(errors: pd.DataFrame, train_count: int) -> None:
    expected_rows = train_count * len(BASELINE_ORDER)
    if len(errors) != expected_rows:
        raise ValueError(f"Expected {expected_rows} error rows, got {len(errors)}.")
    if errors["error_3d"].isna().any():
        raise ValueError("error_3d contains NaN values.")
    if (errors["error_3d"] < 0).any():
        raise ValueError("error_3d contains negative values.")
    counts = errors.groupby("baseline")["id"].count()
    bad_counts = counts[counts != train_count]
    if len(bad_counts):
        raise ValueError(f"Unexpected baseline counts: {bad_counts.to_dict()}")


def write_summary_markdown(
    output_dir: Path,
    id_checks: pd.DataFrame,
    summary: pd.DataFrame,
    train_count: int,
    damping: float,
) -> None:
    best = summary.iloc[0]
    best_name = str(summary.index[0])
    lines = [
        "# Full Baseline Evaluation",
        "",
        f"- train_samples: {train_count}",
        f"- baseline_count: {len(BASELINE_ORDER)}",
        f"- damping: {damping}",
        f"- best_baseline_by_mean_error: {best_name} ({best['mean']:.6f} m)",
        "",
        "## ID Checks",
        table_markdown(id_checks, include_index=False),
        "",
        "## Baseline Summary",
        table_markdown(summary),
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    paths = build_paths(args.data_dir)
    train_paths = sorted(paths.train_dir.glob("TRAIN_*.csv"))
    labels = pd.read_csv(paths.labels_path)

    print("# Full baseline evaluation")
    print(f"train_files: {len(train_paths):,}")
    print(f"output_dir: {args.output_dir}")
    print(f"damping: {args.damping}")

    id_checks = validate_id_match(train_paths, labels)
    validate_id_checks(id_checks)

    errors = evaluate_all(train_paths, labels, args.damping)
    validate_errors(errors, len(train_paths))
    summary = summarize_errors(errors)
    best_name = str(summary.index[0])
    best_predictions = errors.loc[errors["baseline"] == best_name].copy()

    id_checks.to_csv(args.output_dir / "id_checks.csv", index=False)
    errors.to_csv(args.output_dir / "baseline_errors.csv", index=False)
    summary.to_csv(args.output_dir / "baseline_summary.csv", index=True)
    best_predictions.to_csv(args.output_dir / "best_baseline_predictions.csv", index=False)
    write_summary_markdown(args.output_dir, id_checks, summary, len(train_paths), args.damping)

    print("\n## Baseline summary")
    print(summary.round(6).to_string())
    print(f"\nBest baseline: {best_name}")
    print(f"Wrote report files to: {args.output_dir}")


if __name__ == "__main__":
    main()
