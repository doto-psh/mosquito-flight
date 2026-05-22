from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_TIMESTEPS = np.arange(-400, 1, 40)
COORD_COLS = ["x", "y", "z"]
SEQ_COLS = ["timestep_ms", *COORD_COLS]


@dataclass(frozen=True)
class DatasetPaths:
    data_dir: Path
    train_dir: Path
    test_dir: Path
    labels_path: Path
    submission_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Random-sample EDA for the mosquito flight trajectory data."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quality-sample-size", type=int, default=300)
    parser.add_argument("--show-examples", type=int, default=3)
    return parser.parse_args()


def build_paths(data_dir: Path) -> DatasetPaths:
    return DatasetPaths(
        data_dir=data_dir,
        train_dir=data_dir / "train",
        test_dir=data_dir / "test",
        labels_path=data_dir / "train_labels.csv",
        submission_path=data_dir / "sample_submission.csv",
    )


def sample_paths(paths: list[Path], sample_size: int, rng: np.random.Generator) -> list[Path]:
    if sample_size >= len(paths):
        return list(paths)
    indices = rng.choice(len(paths), size=sample_size, replace=False)
    return [paths[i] for i in sorted(indices)]


def id_from_path(path: Path) -> str:
    return path.stem


def read_sequence(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(SEQ_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return df[SEQ_COLS].copy()


def validate_sequences(paths: list[Path]) -> pd.DataFrame:
    records = []
    for path in paths:
        try:
            df = read_sequence(path)
            records.append(
                {
                    "id": id_from_path(path),
                    "rows": len(df),
                    "columns_ok": list(df.columns) == SEQ_COLS,
                    "timesteps_ok": np.array_equal(
                        df["timestep_ms"].to_numpy(), EXPECTED_TIMESTEPS
                    ),
                    "missing_values": int(df.isna().sum().sum()),
                    "duplicate_timesteps": int(df["timestep_ms"].duplicated().sum()),
                    "numeric_ok": all(pd.api.types.is_numeric_dtype(df[col]) for col in SEQ_COLS),
                }
            )
        except Exception as exc:  # Keep EDA running while surfacing bad files.
            records.append(
                {
                    "id": id_from_path(path),
                    "rows": np.nan,
                    "columns_ok": False,
                    "timesteps_ok": False,
                    "missing_values": np.nan,
                    "duplicate_timesteps": np.nan,
                    "numeric_ok": False,
                    "error": repr(exc),
                }
            )
    return pd.DataFrame(records)


def load_sample(paths: list[Path], labels: pd.DataFrame | None = None) -> pd.DataFrame:
    frames = []
    label_map = None
    if labels is not None:
        label_map = labels.set_index("id")[COORD_COLS]

    for path in paths:
        sample_id = id_from_path(path)
        df = read_sequence(path)
        df.insert(0, "id", sample_id)
        if label_map is not None and sample_id in label_map.index:
            target = label_map.loc[sample_id]
            for col in COORD_COLS:
                df[f"target_{col}"] = target[col]
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def add_motion_features(sample: pd.DataFrame) -> pd.DataFrame:
    enriched = sample.sort_values(["id", "timestep_ms"]).copy()
    for col in COORD_COLS:
        enriched[f"d_{col}"] = enriched.groupby("id")[col].diff()
        enriched[f"v_{col}"] = enriched[f"d_{col}"] / 0.04
        enriched[f"a_{col}"] = enriched.groupby("id")[f"v_{col}"].diff() / 0.04

    enriched["step_distance"] = np.sqrt(
        sum(enriched[f"d_{col}"].pow(2) for col in COORD_COLS)
    )
    enriched["speed_3d"] = enriched["step_distance"] / 0.04
    enriched["accel_3d"] = np.sqrt(
        sum(enriched[f"a_{col}"].pow(2) for col in COORD_COLS)
    )
    return enriched


def last_rows(sample: pd.DataFrame) -> pd.DataFrame:
    return sample.sort_values(["id", "timestep_ms"]).groupby("id", as_index=False).tail(1)


def summarize_numeric(title: str, df: pd.DataFrame, cols: list[str]) -> None:
    print(f"\n## {title}")
    available = [col for col in cols if col in df.columns]
    if not available:
        print("No columns available.")
        return
    summary = df[available].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).T
    print(summary.round(6).to_string())


def summarize_quality(title: str, quality: pd.DataFrame) -> None:
    print(f"\n## {title}")
    print(f"checked_files: {len(quality)}")
    bool_cols = ["columns_ok", "timesteps_ok", "numeric_ok"]
    for col in bool_cols:
        print(f"{col}: {int(quality[col].sum())}/{len(quality)} ok")
    print(f"rows_counts: {quality['rows'].value_counts(dropna=False).to_dict()}")
    print(f"missing_values_total: {int(quality['missing_values'].fillna(0).sum())}")
    print(f"duplicate_timesteps_total: {int(quality['duplicate_timesteps'].fillna(0).sum())}")
    if "error" in quality.columns:
        errors = quality["error"].dropna()
        if len(errors):
            print("errors:")
            print(errors.head(5).to_string(index=False))


def compare_ids(train_paths: list[Path], test_paths: list[Path], labels: pd.DataFrame, submission: pd.DataFrame) -> None:
    train_ids = {id_from_path(path) for path in train_paths}
    test_ids = {id_from_path(path) for path in test_paths}
    label_ids = set(labels["id"])
    submission_ids = set(submission["id"])

    print("\n## ID checks")
    print(f"train files: {len(train_ids):,}")
    print(f"test files: {len(test_ids):,}")
    print(f"labels rows: {len(labels):,}, duplicate ids: {labels['id'].duplicated().sum()}")
    print(
        f"submission rows: {len(submission):,}, duplicate ids: {submission['id'].duplicated().sum()}"
    )
    print(f"train files missing labels: {len(train_ids - label_ids):,}")
    print(f"labels missing train files: {len(label_ids - train_ids):,}")
    print(f"test files missing submission rows: {len(test_ids - submission_ids):,}")
    print(f"submission rows missing test files: {len(submission_ids - test_ids):,}")


def evaluate_baselines(train_sample: pd.DataFrame) -> pd.DataFrame:
    seq = train_sample.sort_values(["id", "timestep_ms"]).copy()
    rows = []
    for sample_id, group in seq.groupby("id", sort=False):
        group = group.sort_values("timestep_ms")
        coords = group[COORD_COLS].to_numpy(dtype=float)
        target = group[[f"target_{col}" for col in COORD_COLS]].iloc[-1].to_numpy(dtype=float)
        last = coords[-1]
        recent_velocity_delta = coords[-1] - coords[-2]
        mean_velocity_delta = (coords[-1] - coords[0]) / (len(coords) - 1)
        recent_accel_delta = coords[-1] - 2 * coords[-2] + coords[-3]

        predictions = {
            "last_position": last,
            "recent_velocity_2step": last + 2 * recent_velocity_delta,
            "mean_velocity_2step": last + 2 * mean_velocity_delta,
            "recent_accel_2step": last + 2 * recent_velocity_delta + 3 * recent_accel_delta,
        }
        for model_name, pred in predictions.items():
            rows.append(
                {
                    "id": sample_id,
                    "baseline": model_name,
                    "error_3d": float(np.linalg.norm(pred - target)),
                    "err_x": float(pred[0] - target[0]),
                    "err_y": float(pred[1] - target[1]),
                    "err_z": float(pred[2] - target[2]),
                }
            )
    return pd.DataFrame(rows)


def print_baseline_summary(errors: pd.DataFrame) -> None:
    print("\n## Baseline 3D error on sampled train data")
    summary = (
        errors.groupby("baseline")["error_3d"]
        .describe(percentiles=[0.05, 0.5, 0.95, 0.99])
        .sort_values("mean")
    )
    print(summary.round(6).to_string())


def print_distribution_shift(train_last: pd.DataFrame, test_last: pd.DataFrame) -> None:
    print("\n## Train/test last-observation distribution gap")
    rows = []
    for col in COORD_COLS + ["speed_3d"]:
        train_values = train_last[col].dropna()
        test_values = test_last[col].dropna()
        rows.append(
            {
                "feature": col,
                "train_mean": train_values.mean(),
                "test_mean": test_values.mean(),
                "mean_gap_test_minus_train": test_values.mean() - train_values.mean(),
                "train_p01": train_values.quantile(0.01),
                "test_p01": test_values.quantile(0.01),
                "train_p99": train_values.quantile(0.99),
                "test_p99": test_values.quantile(0.99),
            }
        )
    print(pd.DataFrame(rows).round(6).to_string(index=False))


def print_examples(sample: pd.DataFrame, n: int, rng: np.random.Generator) -> None:
    ids = sorted(sample["id"].unique())
    if not ids or n <= 0:
        return
    chosen = rng.choice(ids, size=min(n, len(ids)), replace=False)
    print("\n## Example trajectories")
    for sample_id in chosen:
        cols = ["timestep_ms", *COORD_COLS]
        target_cols = [f"target_{col}" for col in COORD_COLS]
        if all(col in sample.columns for col in target_cols):
            cols += target_cols
        print(f"\n{id_from_path(Path(sample_id))}")
        print(sample.loc[sample["id"] == sample_id, cols].round(6).to_string(index=False))


def main() -> None:
    args = parse_args()
    paths = build_paths(args.data_dir)
    rng = np.random.default_rng(args.seed)

    train_paths = sorted(paths.train_dir.glob("TRAIN_*.csv"))
    test_paths = sorted(paths.test_dir.glob("TEST_*.csv"))
    labels = pd.read_csv(paths.labels_path)
    submission = pd.read_csv(paths.submission_path)

    print("# Mosquito flight random-sample EDA")
    print(f"data_dir: {paths.data_dir}")
    print(f"sample_size: {args.sample_size}, quality_sample_size: {args.quality_sample_size}")
    print(f"seed: {args.seed}")

    compare_ids(train_paths, test_paths, labels, submission)

    quality_train_paths = sample_paths(train_paths, args.quality_sample_size, rng)
    quality_test_paths = sample_paths(test_paths, args.quality_sample_size, rng)
    summarize_quality("Train sequence quality sample", validate_sequences(quality_train_paths))
    summarize_quality("Test sequence quality sample", validate_sequences(quality_test_paths))

    train_sample_paths = sample_paths(train_paths, args.sample_size, rng)
    test_sample_paths = sample_paths(test_paths, args.sample_size, rng)
    train_sample = add_motion_features(load_sample(train_sample_paths, labels))
    test_sample = add_motion_features(load_sample(test_sample_paths))

    summarize_numeric("Train coordinate distribution", train_sample, COORD_COLS)
    summarize_numeric("Test coordinate distribution", test_sample, COORD_COLS)
    summarize_numeric(
        "Train motion distribution",
        train_sample,
        ["step_distance", "speed_3d", "accel_3d", "v_x", "v_y", "v_z", "a_x", "a_y", "a_z"],
    )
    summarize_numeric(
        "Test motion distribution",
        test_sample,
        ["step_distance", "speed_3d", "accel_3d", "v_x", "v_y", "v_z", "a_x", "a_y", "a_z"],
    )

    train_last = last_rows(train_sample)
    test_last = last_rows(test_sample)
    for col in COORD_COLS:
        train_last[f"target_delta_{col}"] = train_last[f"target_{col}"] - train_last[col]
    train_last["target_distance_from_last"] = np.sqrt(
        sum(train_last[f"target_delta_{col}"].pow(2) for col in COORD_COLS)
    )
    summarize_numeric(
        "Train label movement from last observation",
        train_last,
        ["target_delta_x", "target_delta_y", "target_delta_z", "target_distance_from_last"],
    )

    print_distribution_shift(train_last, test_last)
    print_baseline_summary(evaluate_baselines(train_sample))
    print_examples(train_sample, args.show_examples, rng)


if __name__ == "__main__":
    main()
