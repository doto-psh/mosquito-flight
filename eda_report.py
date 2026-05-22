from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np
import pandas as pd

from eda_random_sample import (
    COORD_COLS,
    add_motion_features,
    build_paths,
    compare_ids,
    evaluate_baselines,
    last_rows,
    load_sample,
    sample_paths,
    validate_sequences,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create CSV/Markdown/HTML EDA reports for mosquito flight data."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/eda_random_sample"))
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--quality-sample-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hist-bins", type=int, default=24)
    parser.add_argument("--example-count", type=int, default=8)
    return parser.parse_args()


def numeric_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    available = [col for col in cols if col in df.columns]
    return df[available].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).T


def quality_summary(quality: pd.DataFrame, split: str) -> dict[str, object]:
    return {
        "split": split,
        "checked_files": len(quality),
        "columns_ok": int(quality["columns_ok"].sum()),
        "timesteps_ok": int(quality["timesteps_ok"].sum()),
        "numeric_ok": int(quality["numeric_ok"].sum()),
        "row_count_modes": quality["rows"].value_counts(dropna=False).to_dict(),
        "missing_values_total": int(quality["missing_values"].fillna(0).sum()),
        "duplicate_timesteps_total": int(quality["duplicate_timesteps"].fillna(0).sum()),
    }


def id_summary(
    train_paths: list[Path],
    test_paths: list[Path],
    labels: pd.DataFrame,
    submission: pd.DataFrame,
) -> pd.DataFrame:
    train_ids = {path.stem for path in train_paths}
    test_ids = {path.stem for path in test_paths}
    label_ids = set(labels["id"])
    submission_ids = set(submission["id"])
    rows = [
        ("train_files", len(train_ids)),
        ("test_files", len(test_ids)),
        ("label_rows", len(labels)),
        ("label_duplicate_ids", int(labels["id"].duplicated().sum())),
        ("submission_rows", len(submission)),
        ("submission_duplicate_ids", int(submission["id"].duplicated().sum())),
        ("train_files_missing_labels", len(train_ids - label_ids)),
        ("labels_missing_train_files", len(label_ids - train_ids)),
        ("test_files_missing_submission_rows", len(test_ids - submission_ids)),
        ("submission_rows_missing_test_files", len(submission_ids - test_ids)),
    ]
    return pd.DataFrame(rows, columns=["check", "value"])


def distribution_gap(train_last: pd.DataFrame, test_last: pd.DataFrame) -> pd.DataFrame:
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
                "train_p50": train_values.quantile(0.50),
                "test_p50": test_values.quantile(0.50),
                "train_p99": train_values.quantile(0.99),
                "test_p99": test_values.quantile(0.99),
            }
        )
    return pd.DataFrame(rows)


def baseline_summary(errors: pd.DataFrame) -> pd.DataFrame:
    return (
        errors.groupby("baseline")["error_3d"]
        .describe(percentiles=[0.05, 0.5, 0.95, 0.99])
        .sort_values("mean")
    )


def save_csv(output_dir: Path, name: str, df: pd.DataFrame) -> None:
    df.to_csv(output_dir / name, index=True)


def table_html(df: pd.DataFrame, max_rows: int | None = None) -> str:
    shown = df if max_rows is None else df.head(max_rows)
    return shown.round(6).to_html(classes="table", border=0)


def table_markdown(df: pd.DataFrame, include_index: bool = True) -> str:
    shown = df.round(6).copy()
    if include_index:
        shown = shown.reset_index()
    values = shown.astype(str)
    headers = list(values.columns)
    rows = values.values.tolist()
    widths = [
        max(len(str(header)), *(len(str(row[i])) for row in rows)) if rows else len(str(header))
        for i, header in enumerate(headers)
    ]

    def fmt_row(row: list[object]) -> str:
        cells = [str(cell).ljust(widths[i]) for i, cell in enumerate(row)]
        return "| " + " | ".join(cells) + " |"

    header_line = fmt_row(headers)
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [fmt_row(row) for row in rows]
    return "\n".join([header_line, separator, *body])


def svg_bar(values: pd.Series, title: str, width: int = 780, height: int = 260) -> str:
    values = values.sort_values()
    max_value = max(float(values.max()), 1e-12)
    left = 190
    top = 36
    row_h = 42
    chart_w = width - left - 36
    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img">',
        f'<text x="0" y="20" class="chart-title">{html.escape(title)}</text>',
    ]
    for i, (label, value) in enumerate(values.items()):
        y = top + i * row_h
        bar_w = chart_w * float(value) / max_value
        parts.append(f'<text x="0" y="{y + 18}" class="axis-label">{html.escape(str(label))}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bar_w:.2f}" height="24" rx="3" />')
        parts.append(f'<text x="{left + bar_w + 8:.2f}" y="{y + 18}" class="value-label">{value:.6f}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_histogram(
    series_map: dict[str, pd.Series],
    title: str,
    bins: int,
    width: int = 780,
    height: int = 260,
) -> str:
    clean = {name: series.dropna().to_numpy(dtype=float) for name, series in series_map.items()}
    combined = np.concatenate([values for values in clean.values() if len(values)])
    if len(combined) == 0:
        return ""

    counts_by_name = {}
    edges = np.linspace(float(combined.min()), float(combined.max()), bins + 1)
    for name, values in clean.items():
        counts_by_name[name], _ = np.histogram(values, bins=edges)

    max_count = max(int(counts.max()) for counts in counts_by_name.values())
    max_count = max(max_count, 1)
    plot_x = 46
    plot_y = 38
    plot_w = width - 74
    plot_h = height - 76
    colors = ["#2f6fbb", "#d77a2d", "#4c956c"]
    bin_w = plot_w / bins

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img">',
        f'<text x="0" y="20" class="chart-title">{html.escape(title)}</text>',
        f'<line x1="{plot_x}" y1="{plot_y + plot_h}" x2="{plot_x + plot_w}" y2="{plot_y + plot_h}" class="axis" />',
        f'<line x1="{plot_x}" y1="{plot_y}" x2="{plot_x}" y2="{plot_y + plot_h}" class="axis" />',
    ]
    for series_idx, (name, counts) in enumerate(counts_by_name.items()):
        offset = (series_idx - (len(counts_by_name) - 1) / 2) * (bin_w * 0.24)
        rect_w = bin_w * 0.36
        color = colors[series_idx % len(colors)]
        for i, count in enumerate(counts):
            h = plot_h * int(count) / max_count
            x = plot_x + i * bin_w + bin_w * 0.32 + offset
            y = plot_y + plot_h - h
            parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{rect_w:.2f}" height="{h:.2f}" fill="{color}" opacity="0.78" />'
            )
        legend_x = plot_x + 10 + series_idx * 110
        parts.append(f'<rect x="{legend_x}" y="{height - 22}" width="12" height="12" fill="{color}" />')
        parts.append(f'<text x="{legend_x + 18}" y="{height - 12}" class="legend">{html.escape(name)}</text>')
    parts.append(f'<text x="{plot_x}" y="{height - 42}" class="tick">{edges[0]:.3f}</text>')
    parts.append(f'<text x="{plot_x + plot_w - 54}" y="{height - 42}" class="tick">{edges[-1]:.3f}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def write_markdown(
    output_dir: Path,
    config: argparse.Namespace,
    id_checks: pd.DataFrame,
    quality: pd.DataFrame,
    coord_summary: pd.DataFrame,
    motion_summary: pd.DataFrame,
    label_summary: pd.DataFrame,
    gap: pd.DataFrame,
    baseline: pd.DataFrame,
) -> None:
    best = baseline.sort_values("mean").iloc[0]
    lines = [
        "# Mosquito Flight EDA Report",
        "",
        f"- sample_size: {config.sample_size}",
        f"- quality_sample_size: {config.quality_sample_size}",
        f"- seed: {config.seed}",
        f"- best_baseline_by_mean_error: {best.name} ({best['mean']:.6f} m)",
        "",
        "## ID Checks",
        table_markdown(id_checks, include_index=False),
        "",
        "## Quality Checks",
        table_markdown(quality, include_index=False),
        "",
        "## Coordinate Summary",
        table_markdown(coord_summary),
        "",
        "## Motion Summary",
        table_markdown(motion_summary),
        "",
        "## Label Movement From Last Observation",
        table_markdown(label_summary),
        "",
        "## Train/Test Last Observation Gap",
        table_markdown(gap, include_index=False),
        "",
        "## Baseline Error Summary",
        table_markdown(baseline),
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_html(
    output_dir: Path,
    config: argparse.Namespace,
    id_checks: pd.DataFrame,
    quality: pd.DataFrame,
    coord_summary: pd.DataFrame,
    motion_summary: pd.DataFrame,
    label_summary: pd.DataFrame,
    gap: pd.DataFrame,
    baseline: pd.DataFrame,
    train_sample: pd.DataFrame,
    test_sample: pd.DataFrame,
    train_last: pd.DataFrame,
) -> None:
    best = baseline.sort_values("mean").iloc[0]
    baseline_chart = svg_bar(baseline["mean"], "Baseline mean 3D error (m)")
    x_hist = svg_histogram(
        {"train": train_sample["x"], "test": test_sample["x"]},
        "x coordinate distribution",
        config.hist_bins,
    )
    y_hist = svg_histogram(
        {"train": train_sample["y"], "test": test_sample["y"]},
        "y coordinate distribution",
        config.hist_bins,
    )
    z_hist = svg_histogram(
        {"train": train_sample["z"], "test": test_sample["z"]},
        "z coordinate distribution",
        config.hist_bins,
    )
    speed_hist = svg_histogram(
        {"train": train_sample["speed_3d"], "test": test_sample["speed_3d"]},
        "3D speed distribution (m/s)",
        config.hist_bins,
    )
    label_hist = svg_histogram(
        {"target_delta": train_last["target_distance_from_last"]},
        "Target distance from last observation (m)",
        config.hist_bins,
    )

    css = """
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px; color: #1f2933; }
    h1, h2 { margin: 0 0 12px; }
    section { margin: 28px 0; }
    .meta { display: flex; gap: 12px; flex-wrap: wrap; margin: 16px 0 24px; }
    .pill { border: 1px solid #ccd5df; border-radius: 4px; padding: 6px 10px; background: #f7f9fb; }
    .table { border-collapse: collapse; font-size: 13px; width: 100%; margin: 10px 0 18px; }
    .table th, .table td { border-bottom: 1px solid #d9e1e8; padding: 6px 8px; text-align: right; }
    .table th:first-child, .table td:first-child { text-align: left; }
    .table th { background: #eef3f7; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; align-items: start; }
    .chart { width: 100%; height: auto; border: 1px solid #d9e1e8; background: #fbfcfd; padding: 10px; box-sizing: border-box; }
    .chart rect { fill: #2f6fbb; }
    .chart-title { font-size: 17px; font-weight: 700; fill: #1f2933; }
    .axis-label, .value-label, .legend, .tick { font-size: 12px; fill: #334e68; }
    .axis { stroke: #8a9baa; stroke-width: 1; }
    """
    body = f"""
    <!doctype html>
    <html lang="ko">
    <head>
      <meta charset="utf-8" />
      <title>Mosquito Flight EDA Report</title>
      <style>{css}</style>
    </head>
    <body>
      <h1>Mosquito Flight EDA Report</h1>
      <div class="meta">
        <div class="pill">sample_size: {config.sample_size}</div>
        <div class="pill">quality_sample_size: {config.quality_sample_size}</div>
        <div class="pill">seed: {config.seed}</div>
        <div class="pill">best baseline: {html.escape(str(best.name))} / {best["mean"]:.6f} m</div>
      </div>

      <section>
        <h2>Quick Checks</h2>
        {table_html(id_checks)}
        {table_html(quality)}
      </section>

      <section>
        <h2>Charts</h2>
        <div class="grid">
          {baseline_chart}
          {label_hist}
          {x_hist}
          {y_hist}
          {z_hist}
          {speed_hist}
        </div>
      </section>

      <section>
        <h2>Coordinate Summary</h2>
        {table_html(coord_summary)}
      </section>

      <section>
        <h2>Motion Summary</h2>
        {table_html(motion_summary)}
      </section>

      <section>
        <h2>Label Movement From Last Observation</h2>
        {table_html(label_summary)}
      </section>

      <section>
        <h2>Train/Test Last Observation Gap</h2>
        {table_html(gap)}
      </section>

      <section>
        <h2>Baseline Error Summary</h2>
        {table_html(baseline)}
      </section>
    </body>
    </html>
    """
    (output_dir / "report.html").write_text(body, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = build_paths(args.data_dir)
    rng = np.random.default_rng(args.seed)

    train_paths = sorted(paths.train_dir.glob("TRAIN_*.csv"))
    test_paths = sorted(paths.test_dir.glob("TEST_*.csv"))
    labels = pd.read_csv(paths.labels_path)
    submission = pd.read_csv(paths.submission_path)

    print("# Building EDA report")
    print(f"output_dir: {args.output_dir}")

    id_checks = id_summary(train_paths, test_paths, labels, submission)
    quality_train_paths = sample_paths(train_paths, args.quality_sample_size, rng)
    quality_test_paths = sample_paths(test_paths, args.quality_sample_size, rng)
    train_quality = validate_sequences(quality_train_paths)
    test_quality = validate_sequences(quality_test_paths)
    quality = pd.DataFrame(
        [
            quality_summary(train_quality, "train"),
            quality_summary(test_quality, "test"),
        ]
    )

    train_sample_paths = sample_paths(train_paths, args.sample_size, rng)
    test_sample_paths = sample_paths(test_paths, args.sample_size, rng)
    train_sample = add_motion_features(load_sample(train_sample_paths, labels))
    test_sample = add_motion_features(load_sample(test_sample_paths))

    train_last = last_rows(train_sample)
    test_last = last_rows(test_sample)
    for col in COORD_COLS:
        train_last[f"target_delta_{col}"] = train_last[f"target_{col}"] - train_last[col]
    train_last["target_distance_from_last"] = np.sqrt(
        sum(train_last[f"target_delta_{col}"].pow(2) for col in COORD_COLS)
    )

    coord_summary = pd.concat(
        {
            "train": numeric_summary(train_sample, COORD_COLS),
            "test": numeric_summary(test_sample, COORD_COLS),
        },
        names=["split", "feature"],
    )
    motion_cols = [
        "step_distance",
        "speed_3d",
        "accel_3d",
        "v_x",
        "v_y",
        "v_z",
        "a_x",
        "a_y",
        "a_z",
    ]
    motion_summary = pd.concat(
        {
            "train": numeric_summary(train_sample, motion_cols),
            "test": numeric_summary(test_sample, motion_cols),
        },
        names=["split", "feature"],
    )
    label_summary = numeric_summary(
        train_last,
        ["target_delta_x", "target_delta_y", "target_delta_z", "target_distance_from_last"],
    )
    gap = distribution_gap(train_last, test_last)
    baseline_errors = evaluate_baselines(train_sample)
    baseline = baseline_summary(baseline_errors)

    example_ids = sorted(train_sample["id"].unique())
    example_ids = rng.choice(example_ids, size=min(args.example_count, len(example_ids)), replace=False)
    example_trajectories = train_sample.loc[
        train_sample["id"].isin(example_ids),
        ["id", "timestep_ms", *COORD_COLS, "target_x", "target_y", "target_z"],
    ].sort_values(["id", "timestep_ms"])

    id_checks.to_csv(args.output_dir / "id_checks.csv", index=False)
    quality.to_csv(args.output_dir / "quality_summary.csv", index=False)
    train_quality.to_csv(args.output_dir / "train_quality_raw.csv", index=False)
    test_quality.to_csv(args.output_dir / "test_quality_raw.csv", index=False)
    save_csv(args.output_dir, "coordinate_summary.csv", coord_summary)
    save_csv(args.output_dir, "motion_summary.csv", motion_summary)
    save_csv(args.output_dir, "label_movement_summary.csv", label_summary)
    gap.to_csv(args.output_dir / "train_test_gap.csv", index=False)
    save_csv(args.output_dir, "baseline_summary.csv", baseline)
    baseline_errors.to_csv(args.output_dir / "baseline_errors_raw.csv", index=False)
    example_trajectories.to_csv(args.output_dir / "example_trajectories.csv", index=False)

    write_markdown(
        args.output_dir,
        args,
        id_checks,
        quality,
        coord_summary,
        motion_summary,
        label_summary,
        gap,
        baseline,
    )
    write_html(
        args.output_dir,
        args,
        id_checks,
        quality,
        coord_summary,
        motion_summary,
        label_summary,
        gap,
        baseline,
        train_sample,
        test_sample,
        train_last,
    )

    compare_ids(train_paths, test_paths, labels, submission)
    print(f"\nWrote report files to: {args.output_dir}")
    print(f"- {args.output_dir / 'summary.md'}")
    print(f"- {args.output_dir / 'report.html'}")
    print(f"- {args.output_dir / 'baseline_summary.csv'}")


if __name__ == "__main__":
    main()
