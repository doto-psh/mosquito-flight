from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from eda_report import table_markdown


SOURCE_MODELS = [
    "baseline_recent_velocity_2step",
    "baseline_damped_velocity",
    "best_ridge",
    "extratrees_residual_deeper",
    "fast_shrink_tree_vs_baseline_0.5",
]
TREE_MODEL = "extratrees_residual_deeper"
BASELINE_MODEL = "baseline_recent_velocity_2step"
CURRENT_ENSEMBLE = "fast_shrink_tree_vs_baseline_0.5"
HIT_THRESHOLDS = [0.01, 0.02, 0.03, 0.05, 0.10]


@dataclass
class Candidate:
    name: str
    pred: np.ndarray
    category: str
    detail: str
    rule: dict[str, object]
    test_applicable: bool = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search ensembles optimized for R-Hit@1cm.")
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
        "--artifact-dir",
        type=Path,
        default=Path("artifacts/models/rhit_ensemble"),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports/rhit_ensemble"),
    )
    parser.add_argument("--results-path", type=Path, default=Path("results.md"))
    return parser.parse_args()


def pred_cols(prefix: str) -> list[str]:
    return [f"{prefix}_x", f"{prefix}_y", f"{prefix}_z"]


def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=1)


def calculate_errors(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return distance(pred, target)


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


def blend(a: np.ndarray, b: np.ndarray, weight_a: float) -> np.ndarray:
    return weight_a * a + (1.0 - weight_a) * b


def validate_oof(features: pd.DataFrame, oof: pd.DataFrame, name: str) -> None:
    required = {"id", "pred_x", "pred_y", "pred_z", "target_x", "target_y", "target_z"}
    missing = required - set(oof.columns)
    if missing:
        raise ValueError(f"{name} OOF is missing columns: {sorted(missing)}")
    if len(oof) != 10000:
        raise ValueError(f"Expected 10000 rows for {name}, got {len(oof)}.")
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
        if not np.allclose(
            joined[f"target_{axis}_feature"].to_numpy(dtype=float),
            joined[f"target_{axis}_oof"].to_numpy(dtype=float),
            atol=1e-12,
        ):
            raise ValueError(f"{name} target_{axis} does not match features.")


def prediction_source(oof: pd.DataFrame, prefix: str) -> pd.DataFrame:
    return oof[["id", "pred_x", "pred_y", "pred_z"]].rename(
        columns={
            "pred_x": f"{prefix}_x",
            "pred_y": f"{prefix}_y",
            "pred_z": f"{prefix}_z",
        }
    )


def speed_thresholds(features: pd.DataFrame) -> list[float]:
    quantiles = features["recent_speed_3d"].quantile([0.2, 0.4, 0.6, 0.8])
    return [float(v) for v in quantiles.to_list()]


def load_sources(
    features: pd.DataFrame,
    splits: pd.DataFrame,
    ridge_oof: pd.DataFrame,
    tree_oof: pd.DataFrame,
    ensemble_oof: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray, dict[str, object]]:
    if len(features) != 10000 or len(splits) != 10000:
        raise ValueError("Expected 10000 rows in features and splits.")
    if set(features["id"]) != set(splits["id"]):
        raise ValueError("Feature ids and split ids do not match.")
    for oof_name, oof in [
        ("ridge", ridge_oof),
        ("tree", tree_oof),
        ("ensemble", ensemble_oof),
    ]:
        validate_oof(features, oof, oof_name)

    base = features[
        [
            "id",
            "target_x",
            "target_y",
            "target_z",
            "recent_speed_3d",
            "recent_accel_3d",
            "min_cos_turn",
            "recent_cos_turn",
        ]
    ].copy()
    base = base.merge(splits[["id", "recent_speed_quantile"]], on="id", validate="one_to_one")
    base = base.merge(
        features[["id", *pred_cols("recent_velocity_2step_pred")]],
        on="id",
        validate="one_to_one",
    )
    base = base.merge(
        features[["id", *pred_cols("damped_velocity_pred")]],
        on="id",
        validate="one_to_one",
    )
    base = base.merge(prediction_source(ridge_oof, "best_ridge"), on="id", validate="one_to_one")
    base = base.merge(
        prediction_source(tree_oof, "extratrees_residual_deeper"),
        on="id",
        validate="one_to_one",
    )
    base = base.merge(
        prediction_source(ensemble_oof, "fast_shrink_tree_vs_baseline_0.5"),
        on="id",
        validate="one_to_one",
    )
    base = base.rename(
        columns={
            "recent_velocity_2step_pred_x": "baseline_recent_velocity_2step_x",
            "recent_velocity_2step_pred_y": "baseline_recent_velocity_2step_y",
            "recent_velocity_2step_pred_z": "baseline_recent_velocity_2step_z",
            "damped_velocity_pred_x": "baseline_damped_velocity_x",
            "damped_velocity_pred_y": "baseline_damped_velocity_y",
            "damped_velocity_pred_z": "baseline_damped_velocity_z",
        }
    )
    numeric = base.drop(columns=["id"]).to_numpy(dtype=float)
    if np.isnan(numeric).any() or np.isinf(numeric).any():
        raise ValueError("Merged source frame contains NaN or inf values.")

    target = base[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    sources = {name: base[pred_cols(name)].to_numpy(dtype=float) for name in SOURCE_MODELS}
    metadata = {
        "speed_thresholds": speed_thresholds(features),
        "speed_bin_source": "train_recent_speed_quantiles",
    }
    return base, sources, target, metadata


def summarize_candidate(candidate: Candidate, target: np.ndarray) -> dict[str, object]:
    row: dict[str, object] = {
        "model": candidate.name,
        "category": candidate.category,
        "detail": candidate.detail,
        "test_applicable": bool(candidate.test_applicable),
    }
    row.update(metric_row(pd.Series(calculate_errors(candidate.pred, target))))
    return row


def add_source_candidates(candidates: dict[str, Candidate], sources: dict[str, np.ndarray]) -> None:
    for name, pred in sources.items():
        candidates[name] = Candidate(
            name=name,
            pred=pred,
            category="source",
            detail="",
            rule={"type": "source", "source": name},
        )


def add_fixed_blends(candidates: dict[str, Candidate], sources: dict[str, np.ndarray]) -> None:
    tree = sources[TREE_MODEL]
    for other_name in [BASELINE_MODEL, "baseline_damped_velocity", "best_ridge"]:
        other = sources[other_name]
        for weight in np.round(np.arange(0.0, 1.0001, 0.01), 2):
            name = f"fixed_tree_{weight:.2f}_{other_name}_{1.0 - weight:.2f}"
            candidates[name] = Candidate(
                name=name,
                pred=blend(tree, other, float(weight)),
                category="fixed_blend",
                detail=f"tree_weight={weight:.2f};other={other_name}",
                rule={
                    "type": "fixed_blend",
                    "left": TREE_MODEL,
                    "right": other_name,
                    "left_weight": float(weight),
                },
            )


def add_fast_speed_shrink(
    candidates: dict[str, Candidate],
    sources: dict[str, np.ndarray],
    speed_bins: np.ndarray,
) -> None:
    tree = sources[TREE_MODEL]
    baseline = sources[BASELINE_MODEL]
    fast_mask = speed_bins == 4
    for weight in np.round(np.arange(0.0, 1.0001, 0.01), 2):
        pred = tree.copy()
        pred[fast_mask] = blend(tree[fast_mask], baseline[fast_mask], float(weight))
        name = f"speed_fast_tree_{weight:.2f}_baseline_{1.0 - weight:.2f}"
        candidates[name] = Candidate(
            name=name,
            pred=pred,
            category="speed_fast_blend",
            detail=f"fast_bin=4;tree_weight={weight:.2f}",
            rule={
                "type": "speed_fast_blend",
                "fast_bin": 4,
                "left": TREE_MODEL,
                "right": BASELINE_MODEL,
                "left_weight": float(weight),
            },
        )


def best_by_hit(rows: list[tuple[str, np.ndarray]], target: np.ndarray) -> tuple[str, np.ndarray, float]:
    scored = []
    for name, pred in rows:
        errors = calculate_errors(pred, target)
        scored.append((float((errors <= 0.01).mean()), float(errors.mean()), name, pred))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    hit, _mean, name, pred = scored[0]
    return name, pred, hit


def add_speed_bin_best_candidates(
    candidates: dict[str, Candidate],
    sources: dict[str, np.ndarray],
    target: np.ndarray,
    speed_bins: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for mode in ["source", "tree_baseline_blend", "tree_damped_blend", "tree_ridge_blend"]:
        pred = np.zeros_like(target)
        rule_bins: dict[str, object] = {}
        for speed_bin in sorted(np.unique(speed_bins)):
            mask = speed_bins == speed_bin
            if mode == "source":
                choices = [(name, value[mask]) for name, value in sources.items()]
            else:
                if mode == "tree_baseline_blend":
                    other_name = BASELINE_MODEL
                elif mode == "tree_damped_blend":
                    other_name = "baseline_damped_velocity"
                else:
                    other_name = "best_ridge"
                choices = [
                    (
                        f"tree_{weight:.2f}_{other_name}_{1.0 - weight:.2f}",
                        blend(sources[TREE_MODEL][mask], sources[other_name][mask], float(weight)),
                    )
                    for weight in np.round(np.arange(0.0, 1.0001, 0.01), 2)
                ]
            best_name, best_pred, best_hit = best_by_hit(choices, target[mask])
            pred[mask] = best_pred
            rule_bins[str(int(speed_bin))] = best_name
            rows.append(
                {
                    "model": f"speed_bin_best_{mode}",
                    "speed_bin": int(speed_bin),
                    "selected_rule": best_name,
                    "bin_hit_rate_0.01m": best_hit,
                    "count": int(mask.sum()),
                }
            )
        name = f"speed_bin_best_{mode}"
        candidates[name] = Candidate(
            name=name,
            pred=pred,
            category="speed_bin_best",
            detail=mode,
            rule={"type": "speed_bin_best", "mode": mode, "bins": rule_bins},
        )
    return pd.DataFrame(rows)


def add_disagreement_rules(
    candidates: dict[str, Candidate],
    sources: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows = []
    proxies = {
        "tree_vs_baseline_distance": distance(sources[TREE_MODEL], sources[BASELINE_MODEL]),
        "tree_vs_ridge_distance": distance(sources[TREE_MODEL], sources["best_ridge"]),
    }
    quantiles = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99]
    fallback_specs = [
        (BASELINE_MODEL, sources[BASELINE_MODEL]),
        ("baseline_damped_velocity", sources["baseline_damped_velocity"]),
        ("best_ridge", sources["best_ridge"]),
        ("current_ensemble", sources[CURRENT_ENSEMBLE]),
        ("tree_0.50_baseline_0.50", blend(sources[TREE_MODEL], sources[BASELINE_MODEL], 0.50)),
        ("tree_0.75_baseline_0.25", blend(sources[TREE_MODEL], sources[BASELINE_MODEL], 0.75)),
    ]
    for proxy_name, proxy_values in proxies.items():
        for quantile in quantiles:
            threshold = float(np.quantile(proxy_values, quantile))
            low_mask = proxy_values <= threshold
            for fallback_name, fallback_pred in fallback_specs:
                pred = sources[TREE_MODEL].copy()
                pred[~low_mask] = fallback_pred[~low_mask]
                name = (
                    f"disagree_{proxy_name}_q{quantile:.3f}_"
                    f"tree_else_{fallback_name}"
                )
                candidates[name] = Candidate(
                    name=name,
                    pred=pred,
                    category="disagreement_rule",
                    detail=f"{proxy_name}<={threshold:.6f};else={fallback_name}",
                    rule={
                        "type": "disagreement_rule",
                        "proxy": proxy_name,
                        "threshold_quantile": float(quantile),
                        "threshold": threshold,
                        "low_disagreement_source": TREE_MODEL,
                        "high_disagreement_source": fallback_name,
                    },
                )
                rows.append(
                    {
                        "model": name,
                        "proxy": proxy_name,
                        "threshold_quantile": float(quantile),
                        "threshold": threshold,
                        "fallback": fallback_name,
                        "low_count": int(low_mask.sum()),
                        "high_count": int((~low_mask).sum()),
                    }
                )
    return pd.DataFrame(rows)


def evaluate_candidates(candidates: dict[str, Candidate], target: np.ndarray) -> pd.DataFrame:
    rows = [summarize_candidate(candidate, target) for candidate in candidates.values()]
    return pd.DataFrame(rows).sort_values(
        ["hit_rate_0.01m", "mean_error", "p95_error"],
        ascending=[False, True, True],
    ).reset_index(drop=True)


def summarize_speed_per_candidate(
    candidates: dict[str, Candidate],
    target: np.ndarray,
    speed_bins: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for candidate in candidates.values():
        errors = calculate_errors(candidate.pred, target)
        for speed_bin in sorted(np.unique(speed_bins)):
            mask = speed_bins == speed_bin
            row: dict[str, object] = {
                "model": candidate.name,
                "category": candidate.category,
                "recent_speed_quantile": int(speed_bin),
            }
            row.update(metric_row(pd.Series(errors[mask])))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["recent_speed_quantile", "hit_rate_0.01m", "mean_error"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def boundary_results(
    candidates: dict[str, Candidate],
    target: np.ndarray,
    current_pred: np.ndarray,
) -> pd.DataFrame:
    current_errors = calculate_errors(current_pred, target)
    current_hit = current_errors <= 0.01
    boundary_mask = (current_errors >= 0.008) & (current_errors <= 0.015)
    rows = []
    for candidate in candidates.values():
        errors = calculate_errors(candidate.pred, target)
        hit = errors <= 0.01
        rows.append(
            {
                "model": candidate.name,
                "category": candidate.category,
                "boundary_count": int(boundary_mask.sum()),
                "boundary_hit_rate_0.01m": float(hit[boundary_mask].mean()),
                "boundary_current_hit_rate_0.01m": float(current_hit[boundary_mask].mean()),
                "boundary_hit_to_miss": int((current_hit[boundary_mask] & ~hit[boundary_mask]).sum()),
                "boundary_miss_to_hit": int((~current_hit[boundary_mask] & hit[boundary_mask]).sum()),
                "boundary_net_hit_gain": int(
                    (~current_hit[boundary_mask] & hit[boundary_mask]).sum()
                    - (current_hit[boundary_mask] & ~hit[boundary_mask]).sum()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["boundary_net_hit_gain", "boundary_hit_rate_0.01m"],
        ascending=[False, False],
    ).reset_index(drop=True)


def oracle_diagnostics(sources: dict[str, np.ndarray], target: np.ndarray) -> pd.DataFrame:
    source_errors = np.column_stack(
        [calculate_errors(sources[name], target) for name in SOURCE_MODELS]
    )
    oracle_errors = source_errors.min(axis=1)
    rows = [
        {
            "diagnostic": "source_oracle",
            "source_count": len(SOURCE_MODELS),
            **metric_row(pd.Series(oracle_errors)),
        }
    ]
    return pd.DataFrame(rows)


def build_best_hit_summary(
    summary: pd.DataFrame,
    speed_summary: pd.DataFrame,
    boundary_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    best_hit = summary.iloc[0].copy()
    best_hit["selection"] = "best_hit_0.01m"
    rows.append(best_hit)
    best_mean = summary.sort_values(["mean_error", "hit_rate_0.01m"], ascending=[True, False]).iloc[0].copy()
    best_mean["selection"] = "best_mean_error"
    rows.append(best_mean)
    best_p95 = summary.sort_values(["p95_error", "hit_rate_0.01m"], ascending=[True, False]).iloc[0].copy()
    best_p95["selection"] = "best_p95_error"
    rows.append(best_p95)
    fast = speed_summary[speed_summary["recent_speed_quantile"] == 4]
    best_fast = fast.sort_values(["hit_rate_0.01m", "mean_error"], ascending=[False, True]).iloc[0]
    best_fast_row = summary[summary["model"] == best_fast["model"]].iloc[0].copy()
    best_fast_row["selection"] = "best_fast_speed_hit_0.01m"
    rows.append(best_fast_row)
    best_boundary = boundary_summary.iloc[0]
    best_boundary_row = summary[summary["model"] == best_boundary["model"]].iloc[0].copy()
    best_boundary_row["selection"] = "best_boundary_net_hit_gain"
    rows.append(best_boundary_row)
    return pd.DataFrame(rows)


def make_oof_frame(
    candidate: Candidate,
    base: pd.DataFrame,
    target: np.ndarray,
    speed_bins: np.ndarray,
) -> pd.DataFrame:
    errors = calculate_errors(candidate.pred, target)
    err_vec = candidate.pred - target
    return pd.DataFrame(
        {
            "id": base["id"],
            "model": candidate.name,
            "pred_x": candidate.pred[:, 0],
            "pred_y": candidate.pred[:, 1],
            "pred_z": candidate.pred[:, 2],
            "target_x": target[:, 0],
            "target_y": target[:, 1],
            "target_z": target[:, 2],
            "err_x": err_vec[:, 0],
            "err_y": err_vec[:, 1],
            "err_z": err_vec[:, 2],
            "error_3d": errors,
            "hit_0.01m": errors <= 0.01,
            "recent_speed_3d": base["recent_speed_3d"],
            "recent_speed_bin": speed_bins,
        }
    )


def validate_outputs(
    summary: pd.DataFrame,
    oof: pd.DataFrame,
    metadata: dict[str, object],
) -> None:
    current = summary[summary["model"] == CURRENT_ENSEMBLE]
    if current.empty or not np.isclose(float(current.iloc[0]["hit_rate_0.01m"]), 0.6050, atol=1e-12):
        raise ValueError("Current ensemble hit@1cm was not reproduced.")
    if len(oof) != 10000:
        raise ValueError(f"Expected 10000 best OOF rows, got {len(oof)}.")
    if oof[["pred_x", "pred_y", "pred_z", "error_3d"]].isna().any().any():
        raise ValueError("Best OOF frame contains NaN values.")
    hit_from_oof = float(oof["hit_0.01m"].mean())
    hit_from_metadata = float(metadata["hit_rate_0.01m"])
    if not np.isclose(hit_from_oof, hit_from_metadata, atol=1e-12):
        raise ValueError("Best OOF hit rate does not match metadata.")
    if metadata.get("rule", {}).get("type") == "source_oracle":
        raise ValueError("Diagnostic oracle must not be selected as best candidate.")


def write_summary(
    report_dir: Path,
    summary: pd.DataFrame,
    best_summary: pd.DataFrame,
    speed_best: pd.DataFrame,
    disagreement_results: pd.DataFrame,
    boundary: pd.DataFrame,
    oracle: pd.DataFrame,
) -> None:
    best = summary.iloc[0]
    lines = [
        "# Hit@1cm-Oriented Ensemble Search",
        "",
        f"- best_hit_model: `{best['model']}`",
        f"- best_hit_rate_0.01m: {best['hit_rate_0.01m']:.4f}",
        f"- best_mean_error: {best['mean_error']:.6f} m",
        "",
        "## Best Selection Summary",
        table_markdown(best_summary, include_index=False),
        "",
        "## Top Hit Grid Results",
        table_markdown(summary.head(30), include_index=False),
        "",
        "## Speed-Aware Selection Details",
        table_markdown(speed_best, include_index=False),
        "",
        "## Disagreement Rule Top Results",
        table_markdown(disagreement_results.head(30), include_index=False),
        "",
        "## Boundary Rule Top Results",
        table_markdown(boundary.head(30), include_index=False),
        "",
        "## Oracle Diagnostics",
        table_markdown(oracle, include_index=False),
        "",
    ]
    (report_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def append_results(
    results_path: Path,
    summary: pd.DataFrame,
    best_summary: pd.DataFrame,
    boundary: pd.DataFrame,
    oracle: pd.DataFrame,
) -> None:
    best = summary.iloc[0]
    current = summary[summary["model"] == CURRENT_ENSEMBLE].iloc[0]
    best_fast = best_summary[best_summary["selection"] == "best_fast_speed_hit_0.01m"].iloc[0]
    best_boundary = boundary.iloc[0]
    oracle_row = oracle.iloc[0]
    lines = [
        "",
        "## 2026-05-29: Hit@1cm-Oriented Ensemble Search",
        "",
        "### 실행",
        "",
        "```bash",
        "uv run python rhit_ensemble_search.py",
        "```",
        "",
        "주요 산출물:",
        "",
        "- `reports/rhit_ensemble/hit_grid_results.csv`",
        "- `reports/rhit_ensemble/best_hit_summary.csv`",
        "- `reports/rhit_ensemble/speed_aware_grid_results.csv`",
        "- `reports/rhit_ensemble/disagreement_rule_results.csv`",
        "- `reports/rhit_ensemble/boundary_rule_results.csv`",
        "- `reports/rhit_ensemble/oracle_diagnostics.csv`",
        "- `artifacts/models/rhit_ensemble/oof_predictions.csv`",
        "- `artifacts/models/rhit_ensemble/ensemble_metadata.json`",
        "- `reports/rhit_ensemble/summary.md`",
        "",
        "### 결과",
        "",
        f"- best hit@1cm model: `{best['model']}` / `{best['hit_rate_0.01m']:.4f}`",
        f"- current ensemble hit@1cm: `{current['hit_rate_0.01m']:.4f}`",
        f"- best 대비 current improvement: `{float(best['hit_rate_0.01m']) - float(current['hit_rate_0.01m']):+.4f}`",
        f"- best mean error: `{best['mean_error']:.6f} m`",
        f"- fast-speed best model: `{best_fast['model']}` / overall hit `{best_fast['hit_rate_0.01m']:.4f}`",
        f"- boundary best net gain candidate: `{best_boundary['model']}` / net `{int(best_boundary['boundary_net_hit_gain'])}`",
        f"- source oracle hit@1cm upper bound: `{oracle_row['hit_rate_0.01m']:.4f}`",
        "",
        "### 해석",
        "",
        "- 이번 단계부터 후보 선택 기준은 `mean_error`가 아니라 `hit_rate_0.01m`이다.",
        "- source oracle 상한은 현재 예측 후보 조합만으로도 더 높은 hit 가능성이 있음을 보여주지만, label 기반 선택이므로 제출 후보로 쓰지 않는다.",
        "- best rule은 metadata로 저장했으므로 다음 submission 단계에서 test feature와 source prediction을 사용해 재현할 수 있다.",
        "- 다음 단계는 `10. Hit@1cm-Focused Model Training`이며, ensemble으로 해결되지 않는 miss를 줄이기 위해 모델 자체를 hit 기준으로 재탐색한다.",
    ]
    with results_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def main() -> None:
    args = parse_args()
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    print("# Hit@1cm-oriented ensemble search")
    features = pd.read_parquet(args.feature_path)
    splits = pd.read_parquet(args.split_path)
    ridge_oof = pd.read_csv(args.ridge_oof)
    tree_oof = pd.read_csv(args.tree_oof)
    ensemble_oof = pd.read_csv(args.ensemble_oof)

    base, sources, target, source_metadata = load_sources(
        features,
        splits,
        ridge_oof,
        tree_oof,
        ensemble_oof,
    )
    speed_bins = base["recent_speed_quantile"].to_numpy(dtype=int)

    candidates: dict[str, Candidate] = {}
    add_source_candidates(candidates, sources)
    add_fixed_blends(candidates, sources)
    add_fast_speed_shrink(candidates, sources, speed_bins)
    speed_selection = add_speed_bin_best_candidates(candidates, sources, target, speed_bins)
    disagreement_meta = add_disagreement_rules(candidates, sources)

    summary = evaluate_candidates(candidates, target)
    speed_summary = summarize_speed_per_candidate(candidates, target, speed_bins)
    boundary = boundary_results(candidates, target, sources[CURRENT_ENSEMBLE])
    oracle = oracle_diagnostics(sources, target)
    best_summary = build_best_hit_summary(summary, speed_summary, boundary)

    disagreement_results = summary[summary["category"] == "disagreement_rule"].merge(
        disagreement_meta,
        on="model",
        how="left",
        validate="one_to_one",
    )
    speed_aware_results = summary[summary["category"].str.startswith("speed")].copy()
    best_name = str(summary.iloc[0]["model"])
    best_candidate = candidates[best_name]
    oof = make_oof_frame(best_candidate, base, target, speed_bins)
    metadata = {
        "model": best_candidate.name,
        "category": best_candidate.category,
        "detail": best_candidate.detail,
        "primary_metric": "hit_rate_0.01m",
        "hit_rate_0.01m": float(summary.iloc[0]["hit_rate_0.01m"]),
        "mean_error": float(summary.iloc[0]["mean_error"]),
        "p95_error": float(summary.iloc[0]["p95_error"]),
        "p99_error": float(summary.iloc[0]["p99_error"]),
        "rule": best_candidate.rule,
        "source_metadata": source_metadata,
    }
    validate_outputs(summary, oof, metadata)

    summary.to_csv(args.report_dir / "hit_grid_results.csv", index=False)
    best_summary.to_csv(args.report_dir / "best_hit_summary.csv", index=False)
    speed_aware_results.to_csv(args.report_dir / "speed_aware_grid_results.csv", index=False)
    speed_selection.to_csv(args.report_dir / "speed_bin_selection_details.csv", index=False)
    disagreement_results.to_csv(args.report_dir / "disagreement_rule_results.csv", index=False)
    boundary.to_csv(args.report_dir / "boundary_rule_results.csv", index=False)
    oracle.to_csv(args.report_dir / "oracle_diagnostics.csv", index=False)
    oof.to_csv(args.artifact_dir / "oof_predictions.csv", index=False)
    (args.artifact_dir / "ensemble_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    write_summary(
        args.report_dir,
        summary,
        best_summary,
        speed_selection,
        disagreement_results,
        boundary,
        oracle,
    )
    append_results(args.results_path, summary, best_summary, boundary, oracle)

    print("\n## Best hit summary")
    print(table_markdown(best_summary, include_index=False))
    print("\n## Top hit grid results")
    print(table_markdown(summary.head(20), include_index=False))
    print(f"\nWrote reports to {args.report_dir}")


if __name__ == "__main__":
    main()
