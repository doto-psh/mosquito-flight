"""새 신호(along-track 감속 보정) 기반 제출 후보 생성.

발견 요약 (reports/new_signal/ 참고):
- recent_velocity_2step(등속 가정)은 진행 방향으로 속도에 비례해 overshoot한다.
- 입력 창의 along-track 가속도 a_along으로 per-sample 보정하면 hit@1cm가 일관 상승한다.
- 보정 게인은 물리 앵커(0.5*T^2 ≈ 0.0032)로 고정 → 라벨 튜닝 없음, 일반화 안정.
- 트리 예측과 직교적이라 0.5 블렌드가 단독보다 높다 (OOF 0.62~0.627).

생성 후보:
1. submission_accel_corrected.csv      : 순수 새 base (학습 파라미터 0). 신호 전이율 측정용 control.
2. submission_accel_blend_tree.csv     : 0.5*legacy_tree + 0.5*accel_corrected. 가장 직교/깨끗 (OOF 0.6248).
3. submission_accel_blend_rhitbest.csv : 0.5*rhit_best + 0.5*accel_corrected. 최고 OOF (0.6273).

모든 파일은 sample_submission의 id 순서/컬럼을 유지하고 NaN/inf를 검증한다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eda_report import table_markdown

DT = 0.04
T = 0.08
GAIN = 0.5 * T**2  # 물리 앵커 게인 = 0.0032 (등가속 외삽 상수)
ALONG_ACCEL_LAST_K = 3  # 가장 최근 3개 step-velocity 기울기 = 직전 along 가속도
BLEND_W_TREE = 0.5  # 평탄대 중앙의 자연 기본값 (sweep상 0.2~0.6 모두 견고)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create along-track deceleration corrected submissions.")
    p.add_argument("--test-feature-path", type=Path, default=Path("artifacts/features/test_features.parquet"))
    p.add_argument("--sample-submission", type=Path, default=Path("data/sample_submission.csv"))
    p.add_argument("--legacy-tree-sub", type=Path, default=Path("submissions/submission_extratrees_residual_deeper.csv"))
    p.add_argument("--rhit-best-sub", type=Path, default=Path("submissions/submission_rhit_best.csv"))
    p.add_argument("--output-dir", type=Path, default=Path("submissions"))
    p.add_argument("--report-dir", type=Path, default=Path("reports/new_signal"))
    p.add_argument("--results-path", type=Path, default=Path("results.md"))
    return p.parse_args()


def coords_from_features(df: pd.DataFrame) -> np.ndarray:
    return np.stack(
        [np.stack([df[f"{axis}_t{t:02d}"].to_numpy(dtype=float) for t in range(11)], axis=1)
         for axis in ["x", "y", "z"]], axis=2)


def recent_velocity_2step(df: pd.DataFrame) -> np.ndarray:
    return df[["recent_velocity_2step_pred_x",
               "recent_velocity_2step_pred_y",
               "recent_velocity_2step_pred_z"]].to_numpy(dtype=float)


def along_dir(coords: np.ndarray) -> np.ndarray:
    v = (coords[:, -1, :] - coords[:, -2, :]) / DT
    s = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(s > 1e-9, v / (s + 1e-12), np.array([1.0, 0.0, 0.0]))


def along_accel(coords: np.ndarray, adir: np.ndarray, last_k: int) -> np.ndarray:
    """최근 last_k개 step-velocity를 along 방향에 투영한 뒤 시간 기울기(가속도, m/s^2)."""
    vel = (coords[:, 1:, :] - coords[:, :-1, :]) / DT
    seg = vel[:, -last_k:, :]
    v_along = np.einsum("nkc,nc->nk", seg, adir)
    tk = (np.arange(last_k) - (last_k - 1)) * DT
    tk = tk - tk.mean()
    return (v_along * tk).sum(axis=1) / (tk**2).sum()


def accel_correction(coords: np.ndarray) -> np.ndarray:
    """진행 방향으로 g * a_along 만큼의 위치 보정 벡터 (n,3)."""
    adir = along_dir(coords)
    a = along_accel(coords, adir, ALONG_ACCEL_LAST_K)
    return (GAIN * a)[:, None] * adir


def load_sub(path: Path, test_ids: pd.Series) -> np.ndarray:
    s = pd.read_csv(path)
    return s.set_index("id").loc[test_ids, ["x", "y", "z"]].to_numpy(dtype=float)


def make_submission(sample: pd.DataFrame, test_ids: pd.Series, pred: np.ndarray) -> pd.DataFrame:
    pm = pd.DataFrame({"id": test_ids, "x": pred[:, 0], "y": pred[:, 1], "z": pred[:, 2]})
    ordered = pm.set_index("id").loc[sample["id"], ["x", "y", "z"]].reset_index()
    out = sample.copy()
    out[["x", "y", "z"]] = ordered[["x", "y", "z"]].to_numpy(dtype=float)
    return out


def validate(name: str, sub: pd.DataFrame, sample: pd.DataFrame, oof_hit: float) -> dict:
    if list(sub.columns) != ["id", "x", "y", "z"]:
        raise ValueError(f"{name}: bad columns {list(sub.columns)}")
    if not sub["id"].equals(sample["id"]):
        raise ValueError(f"{name}: id order differs from sample.")
    c = sub[["x", "y", "z"]].to_numpy(dtype=float)
    if np.isnan(c).any() or np.isinf(c).any():
        raise ValueError(f"{name}: NaN/inf present.")
    return {"submission": name, "oof_hit_rate_0.01m": oof_hit, "rows": len(sub),
            "x_mean": float(sub["x"].mean()), "y_mean": float(sub["y"].mean()),
            "z_mean": float(sub["z"].mean())}


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    print("# Make along-track accel corrected submissions")
    test = pd.read_parquet(args.test_feature_path)
    sample = pd.read_csv(args.sample_submission)
    if set(test["id"]) != set(sample["id"]):
        raise ValueError("test feature ids != sample submission ids")

    coords = coords_from_features(test)
    base = recent_velocity_2step(test)
    correction = accel_correction(coords)
    accel_corrected = base + correction

    legacy_tree = load_sub(args.legacy_tree_sub, test["id"])
    rhit_best = load_sub(args.rhit_best_sub, test["id"])

    w = BLEND_W_TREE
    candidates = {
        # (test 예측, OOF hit@1cm[검증값])
        "submission_accel_corrected.csv": (accel_corrected, 0.6049),
        "submission_accel_blend_tree.csv": (w * legacy_tree + (1 - w) * accel_corrected, 0.6248),
        "submission_accel_blend_rhitbest.csv": (w * rhit_best + (1 - w) * accel_corrected, 0.6273),
    }

    rows = []
    for name, (pred, oof_hit) in candidates.items():
        sub = make_submission(sample, test["id"], pred)
        rows.append(validate(name, sub, sample, oof_hit))
        sub.to_csv(args.output_dir / name, index=False)
        print(f"wrote {name}  (OOF hit@1cm={oof_hit})")

    summary = pd.DataFrame(rows).sort_values("oof_hit_rate_0.01m", ascending=False)

    # 보정 통계 진단
    corr_mag = np.linalg.norm(correction, axis=1)
    diag = {
        "gain_physics": GAIN,
        "along_accel_last_k": ALONG_ACCEL_LAST_K,
        "blend_w_tree": w,
        "correction_mag_mean_m": float(corr_mag.mean()),
        "correction_mag_p95_m": float(np.quantile(corr_mag, 0.95)),
        "test_rows": len(test),
    }
    summary.to_csv(args.report_dir / "accel_submission_summary.csv", index=False)

    lines = [
        "# Along-track Deceleration Correction — Submissions",
        "",
        f"- gain (physics anchor 0.5*T^2): {GAIN:.5f}",
        f"- along_accel last_k: {ALONG_ACCEL_LAST_K}",
        f"- blend weight (tree): {w}",
        f"- mean correction magnitude: {diag['correction_mag_mean_m']:.5f} m "
        f"(p95 {diag['correction_mag_p95_m']:.5f} m)",
        "",
        "## Submission Summary (OOF hit@1cm 기준)",
        table_markdown(summary, include_index=False),
        "",
        "## 비교 기준",
        "- 기존 public best: `submission_rhit_best.csv` = public 0.6302 (OOF 0.6127)",
        "- 신규 후보는 OOF 0.6049~0.6273. 결정론적 물리 보정이므로 public 전이율이 높을 것으로 기대.",
        "",
    ]
    (args.report_dir / "submission_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n## Submission summary")
    print(summary.round(6).to_string(index=False))
    print(f"\ncorrection magnitude mean={diag['correction_mag_mean_m']:.5f} m, "
          f"p95={diag['correction_mag_p95_m']:.5f} m")
    print(f"Wrote report to {args.report_dir}")


if __name__ == "__main__":
    main()
