from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd

from src.calibration import ConformalIlliquidityCalibrator, evaluate_calibration_metrics
from src.market_sim import generate_fixed_income_dataset
from src.pricing_engine import HybridSpreadPricingEngine


def run_end_to_end_pipeline(
    n_train: int = 1600,
    n_cal: int = 700,
    n_test: int = 700,
    n_stress: int = 400,
    seed: int = 42,
    artifact_dir: str = "artifacts",
) -> dict:
    t0 = time.perf_counter()
    out_path = Path(artifact_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df_all = generate_fixed_income_dataset(
        n_samples=n_train + n_cal + n_test,
        seed=seed,
        stress_regime=False,
    )
    df_train = df_all.iloc[:n_train].reset_index(drop=True)
    df_cal = df_all.iloc[n_train : n_train + n_cal].reset_index(drop=True)
    df_test = df_all.iloc[n_train + n_cal :].reset_index(drop=True)

    df_stress = generate_fixed_income_dataset(
        n_samples=n_stress,
        seed=seed + 999,
        stress_regime=True,
    )

    t_fit_start = time.perf_counter()
    engine = HybridSpreadPricingEngine(random_state=seed).fit(df_train)
    calibrator = ConformalIlliquidityCalibrator(random_state=seed).calibrate(
        engine, df_cal, alphas=(0.10, 0.05)
    )
    train_cal_seconds = time.perf_counter() - t_fit_start

    t_inf_start = time.perf_counter()
    test_preds = calibrator.predict_intervals(engine, df_test)
    inf_seconds = time.perf_counter() - t_inf_start
    latency_ms_per_bond = (inf_seconds / len(df_test)) * 1000.0
    throughput_bonds_per_sec = len(df_test) / max(inf_seconds, 1e-6)

    stress_preds = calibrator.predict_intervals(engine, df_stress)

    metrics_90 = evaluate_calibration_metrics(df_test, test_preds, alpha=0.10)
    metrics_95 = evaluate_calibration_metrics(df_test, test_preds, alpha=0.05)
    stress_metrics_90 = evaluate_calibration_metrics(df_stress, stress_preds, alpha=0.10)

    merged_test = pd.concat(
        [
            df_test[
                [
                    "instrument_id",
                    "rating",
                    "sector",
                    "years_to_maturity",
                    "coupon_rate",
                    "days_since_last_trade",
                    "illiquidity_score",
                    "liquidity_bucket",
                    "clean_price_true",
                    "clean_price_obs",
                ]
            ],
            test_preds,
        ],
        axis=1,
    )

    bucket_breakdown: dict[str, dict[str, float]] = {}
    for bucket, grp in merged_test.groupby("liquidity_bucket"):
        sub_df = df_test.loc[grp.index]
        sub_pred = test_preds.loc[grp.index]
        m90 = evaluate_calibration_metrics(sub_df, sub_pred, alpha=0.10)
        bucket_breakdown[str(bucket)] = {
            "count": int(len(grp)),
            "picp_90": round(m90["picp"], 4),
            "mpiw_90": round(m90["mpiw"], 4),
            "mae": round(m90["mae"], 4),
            "winkler_90": round(m90["winkler_score"], 4),
        }

    merged_test.to_csv(out_path / "valuation_predictions.csv", index=False)

    summary = {
        "dataset": {
            "n_train": n_train,
            "n_cal": n_cal,
            "n_test": n_test,
            "n_stress": n_stress,
        },
        "performance": {
            "total_runtime_sec": round(time.perf_counter() - t0, 3),
            "train_and_calibrate_sec": round(train_cal_seconds, 3),
            "inference_latency_ms_per_instrument": round(latency_ms_per_bond, 4),
            "inference_throughput_instruments_per_sec": round(throughput_bonds_per_sec, 1),
        },
        "test_metrics_90": {k: round(v, 4) for k, v in metrics_90.items()},
        "test_metrics_95": {k: round(v, 4) for k, v in metrics_95.items()},
        "stress_regime_metrics_90": {k: round(v, 4) for k, v in stress_metrics_90.items()},
        "liquidity_bucket_breakdown_90": bucket_breakdown,
    }

    with open(out_path / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== YUBI PS2: ILLIQUID ASSET VALUATION & UNCERTAINTY CALIBRATION ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_end_to_end_pipeline()