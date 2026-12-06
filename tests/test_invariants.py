from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
import pytest

from src.calibration import ConformalIlliquidityCalibrator, evaluate_calibration_metrics
from src.market_sim import compute_exact_dcf_price, generate_fixed_income_dataset
from src.pricing_engine import HybridSpreadPricingEngine


@pytest.fixture(scope="module")
def fitted_system():
    df = generate_fixed_income_dataset(n_samples=1600, seed=101, stress_regime=False)
    df_train = df.iloc[:800].reset_index(drop=True)
    df_cal = df.iloc[800:1200].reset_index(drop=True)
    df_test = df.iloc[1200:].reset_index(drop=True)

    engine = HybridSpreadPricingEngine(random_state=101).fit(df_train)
    calibrator = ConformalIlliquidityCalibrator(random_state=101).calibrate(
        engine, df_cal, alphas=(0.10, 0.05)
    )
    preds = calibrator.predict_intervals(engine, df_test)
    return engine, calibrator, df_test, preds


def test_invariant_1_price_yield_strict_monotonicity():
    yields = np.linspace(-0.01, 0.25, 30)
    prices = [
        compute_exact_dcf_price(
            face_value=100.0,
            coupon_rate=0.075,
            years_to_maturity=7.5,
            freq=2,
            ytm=float(y),
            day_count="ACT/365",
            accrued_fraction=0.25,
        )[0]
        for y in yields
    ]
    diffs = np.diff(prices)
    assert np.all(diffs < 0.0), "Clean price must strictly decrease as YTM increases."


def test_invariant_2_interval_nesting_and_positivity(fitted_system):
    _, _, _, preds = fitted_system
    p_low_95 = preds["price_low_95"].to_numpy()
    p_low_90 = preds["price_low_90"].to_numpy()
    p_hat = preds["pred_clean_price"].to_numpy()
    p_high_90 = preds["price_high_90"].to_numpy()
    p_high_95 = preds["price_high_95"].to_numpy()

    assert np.all(p_low_95 > 0.0), "All lower price bounds must remain strictly positive."
    assert np.all(p_low_95 <= p_low_90 + 1e-9), "95% lower bound must not exceed 90% lower bound."
    assert np.all(p_low_90 <= p_hat + 1e-9), "90% lower bound must not exceed point estimate."
    assert np.all(p_hat <= p_high_90 + 1e-9), "Point estimate must not exceed 90% upper bound."
    assert np.all(p_high_90 <= p_high_95 + 1e-9), "90% upper bound must not exceed 95% upper bound."


def test_invariant_3_uncertainty_scales_with_illiquidity(fitted_system):
    engine, calibrator, df_test, _ = fitted_system
    base = df_test.iloc[:50].copy()

    liquid_clone = base.copy()
    liquid_clone["days_since_last_trade"] = 0.0
    liquid_clone["bid_ask_bps"] = 5.0
    liquid_clone["dealer_quotes"] = 12
    liquid_clone["illiquidity_score"] = 0.08

    illiquid_clone = base.copy()
    illiquid_clone["days_since_last_trade"] = 150.0
    illiquid_clone["bid_ask_bps"] = 280.0
    illiquid_clone["dealer_quotes"] = 0
    illiquid_clone["illiquidity_score"] = 0.94

    pred_liq = calibrator.predict_intervals(engine, liquid_clone)
    pred_illiq = calibrator.predict_intervals(engine, illiquid_clone)

    assert np.all(
        pred_illiq["interval_width_90"].to_numpy() > pred_liq["interval_width_90"].to_numpy()
    ), "Illiquid stale bonds must exhibit strictly wider calibrated intervals than liquid bonds."


def test_invariant_4_conformal_empirical_coverage(fitted_system):
    _, _, df_test, preds = fitted_system
    m90 = evaluate_calibration_metrics(df_test, preds, alpha=0.10)
    m95 = evaluate_calibration_metrics(df_test, preds, alpha=0.05)

    assert 0.84 <= m90["picp"] <= 0.97, f"90% PICP out of finite-sample tolerance: {m90['picp']}"
    assert 0.89 <= m95["picp"] <= 0.99, f"95% PICP out of finite-sample tolerance: {m95['picp']}"


def test_invariant_5_adversarial_edge_cases(fitted_system):
    engine, calibrator, df_test, _ = fitted_system
    adv = df_test.iloc[:6].copy().reset_index(drop=True)

    # Case 0: Zero-coupon long bond
    adv.loc[0, ["coupon_rate", "freq", "years_to_maturity"]] = [0.0, 0, 25.0]
    # Case 1: Negative risk-free rate regime
    adv.loc[1, ["rf_rate", "rating_num"]] = [-0.005, 1.0]
    # Case 2: Distressed CCC bond with 365-day stale trade & zero dealer quotes
    adv.loc[2, ["rating", "rating_num", "days_since_last_trade", "dealer_quotes", "illiquidity_score"]] = [
        "CCC",
        7.0,
        365.0,
        0,
        0.99,
    ]
    # Case 3: Near-maturity bond (1 day remaining)
    adv.loc[3, ["years_to_maturity", "accrued_fraction"]] = [1.0 / 365.0, 0.99]
    # Case 4: Unseen sector category
    adv.loc[4, "sector"] = "Exotic_Structured_CLO"
    # Case 5: Extreme high coupon
    adv.loc[5, "coupon_rate"] = 0.22

    out = calibrator.predict_intervals(engine, adv)
    numeric_cols = out.select_dtypes(include=[np.number]).columns
    assert not np.isnan(out[numeric_cols].to_numpy()).any(), "NaN produced on adversarial inputs."
    assert not np.isinf(out[numeric_cols].to_numpy()).any(), "Inf produced on adversarial inputs."
    assert np.all(out["pred_clean_price"].to_numpy() > 0.0)