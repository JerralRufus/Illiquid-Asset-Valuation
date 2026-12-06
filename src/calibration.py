from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.pricing_engine import CATEGORICAL_FEATURES, NUMERIC_FEATURES, HybridSpreadPricingEngine


class ConformalIlliquidityCalibrator:
    def __init__(self, random_state: int = 42, n_folds: int = 5) -> None:
        self.random_state = random_state
        self.n_folds = n_folds
        self.scale_model = Pipeline(
            steps=[
                (
                    "prep",
                    ColumnTransformer(
                        transformers=[
                            ("num", StandardScaler(), NUMERIC_FEATURES),
                            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
                        ]
                    ),
                ),
                (
                    "reg",
                    LGBMRegressor(
                        n_estimators=120,
                        learning_rate=0.035,
                        num_leaves=15,
                        min_child_samples=25,
                        reg_alpha=0.8,
                        reg_lambda=1.5,
                        random_state=self.random_state,
                        verbose=-1,
                    ),
                ),
            ]
        )
        self.q_hat: dict[float, float] = {}
        self.min_scale: float = 1e-4
        self._is_calibrated = False

    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
        X["issue_size_mm"] = np.log1p(np.maximum(X["issue_size_mm"], 0.0))
        X["days_since_last_trade"] = np.log1p(np.maximum(X["days_since_last_trade"], 0.0))
        X["bid_ask_bps"] = np.log1p(np.maximum(X["bid_ask_bps"], 0.0))
        return X

    def _structural_floor(self, df: pd.DataFrame) -> np.ndarray:
        illiq = df["illiquidity_score"].to_numpy(dtype=np.float64)
        staleness = df["days_since_last_trade"].to_numpy(dtype=np.float64)
        rating_num = df["rating_num"].to_numpy(dtype=np.float64)
        return (
            0.0004
            + 0.0032 * (illiq ** 1.6)
            + 0.000025 * staleness
            + 0.00025 * np.maximum(0.0, rating_num - 3.0)
        )

    def _combine_scale(self, log_err_pred: np.ndarray, df: pd.DataFrame) -> np.ndarray:
        learned_scale = np.exp(np.clip(log_err_pred, -10.0, -0.5))
        floor_scale = self._structural_floor(df)
        return np.maximum(0.5 * learned_scale + 0.5 * floor_scale, self.min_scale)

    def _predict_scale(self, df: pd.DataFrame) -> np.ndarray:
        X = self._extract_features(df)
        learned_log_err = self.scale_model.predict(X)
        return self._combine_scale(learned_log_err, df)

    def calibrate(
        self,
        pricing_engine: HybridSpreadPricingEngine,
        df_cal: pd.DataFrame,
        alphas: tuple[float, ...] = (0.10, 0.05),
        target_col: str = "obs_spread",
    ) -> "ConformalIlliquidityCalibrator":
        pred_spread = pricing_engine.predict_spread(df_cal)
        y_true = df_cal[target_col].to_numpy(dtype=np.float64)
        abs_residuals = np.abs(y_true - pred_spread)

        X_cal = self._extract_features(df_cal)
        log_target = np.log(np.maximum(abs_residuals, self.min_scale))

        oof_log_pred = np.zeros(len(df_cal), dtype=np.float64)
        kf = KFold(n_splits=min(self.n_folds, max(2, len(df_cal) // 10)), shuffle=True, random_state=self.random_state)
        for train_idx, val_idx in kf.split(X_cal):
            fold_model = clone(self.scale_model)
            fold_model.fit(X_cal.iloc[train_idx], log_target[train_idx])
            oof_log_pred[val_idx] = fold_model.predict(X_cal.iloc[val_idx])

        self.scale_model.fit(X_cal, log_target)

        oof_scales = self._combine_scale(oof_log_pred, df_cal)
        nonconformity_scores = abs_residuals / oof_scales

        n = len(nonconformity_scores)
        sorted_scores = np.sort(nonconformity_scores)
        self.q_hat.clear()
        for alpha in alphas:
            level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
            idx = min(n - 1, max(0, int(np.ceil(level * n)) - 1))
            self.q_hat[float(alpha)] = float(sorted_scores[idx])

        self._is_calibrated = True
        return self

    def predict_intervals(
        self,
        pricing_engine: HybridSpreadPricingEngine,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        if not self._is_calibrated:
            raise RuntimeError("ConformalIlliquidityCalibrator must be calibrated first.")

        point_df = pricing_engine.predict_prices(df)
        pred_spread = point_df["pred_spread"].to_numpy(dtype=np.float64)
        scales = self._predict_scale(df)

        result = point_df.copy()
        result["uncertainty_scale_bps"] = scales * 10000.0

        for alpha in sorted(self.q_hat.keys(), reverse=True):
            cov_pct = int(round((1.0 - alpha) * 100))
            half_width_spread = self.q_hat[alpha] * scales

            spread_low = np.clip(pred_spread - half_width_spread, -0.02, 0.60)
            spread_high = np.clip(pred_spread + half_width_spread, -0.02, 0.60)

            price_at_high_spread = pricing_engine.predict_prices(df, spread_override=spread_high)
            price_at_low_spread = pricing_engine.predict_prices(df, spread_override=spread_low)

            p_low = np.minimum(
                price_at_high_spread["pred_clean_price"].to_numpy(),
                point_df["pred_clean_price"].to_numpy(),
            )
            p_high = np.maximum(
                price_at_low_spread["pred_clean_price"].to_numpy(),
                point_df["pred_clean_price"].to_numpy(),
            )

            result[f"spread_low_{cov_pct}"] = spread_low
            result[f"spread_high_{cov_pct}"] = spread_high
            result[f"price_low_{cov_pct}"] = p_low
            result[f"price_high_{cov_pct}"] = p_high
            result[f"interval_width_{cov_pct}"] = p_high - p_low

        return result


def evaluate_calibration_metrics(
    df_eval: pd.DataFrame,
    pred_df: pd.DataFrame,
    alpha: float = 0.10,
    price_col: str = "clean_price_obs",
) -> dict[str, float]:
    cov_pct = int(round((1.0 - alpha) * 100))
    y = df_eval[price_col].to_numpy(dtype=np.float64)
    y_hat = pred_df["pred_clean_price"].to_numpy(dtype=np.float64)
    low = pred_df[f"price_low_{cov_pct}"].to_numpy(dtype=np.float64)
    high = pred_df[f"price_high_{cov_pct}"].to_numpy(dtype=np.float64)

    covered = (y >= low) & (y <= high)
    picp = float(np.mean(covered))
    mpiw = float(np.mean(high - low))
    mae = float(np.mean(np.abs(y - y_hat)))
    rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))

    width = high - low
    below = np.maximum(0.0, low - y)
    above = np.maximum(0.0, y - high)
    winkler = float(np.mean(width + (2.0 / alpha) * (below + above)))

    return {
        "nominal_coverage": 1.0 - alpha,
        "picp": picp,
        "mpiw": mpiw,
        "mae": mae,
        "rmse": rmse,
        "winkler_score": winkler,
    }