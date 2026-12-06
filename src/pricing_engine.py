from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.market_sim import compute_exact_dcf_price


NUMERIC_FEATURES = [
    "rating_num",
    "years_to_maturity",
    "coupon_rate",
    "freq",
    "issue_size_mm",
    "days_since_last_trade",
    "dealer_quotes",
    "bid_ask_bps",
    "is_callable",
    "covenant_complexity",
    "illiquidity_score",
    "rf_rate",
    "mod_duration",
]

CATEGORICAL_FEATURES = ["sector", "day_count"]


class HybridSpreadPricingEngine:
    def __init__(self, random_state: int = 42, ridge_weight: float = 0.25) -> None:
        self.random_state = random_state
        self.ridge_weight = float(np.clip(ridge_weight, 0.0, 1.0))

        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_FEATURES),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ]
        )

        self.ridge_model = Pipeline(
            steps=[
                ("prep", self.preprocessor),
                ("reg", Ridge(alpha=5.0, random_state=self.random_state)),
            ]
        )

        self.gbdt_model = Pipeline(
            steps=[
                ("prep", self.preprocessor),
                (
                    "reg",
                    LGBMRegressor(
                        n_estimators=220,
                        learning_rate=0.045,
                        num_leaves=31,
                        subsample_for_bin=5000,
                        min_child_samples=20,
                        reg_alpha=0.5,
                        reg_lambda=1.0,
                        random_state=self.random_state,
                        verbose=-1,
                    ),
                ),
            ]
        )
        self._is_fitted = False

    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
        X["issue_size_mm"] = np.log1p(np.maximum(X["issue_size_mm"], 0.0))
        X["days_since_last_trade"] = np.log1p(np.maximum(X["days_since_last_trade"], 0.0))
        X["bid_ask_bps"] = np.log1p(np.maximum(X["bid_ask_bps"], 0.0))
        return X

    def fit(self, df: pd.DataFrame, target_col: str = "obs_spread") -> "HybridSpreadPricingEngine":
        X = self._extract_features(df)
        y = df[target_col].to_numpy(dtype=np.float64)

        sample_weight = 1.0 / (0.25 + df["illiquidity_score"].to_numpy(dtype=np.float64) ** 2)

        self.ridge_model.fit(X, y, reg__sample_weight=sample_weight)
        self.gbdt_model.fit(X, y, reg__sample_weight=sample_weight)
        self._is_fitted = True
        return self

    def predict_spread(self, df: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("HybridSpreadPricingEngine must be fitted before prediction.")
        X = self._extract_features(df)
        pred_ridge = self.ridge_model.predict(X)
        pred_gbdt = self.gbdt_model.predict(X)
        spread = self.ridge_weight * pred_ridge + (1.0 - self.ridge_weight) * pred_gbdt
        return np.clip(spread, -0.02, 0.60)

    def predict_prices(
        self,
        df: pd.DataFrame,
        spread_override: np.ndarray | None = None,
    ) -> pd.DataFrame:
        pred_spread = (
            self.predict_spread(df)
            if spread_override is None
            else np.clip(np.asarray(spread_override, dtype=np.float64), -0.02, 0.60)
        )
        pred_ytm = df["rf_rate"].to_numpy(dtype=np.float64) + pred_spread

        n = len(df)
        clean_prices = np.zeros(n, dtype=np.float64)
        dirty_prices = np.zeros(n, dtype=np.float64)
        durations = np.zeros(n, dtype=np.float64)

        coupons = df["coupon_rate"].to_numpy(dtype=np.float64)
        maturities = df["years_to_maturity"].to_numpy(dtype=np.float64)
        freqs = df["freq"].to_numpy(dtype=int)
        day_counts = df["day_count"].to_numpy(dtype=str)
        accrueds = df["accrued_fraction"].to_numpy(dtype=np.float64)

        for i in range(n):
            c_p, d_p, m_d = compute_exact_dcf_price(
                face_value=100.0,
                coupon_rate=float(coupons[i]),
                years_to_maturity=float(maturities[i]),
                freq=int(freqs[i]),
                ytm=float(pred_ytm[i]),
                day_count=str(day_counts[i]),
                accrued_fraction=float(accrueds[i]),
            )
            clean_prices[i] = c_p
            dirty_prices[i] = d_p
            durations[i] = m_d

        return pd.DataFrame(
            {
                "pred_spread": pred_spread,
                "pred_ytm": pred_ytm,
                "pred_clean_price": clean_prices,
                "pred_dirty_price": dirty_prices,
                "pred_mod_duration": durations,
            },
            index=df.index,
        )