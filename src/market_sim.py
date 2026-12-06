from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


RATING_ORDINAL_MAP = {
    "AAA": 1,
    "AA": 2,
    "A": 3,
    "BBB": 4,
    "BB": 5,
    "B": 6,
    "CCC": 7,
}

SECTORS = ["Sovereign_Proxy", "Financials", "Industrials", "Infrastructure", "NBFC_Credit"]
DAY_COUNTS = ["ACT/365", "30/360", "ACT/ACT"]


@dataclass(frozen=True)
class NSSCurveParams:
    """Nelson-Siegel-Svensson continuous zero-coupon yield curve parameters."""

    beta0: float = 0.068  # Long-run yield level (~6.8%)
    beta1: float = -0.015  # Slope
    beta2: float = 0.012  # Medium-term curvature
    beta3: float = -0.008  # Second hump
    tau1: float = 1.8
    tau2: float = 6.5

    def zero_rate(self, tau: np.ndarray | float) -> np.ndarray:
        t = np.maximum(np.asarray(tau, dtype=np.float64), 1e-4)
        x1 = t / self.tau1
        x2 = t / self.tau2
        f1 = (1.0 - np.exp(-x1)) / x1
        f2 = f1 - np.exp(-x1)
        f3 = (1.0 - np.exp(-x2)) / x2 - np.exp(-x2)
        return self.beta0 + self.beta1 * f1 + self.beta2 * f2 + self.beta3 * f3


def compute_exact_dcf_price(
    face_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    freq: int,
    ytm: float,
    day_count: str = "ACT/365",
    accrued_fraction: float = 0.0,
) -> tuple[float, float, float]:
    """
    Deterministic fixed-income DCF pricer returning (clean_price, dirty_price, mod_duration).
    Handles zero-coupon bonds (coupon_rate == 0 or freq == 0) and standard bullet bonds.
    """
    if years_to_maturity <= 0.0:
        return face_value, face_value, 0.0

    # Day-count basis adjustment factor
    basis_adj = 1.0 if day_count in ("ACT/365", "ACT/ACT") else (365.0 / 360.0)

    if coupon_rate <= 0.0 or freq <= 0:
        t_eff = years_to_maturity * basis_adj
        disc = (1.0 + max(ytm, -0.95)) ** (-t_eff)
        dirty = face_value * disc
        mod_dur = t_eff / (1.0 + max(ytm, -0.95))
        return dirty, dirty, mod_dur

    n_periods = max(1, int(np.ceil(years_to_maturity * freq)))
    dt = 1.0 / freq
    # Time to each future cash flow accounting for partial first period
    first_cf_t = years_to_maturity - (n_periods - 1) * dt
    times = np.array([first_cf_t + k * dt for k in range(n_periods)], dtype=np.float64) * basis_adj

    coupon_cf = face_value * (coupon_rate / freq)
    cash_flows = np.full(n_periods, coupon_cf, dtype=np.float64)
    cash_flows[-1] += face_value

    y_per_period = max(ytm, -0.95) / freq
    discount_factors = (1.0 + y_per_period) ** (-times * freq)
    pv_cfs = cash_flows * discount_factors
    dirty_price = float(np.sum(pv_cfs))

    # Accrued interest subtraction for clean price
    accrued_interest = coupon_cf * np.clip(accrued_fraction, 0.0, 0.999)
    clean_price = max(1e-4, dirty_price - accrued_interest)

    mac_dur = float(np.sum(times * pv_cfs) / max(dirty_price, 1e-8))
    mod_dur = mac_dur / (1.0 + y_per_period)
    return clean_price, dirty_price, mod_dur


def generate_fixed_income_dataset(
    n_samples: int = 2500,
    seed: int = 42,
    stress_regime: bool = False,
) -> pd.DataFrame:
    """
    Generate a synthetic universe of liquid, semi-liquid, and deeply illiquid bonds.
    If `stress_regime=True`, simulates an out-of-sample liquidity freeze & spread widening shock.
    """
    rng = np.random.default_rng(seed)

    # Curve shifts across observation dates / market snapshots
    curve_shift = 0.014 if stress_regime else 0.0
    curve = NSSCurveParams(
        beta0=0.068 + curve_shift,
        beta1=-0.015 - (0.008 if stress_regime else 0.0),
    )

    ratings = rng.choice(
        list(RATING_ORDINAL_MAP.keys()),
        size=n_samples,
        p=[0.12, 0.18, 0.24, 0.22, 0.12, 0.08, 0.04],
    )
    rating_num = np.array([RATING_ORDINAL_MAP[r] for r in ratings], dtype=np.float64)

    sector_idx = rng.integers(0, len(SECTORS), size=n_samples)
    sectors = [SECTORS[i] for i in sector_idx]
    sector_spread_adj = np.array([-0.002, 0.0025, 0.0035, 0.0045, 0.0085])[sector_idx]

    day_counts = rng.choice(DAY_COUNTS, size=n_samples, p=[0.55, 0.30, 0.15])
    years_to_maturity = np.round(rng.uniform(0.5, 20.0, size=n_samples), 3)
    coupon_rate = np.where(
        rng.random(n_samples) < 0.12,
        0.0,  # 12% zero-coupon bonds
        np.round(rng.uniform(0.045, 0.115, size=n_samples), 4),
    )
    freq = np.where(coupon_rate == 0.0, 0, rng.choice([1, 2, 4], size=n_samples, p=[0.2, 0.65, 0.15]))
    accrued_fraction = np.where(freq == 0, 0.0, rng.uniform(0.0, 0.95, size=n_samples))

    # Issue size ($M) & microstructure liquidity features
    issue_size_mm = np.exp(rng.normal(loc=4.8, scale=1.15, size=n_samples))  # ~$15M to $2,000M
    issue_size_mm = np.clip(issue_size_mm, 10.0, 3000.0)

    # Days since last observed trade (0 = actively traded today; up to 180 days = deeply illiquid)
    base_staleness = rng.exponential(scale=18.0, size=n_samples) * (250.0 / issue_size_mm) ** 0.35
    if stress_regime:
        base_staleness *= 1.85
    days_since_last_trade = np.clip(base_staleness, 0.0, 240.0)

    # Dealer quote count (0 to 12) & bid-ask spread in bps
    dealer_quotes = np.clip(
        rng.poisson(lam=np.maximum(0.2, 6.5 * np.exp(-days_since_last_trade / 25.0))),
        0,
        15,
    )
    bid_ask_bps = (
        4.0
        + 1.35 * days_since_last_trade
        + 45.0 / np.sqrt(issue_size_mm)
        + 2.8 * (rating_num ** 1.4)
        + rng.gamma(shape=2.0, scale=2.5, size=n_samples)
    )
    if stress_regime:
        bid_ask_bps *= 1.45

    is_callable = (rng.random(n_samples) < 0.22).astype(int)
    covenant_complexity = rng.integers(1, 6, size=n_samples)  # 1 (standard) to 5 (bespoke)

    # Normalized Illiquidity Score in [0, 1] (0 = highly liquid, 1 = deeply illiquid)
    illiq_raw = (
        0.40 * np.tanh(days_since_last_trade / 45.0)
        + 0.25 * np.tanh(bid_ask_bps / 120.0)
        + 0.20 * (1.0 - np.tanh(issue_size_mm / 300.0))
        + 0.15 * (1.0 - dealer_quotes / 15.0)
    )
    illiquidity_score = np.clip(illiq_raw, 0.01, 0.99)

    # True latent credit + illiquidity spread over NSS risk-free benchmark
    rf_rate = curve.zero_rate(years_to_maturity) + rng.normal(0.0, 0.0005, size=n_samples)
    credit_spread = (
        0.0015 * np.exp(0.46 * rating_num)
        + sector_spread_adj
        + 0.0004 * np.sqrt(years_to_maturity) * rating_num
    )
    illiquidity_premium = (
        0.0018 * (illiquidity_score ** 1.6)
        + 0.000045 * days_since_last_trade
        + 0.0022 * is_callable
        + 0.0006 * (covenant_complexity - 1)
    )
    if stress_regime:
        credit_spread *= 1.30
        illiquidity_premium *= 1.50

    true_spread = credit_spread + illiquidity_premium
    true_ytm = rf_rate + true_spread

    # Compute true clean/dirty prices & heteroscedastic market observation noise
    clean_true = np.zeros(n_samples)
    dirty_true = np.zeros(n_samples)
    mod_dur = np.zeros(n_samples)
    clean_obs = np.zeros(n_samples)

    # Observation noise (bps of yield) grows sharply with illiquidity & staleness
    yield_noise_std = (
        0.0003
        + 0.0038 * (illiquidity_score ** 1.8)
        + 0.00003 * days_since_last_trade
        + 0.00035 * np.maximum(0.0, rating_num - 4.0)
    )
    obs_ytm = true_ytm + rng.normal(0.0, yield_noise_std, size=n_samples)

    for i in range(n_samples):
        c_t, d_t, md = compute_exact_dcf_price(
            face_value=100.0,
            coupon_rate=float(coupon_rate[i]),
            years_to_maturity=float(years_to_maturity[i]),
            freq=int(freq[i]),
            ytm=float(true_ytm[i]),
            day_count=str(day_counts[i]),
            accrued_fraction=float(accrued_fraction[i]),
        )
        c_o, _, _ = compute_exact_dcf_price(
            face_value=100.0,
            coupon_rate=float(coupon_rate[i]),
            years_to_maturity=float(years_to_maturity[i]),
            freq=int(freq[i]),
            ytm=float(obs_ytm[i]),
            day_count=str(day_counts[i]),
            accrued_fraction=float(accrued_fraction[i]),
        )
        clean_true[i] = c_t
        dirty_true[i] = d_t
        mod_dur[i] = md
        clean_obs[i] = c_o

    liquidity_bucket = pd.cut(
        illiquidity_score,
        bins=[0.0, 0.35, 0.65, 1.0],
        labels=["Liquid", "Semi-Liquid", "Deeply_Illiquid"],
        include_lowest=True,
    ).astype(str)

    return pd.DataFrame(
        {
            "instrument_id": [f"BOND_{i:05d}" for i in range(n_samples)],
            "rating": ratings,
            "rating_num": rating_num,
            "sector": sectors,
            "day_count": day_counts,
            "years_to_maturity": years_to_maturity,
            "coupon_rate": coupon_rate,
            "freq": freq,
            "accrued_fraction": accrued_fraction,
            "issue_size_mm": np.round(issue_size_mm, 2),
            "days_since_last_trade": np.round(days_since_last_trade, 2),
            "dealer_quotes": dealer_quotes,
            "bid_ask_bps": np.round(bid_ask_bps, 2),
            "is_callable": is_callable,
            "covenant_complexity": covenant_complexity,
            "illiquidity_score": np.round(illiquidity_score, 4),
            "liquidity_bucket": liquidity_bucket,
            "rf_rate": rf_rate,
            "mod_duration": mod_dur,
            "true_spread": true_spread,
            "obs_spread": obs_ytm - rf_rate,
            "clean_price_true": clean_true,
            "dirty_price_true": dirty_true,
            "clean_price_obs": clean_obs,
        }
    )