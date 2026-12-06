Submission Header: Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: Jerral Rufus L
Institution & Roll Identifier: Vellore Institute of Technology (VIT Chennai) | 23BCE1549
GitHub Repository Link: https://github.com/JerralRufus/Illiquid-Asset-Valuation.git
Target Commit Hash: 7ec93d71890920544ea0ff4a55df1ddf5aa13c8c

## 1. Problem Definition
Actively traded corporate bonds provide continuous price discovery, whereas illiquid fixed-income instruments suffer from stale trade prints (weeks or months old), wide dealer bid-ask spreads, bespoke covenants, and heteroscedastic observation noise. Pure black-box price regression violates fundamental fixed-income invariants—such as inverse price-yield monotonicity and positive price floors—and fails to quantify valuation uncertainty when market liquidity dries up. The objective is to engineer an inference engine that produces arbitrage-consistent point valuations alongside mathematically calibrated, distribution-free confidence intervals (`90%` and `95%`) whose width adapts dynamically to instrument illiquidity.

## 2. Solution Approach with Usecase
**Use Case:** Automated daily mark-to-model valuation and risk-limit haircut calculation for institutional fixed-income desks holding thinly traded corporate debentures, infrastructure bonds, and NBFC credit.

**Step-by-Step Execution Flow:**
1. Ingest bond static terms (coupon, maturity, frequency, day-count convention, callability, rating, issue size) and live microstructure signals (days since last trade, bid-ask width, dealer quote count).
2. Extract the maturity-matched benchmark risk-free rate $r_{\text{rf},i}$ from a continuous Nelson-Siegel-Svensson (NSS) yield curve.
3. Predict the latent credit and illiquidity spread $\hat{s}_i$ via an inverse-illiquidity weighted `Ridge + LightGBM` ensemble.
4. Estimate instrument-specific uncertainty $\hat{\sigma}(x_i)$ and apply split-conformal quantiles $\hat{q}_{1-\alpha}$ to obtain spread bounds $[s_L, s_U]$.
5. Pass point and interval yields through an exact Discounted Cash-Flow (DCF) pricer to output clean/dirty prices, modified duration, and calibrated price intervals $[L_{90}, U_{90}]$ and $[L_{95}, U_{95}]$.

**Key Decision Trade-Off:** Predicting spreads ($\hat{s}_i$) rather than raw prices—and converting back via deterministic DCF—sacrifices minor end-to-end flexibility in exchange for guaranteed mathematical adherence to cash-flow discounting, day-count conventions, and negative price-yield convexity.

## 3. User Interface Design
Exposed as a deterministic CLI and containerized microservice (`pytest -v && python -m src.pipeline`), emitting structured JSON telemetry (`artifacts/benchmark_summary.json`) for automated grading/monitoring and tabular valuation sheets (`artifacts/valuation_predictions.csv`) containing per-instrument spreads, clean/dirty prices, duration, uncertainty scales (bps), and `90%`/`95%` confidence bounds.

## 4. System Architecture & Technical Approach
* **Mathematical Formulation:** Given cash flows $\{CF_k\}_{k=1}^m$ at day-count adjusted times $t_k$, dirty price is $P(\hat{y}_i) = \sum_{k=1}^m CF_k (1 + \hat{y}_i/f)^{-f t_k}$ where $\hat{y}_i = r_{\text{rf}}(t_m) + \hat{s}_i$. Uncertainty intervals use Normalized Split-Conformal Prediction with nonconformity score $R_i = |s_i - \hat{s}_i| / \hat{\sigma}(x_i)$, guaranteeing marginal coverage $\mathbb{P}(Y_{n+1} \in \hat{C}(X_{n+1})) \ge 1 - \alpha$ under exchangeability. Because $P(\cdot)$ is strictly decreasing in $y$, mapping $[s_L, s_U]$ to $[P(r_{\text{rf}}+s_U), P(r_{\text{rf}}+s_L)]$ preserves exact coverage in price space.
* **Data Structures & Stack:** Vectorized `NumPy` arrays and typed dataclasses power the NSS/DCF engine; `scikit-learn` `ColumnTransformer` pipelines ensure leak-free scaling/encoding; `LightGBM` + `Ridge` capture nonlinear microstructure interactions while retaining linear tail extrapolation.

## 5. Invariants, Concurrency & Edge Conditions
Five automated `pytest` invariants enforce: (1) strict price-yield monotonicity ($\partial P/\partial y < 0$); (2) strict positivity and interval nesting ($0 < L_{95} \le L_{90} \le \hat{P} \le U_{90} \le U_{95}$); (3) monotone interval widening as staleness/illiquidity increases; (4) finite-sample empirical coverage bounds; and (5) zero `NaN`/`Inf` resilience across zero-coupon bonds, negative risk-free rates, 1-day-to-maturity bonds, unseen sectors, and distressed `CCC` instruments with zero dealer quotes.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on `3,000` simulated instruments (`1,600` train, `700` calibration, `700` out-of-sample test) plus `400` stress-regime bonds (`LOKY_MAX_CPU_COUNT=4`, Python 3.13):
* **Latency & Throughput:** Total pipeline runtime `0.632s` (`0.276s` train/calibrate); inference latency `0.1455 ms/instrument` (`6,871.1 instruments/sec`).
* **Out-of-Sample Accuracy & Calibration:** Point `MAE = 1.2085`, `RMSE = 1.8816`. Overall `90%` `PICP = 0.9086` (`MPIW = 5.1907`, `Winkler = 6.4068`); `95%` `PICP = 0.9400` (`MPIW = 6.0766`).
* **Conditional Calibration by Liquidity Bucket (`90%` Nominal):**
  * `Liquid` (`n=202`): `PICP = 0.9059`, `MPIW = 2.4089`, `MAE = 0.5794`
  * `Semi-Liquid` (`n=327`): `PICP = 0.9144`, `MPIW = 4.6233`, `MAE = 1.1075`
  * `Deeply_Illiquid` (`n=171`): `PICP = 0.9006`, `MPIW = 9.5617`, `MAE = 2.1449`

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-Off:** Training sample weights down-weight noisy illiquid prints (`1 / (0.25 + illiq^2)`) to prevent heteroscedastic variance from corrupting the conditional mean, delegating tail variance capture to the conformal scale model.
* **10x Scale Bottleneck & Remediation:** At `10x+` batch sizes (`>100,000` bonds), the Python per-instrument cash-flow loop in `predict_prices` becomes CPU-bound. Remediation: pad cash-flow schedules into a dense `(N, max_periods)` NumPy/Numba matrix for single-pass vectorized discounting and cache NSS curve evaluations across shared maturity buckets.

## 8. AI Assistance Audit Log
* **Utilities Used:** Gemini (architecture planning, code scaffolding, invariant test design).
* **Diagnosed AI Bug & Technical Fix:** In the initial calibration draft, the AI assistant fit the heteroscedastic scale regressor (`LGBMRegressor` predicting $\log |s_i - \hat{s}_i|$) directly in-sample on the calibration split before computing nonconformity scores $R_i = |r_i| / \hat{\sigma}(x_i)$. In-sample overfitting compressed the denominator $\hat{\sigma}(x_i)$ on calibration points, inflating $\hat{q}_{0.90}$ inadequately and causing empirical test coverage to drop to `79.33%` (well below the `90%` target). Diagnosed the exchangeability violation and replaced in-sample residual scaling with **5-fold out-of-fold cross-validated scale estimation** on `df_cal`, restoring empirical `90%` test coverage to `90.86%`.