# Yubi Engineering Challenge – Problem Statement 2
## Illiquid Asset Valuation & Uncertainty Calibration

A hybrid financial valuation system that predicts prices of illiquid fixed-income instruments using Machine Learning and Discounted Cash Flow (DCF) pricing.

The system combines NSS yield curve modeling, Ridge Regression, LightGBM, and Normalized Split-Conformal Prediction to generate asset valuations with calibrated **90% and 95% prediction intervals**.

## Features

- Nelson-Siegel-Svensson (NSS) benchmark yield curve modeling.
- Credit and illiquidity spread prediction using Ridge Regression and LightGBM.
- DCF-based bond pricing.
- Support for Zero-Coupon and Bullet bonds.
- Support for ACT/365, 30/360, and ACT/ACT day-count conventions.
- 90% and 95% conformal prediction intervals.
- Automated financial and statistical invariant testing.
- Performance benchmarking across different liquidity regimes.
- Docker support for reproducible execution.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- LightGBM
- Pytest
- Docker

## Project Structure

```text
yubi-challenge-ps2/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── artifacts/
│   ├── benchmark_summary.json
│   └── valuation_predictions.csv
├── src/
│   ├── __init__.py
│   ├── market_sim.py
│   ├── pricing_engine.py
│   ├── calibration.py
│   └── pipeline.py
└── tests/
    ├── __init__.py
    └── test_invariants.py
```

## Architecture & Workflow

The project follows a five-stage workflow:

1. **Market Simulation:** Generate market data, NSS yield curves, and instrument-level liquidity features.
2. **Spread Prediction:** Predict credit and illiquidity spreads using Ridge Regression and LightGBM.
3. **DCF Pricing:** Calculate instrument prices using predicted yields and contractual cash flows.
4. **Uncertainty Calibration:** Generate 90% and 95% prediction intervals using Normalized Split-Conformal Prediction.
5. **Validation & Export:** Run automated tests, evaluate model performance, and export valuation results.

## Installation

### Prerequisites

- Python 3.10+
- pip
- Git
- Docker (optional)

### 1. Clone the Repository

```bash
git clone https://github.com/JerralRufus/Illiquid-Asset-Valuation.git
cd yubi-challenge-ps2
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Execution

### Quick Start – One Command

Run the complete solution:

```bash
make all
```

This executes the automated tests and end-to-end valuation pipeline.

### Alternative: Manual Execution

Run the tests:

```bash
pytest -v
```

Run the valuation pipeline:

```bash
python -m src.pipeline
```

### Docker Execution

Build the Docker image:

```bash
docker build -t yubi-ps2 .
```

Run the container:

```bash
docker run --rm yubi-ps2
```

## Benchmark Results

The model was evaluated on 700 out-of-sample test instruments across three liquidity categories.

| Liquidity Regime | Count | 90% Coverage | Mean Width | MAE | Winkler Score |
|---|---:|---:|---:|---:|---:|
| Liquid | 202 | 90.59% | 2.4089 | 0.5794 | 3.2446 |
| Semi-Liquid | 327 | 91.44% | 4.6233 | 1.1075 | 5.5993 |
| Deeply Illiquid | 171 | 90.06% | 9.5617 | 2.1449 | 11.6865 |
| **Overall** | **700** | **90.86%** | **5.1907** | **1.2085** | **6.4068** |

### Execution Performance

| Metric | Result |
|---|---:|
| End-to-End Pipeline Runtime | 0.632 seconds |
| Training + Calibration | 0.276 seconds |
| Inference Latency | 0.1455 ms/instrument |
| Inference Throughput | 6,871.1 instruments/second |

*Benchmark results are based on the supplied project evaluation figures.*

## Generated Artifacts

After successful execution, the following files are generated in the `artifacts/` directory:

- **benchmark_summary.json:** Contains evaluation metrics, coverage results, and performance statistics.
- **valuation_predictions.csv:** Contains instrument-level valuation predictions and associated confidence intervals.

## Testing & Validation

The automated test suite (`tests/test_invariants.py`) verifies:

- Bond price decreases when yield increases.
- Predicted prices remain positive.
- 90% and 95% prediction intervals maintain correct nesting.
- Uncertainty intervals widen with increasing illiquidity.
- Empirical prediction interval coverage is evaluated.
- Numerical stability is maintained under edge cases.

## Conclusion

This project combines financial modeling and machine learning to estimate illiquid fixed-income asset prices and quantify valuation uncertainty.

By integrating NSS yield curves, hybrid spread prediction, exact DCF pricing, and conformal calibration, the system provides instrument-level valuations with uncertainty estimates while maintaining financial correctness and computational efficiency.

---

**Yubi Engineering Challenge – Problem Statement 2**