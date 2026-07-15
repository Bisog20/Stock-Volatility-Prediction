# Stock Volatility Forecasting: GARCH(1,1) vs. XGBoost

A comparison of a classical econometric model (GARCH) against a machine learning model (XGBoost) for forecasting short-term stock market volatility, with SHAP explainability to interpret the ML model's predictions.

## Project Overview

Volatility forecasting is a core problem in quantitative finance, it underpins options pricing, risk management, and portfolio construction. For decades, GARCH-family models have been the industry standard. This project asks a simple question: **can a modern gradient-boosted model beat GARCH at its own game, and if so, by how much?**

- **Asset:** SPY (S&P 500 ETF)
- **Period:** 2015–2026 daily data
- **Target:** 5-day forward realized volatility (annualized)
- **Baseline model:** GARCH(1,1), rolling one-step-ahead forecasts
- **Challenger model:** XGBoost with engineered technical features
- **Explainability:** SHAP values on the XGBoost model

## Methodology

### 1. Data & Target Construction
Daily closing prices and volume were pulled via `yfinance`. Log returns were computed, and realized volatility was defined as the rolling 5-day standard deviation of log returns, annualized (× √252). The target variable is this realized volatility **shifted forward**, so the models predict future volatility rather than describe the past.

### 2. GARCH(1,1) Baseline
Fit using the `arch` package on log returns (scaled to percentage terms for numerical stability). Forecasts were generated on a rolling one-step-ahead basis, the model is refit at each point in the test window using all information available up to that day, mirroring how GARCH would realistically be deployed.

### 3. XGBoost Challenger
Trained on a feature set designed to capture the same information GARCH uses (recent volatility, return clustering) plus signals GARCH cannot use (volume dynamics, momentum):

- Lagged returns (1, 2, 5-day)
- Rolling volatility (5, 10, 20-day windows)
- Volume change and volume-to-moving-average ratio
- 10-day price momentum
- Absolute return (proxy for recent shock magnitude)

A time-based train/test split was used throughout, no shuffling, to avoid lookahead bias.

### 4. Evaluation
Both models were evaluated on the same held-out test period using RMSE and MAE against actual realized volatility.

## Results

| Model | RMSE | MAE |
|---|---|---|
| GARCH(1,1) | 0.1000 | 0.0606 |
| **XGBoost** | **0.0958** | **0.0556** |

XGBoost outperformed GARCH by **~4.2%** on RMSE and **~8.3%** on MAE.

The gap is real but modest, a reminder that GARCH remains a strong, well-understood baseline. XGBoost's edge came primarily from features GARCH structurally cannot access (volume and momentum), not from being a "better" model in the abstract.

![Volatility comparison](garch_vs_xgboost_comparison.png)

## Explainability

SHAP values were used to interpret which features drove the XGBoost model's predictions, ensuring the model was learning economically sensible relationships (e.g., recent volatility windows and volume spikes) rather than overfitting to noise.

![SHAP summary](shap_summary.png)

## Key Takeaways

- **Classical models are hard to beat on their home turf.** GARCH was purpose-built for volatility clustering, and it shows, the ML model needed carefully engineered features just to edge ahead.
- **Feature engineering matters more than model choice.** XGBoost's advantage came from access to volume and momentum signals, not raw algorithmic superiority.
- **Explainability isn't optional in finance.** SHAP made it possible to sanity-check that the model's gains were driven by defensible signals, not spurious correlations.

## Tech Stack

`Python` · `yfinance` · `arch` (GARCH) · `XGBoost` · `SHAP` · `pandas` · `scikit-learn` · `matplotlib` / `seaborn`

## Repository Structure

```
├── volatility_forecasting_pipeline.py   # Full pipeline: data → GARCH → XGBoost → SHAP
├── model_comparison_results.csv         # RMSE / MAE results
├── realized_volatility.png              # EDA plot
├── garch_vs_xgboost_comparison.png       # Forecast comparison
├── shap_summary.png                     # Feature importance
└── README.md
```

## Author

Ifeoluwa — Data Analyst & Data Scientist | [LinkedIn] · [Upwork]
