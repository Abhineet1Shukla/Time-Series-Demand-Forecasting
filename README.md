# 🏍️ Time Series Demand Forecasting — Motorcycle Sales

A complete end-to-end time series forecasting project using **SARIMA** and **Holt-Winters Exponential Smoothing** to predict monthly motorcycle demand. The project follows a rigorous analytical workflow — from raw sales data through stationarity testing, model selection via grid search, diagnostics, and a 12-month forward forecast.

---

## 📌 Project Objective

Use historical motorcycle order data (January 2003 – May 2005) to:
- Identify the statistical structure of the demand series (trend, seasonality, stationarity)
- Select the best-fit time series model using AIC-based comparison
- Generate a 12-month demand forecast (June 2005 – May 2006)
- Compare SARIMA and Holt-Winters model performance

---

## 📁 Dataset

| Attribute | Detail |
|-----------|--------|
| **Source file** | `sales_data_sample_utf8.csv` |
| **Total records** | 2,823 rows × 25 columns |
| **Product lines** | Motorcycles, Classic Cars, Trucks and Buses, Vintage Cars, Planes, Ships, Trains |
| **Focus** | Motorcycle `QUANTITYORDERED` |
| **Time granularity** | Weekly → resampled to Monthly |
| **Final time series** | 28 monthly observations |

**Key columns used:**

| Column | Description |
|--------|-------------|
| `ORDERDATE` | Order timestamp (converted to datetime) |
| `PRODUCTLINE` | Product category filter — `Motorcycles` |
| `QUANTITYORDERED` | Units ordered per transaction |

> No missing values in the key analytical columns. `ADDRESSLINE2`, `STATE`, and `TERRITORY` contained partial nulls but were not used in the analysis.

---

## 🔁 Project Workflow

```
Raw CSV Data (2,823 rows)
        │
        ▼
 Part 1 — Data Preparation
 Filter Motorcycles → Aggregate Weekly → Resample Monthly
        │
        ▼
 Part 2 — Seasonal Decomposition
 Observed │ Trend │ Seasonal │ Remainder
        │
        ▼
 Part 3 — Statistical Analysis
 Rolling Mean (SMA) │ Rolling Std Dev
        │
        ▼
 Part 4 — ARIMA Model Identification
 ADF Stationarity Test → ACF/PACF → Compare MA/AR/ARMA/ARIMA by AIC
        │
        ▼
 Part 5 — SARIMA Grid Search
 144 combinations evaluated → Best by AIC
        │
        ▼
 Part 6 — SARIMA Forecast
 12-month forward forecast + model diagnostics
        │
        ▼
 Part 7 — Holt-Winters Forecast
 Additive trend + Additive seasonality → RMSE comparison
```

---

## 📊 Part 1 — Data Preparation

```python
# Filter motorcycles, aggregate weekly, resample monthly
sales_clean['motorcycles_QUANTITYORDERED'] = sales_clean.loc[
    sales_clean['PRODUCTLINE'] == 'Motorcycles', 'QUANTITYORDERED'
]
month_ordered = time_series['motorcyle_total_qty_ordered'].resample('ME').sum()
```

The raw transaction data was:
1. Filtered to the `Motorcycles` product line
2. Grouped by week/month/year and aggregated by total quantity ordered
3. Resampled to a monthly frequency → **28 clean monthly observations**

![Monthly Demand](01_monthly_demand.png)

> The series shows a clear **upward trend** with a pronounced **October–November demand spike** repeating annually — confirming the need for a model that handles both trend and seasonality.

---

## 📉 Part 2 — Seasonal Decomposition

Classical decomposition (`statsmodels.tsa.seasonal_decompose`) was applied to break the series into four components:

![Seasonal Decomposition](02_seasonal_decomposition.png)

| Component | Observation |
|-----------|-------------|
| **Observed** | High volatility with recurring annual peaks |
| **Trend** | Upward direction — demand growing over the period |
| **Seasonal** | Strong repeating annual pattern, peaking Oct–Nov each year |
| **Remainder** | Irregular residual noise — no systematic pattern |

---

## 📐 Part 3 — Statistical Analysis

A 12-month rolling window was applied to compute the Simple Moving Average (SMA) and Rolling Standard Deviation:

![Rolling Stats](03_rolling_stats.png)

| Indicator | Observation |
|-----------|-------------|
| **SMA (upward slope)** | Confirms a positive demand trend over the period |
| **Rolling Std Dev (high & stable)** | Demand is volatile but variance is not exploding — consistent with seasonal spikes rather than structural instability |

---

## 🔬 Part 4 — ARIMA Model Identification

### Stationarity Test — Augmented Dickey-Fuller (ADF)

| Metric | Value |
|--------|-------|
| ADF Statistic | -5.2885 |
| p-value | **0.0000058** |
| Critical value (5%) | -2.972 |
| Conclusion | **Stationary** — Null hypothesis rejected (p < 0.05) |

> Since the series was already stationary, `d = 0` served as the baseline. For SARIMA modelling, `d = 1` was retained for improved long-range forecast stability.

### ACF & PACF Analysis

ACF and PACF plots were computed at 13 lags to identify the `q` and `p` orders:

![ACF Plot](04_acf.png)

![PACF Plot](05_pacf.png)

| Plot | Parameter | Decision |
|------|-----------|----------|
| PACF — cutoff at lag 1 | `p` | → `p = 1` |
| ACF — cutoff at lag 1 | `q` | → `q = 1` |

### Model Comparison by AIC

All four ARIMA family variants were fitted and ranked by AIC (lower = better fit):

![AIC Comparison](06_aic_comparison.png)

| Model | Order | AIC |
|-------|-------|-----|
| MA | (0, 0, 1) | 436.16 |
| AR | (1, 0, 0) | 430.88 |
| ARMA | (1, 0, 1) | 421.86 |
| **ARIMA** | **(1, 1, 1)** | **406.91** ✅ |

> **ARIMA(1,1,1)** selected as best non-seasonal model. However, model diagnostics revealed residual violations of normality during October–November peaks — confirming the need to switch to **SARIMA** to capture the recurring seasonal structure.

---

## 🔎 Part 5 — SARIMA Grid Search

A systematic grid search across **144 parameter combinations** was run to identify the optimal SARIMA order.

### Search Space

| Parameter set | Range | Combinations |
|---------------|-------|-------------|
| Non-seasonal `(p, d, q)` | p∈[0,2], d∈[0,1], q∈[0,2] | 18 |
| Seasonal `(P, D, Q)` | P∈[0,1], D∈[0,1], Q∈[0,1] | 8 |
| Seasonal period `m` | 12 (monthly) | Fixed |
| **Total** | | **144** |

```python
p = range(0, 3)
d = range(0, 2)
q = range(0, 3)
P = range(0, 2)
D = range(0, 2)
Q = range(0, 2)
m = 12

non_seasonal = list(itertools.product(p, d, q))   # 18 combinations
seasonal     = list(itertools.product(P, D, Q))    # 8 combinations
```

### Top 10 Combinations by AIC

| Rank | Order `(p,d,q)` | Seasonal `(P,D,Q,m)` | AIC |
|------|-----------------|----------------------|-----|
| 🥇 1 | (0, 1, 2) | (1, 1, 0, 12) | **221.62** |
| 2 | (2, 1, 1) | (1, 1, 0, 12) | 222.35 |
| 3 | (0, 1, 2) | (1, 1, 1, 12) | 222.56 |
| 4 | (1, 1, 1) | (1, 1, 0, 12) | 224.06 |
| 5 | (0, 1, 2) | (0, 1, 1, 12) | 224.24 |
| 6 | (2, 1, 1) | (1, 1, 1, 12) | 224.27 |
| 7 | (2, 1, 2) | (1, 1, 0, 12) | 224.43 |
| 8 | (0, 1, 1) | (1, 1, 0, 12) | 224.52 |
| 9 | (2, 1, 1) | (0, 1, 1, 12) | 225.36 |
| 10 | (2, 1, 0) | (1, 1, 0, 12) | 225.81 |

> **Best model: SARIMA(0,1,2)(1,1,0,12)** — AIC improved from 406.91 (ARIMA) to **221.62** (SARIMA), a reduction of 185 points confirming the seasonal component adds significant explanatory power.

---

## 📈 Part 6 — SARIMA Forecast

### Final Model

```python
best_model = sm.tsa.SARIMAX(
    month_ordered,
    order=(0, 1, 2),
    seasonal_order=(1, 1, 0, 12)
)
result = best_model.fit()
forecast = result.get_forecast(steps=12)
```

![SARIMA Forecast](07_sarima_forecast.png)

### Forecast Insights

| Period | Forecast |
|--------|----------|
| **Oct–Nov 2005** | Peak demand predicted — consistent with historical seasonal pattern |
| **Jan 2006** | Sharp demand trough following the peak |
| **Feb–May 2006** | Gradual recovery as demand rebuilds |

### Model Accuracy

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **sMAPE** | 65.68% | Moderate — driven by volatility in off-peak zero-demand months |
| **RMSE** | 292.98 units | Absolute error benchmark |
| Mean Actual Demand | 402.17 units/month | — |
| Mean Predicted Demand | 428.48 units/month | 6.5% overestimate bias |
| Max Actual Demand | 1,403 units | — |
| Max Predicted Demand | 1,342.86 units | **4.3% error at peak** ✅ |

> The model's most critical strength is its **4.3% peak error** — highly accurate during Oct–Nov when inventory decisions matter most.

---

## 🌡️ Part 7 — Holt-Winters Forecast

Since the data exhibits both trend and seasonality, **Holt-Winters Triple Exponential Smoothing** was applied with additive components.

```python
model = ExponentialSmoothing(
    month_ordered,
    trend='add',
    seasonal='add',
    seasonal_periods=12
)
result = model.fit()  # Parameters optimised via MLE
```

![Holt-Winters Forecast](08_holtwinters_forecast.png)

### Model Accuracy

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **RMSE** | 151.33 units | — |
| **RMSE %** | 37.63% | Moderate accuracy |
| Mean Actual Demand | 402.17 units/month | — |
| Mean Predicted Demand | 413.34 units/month | **2.78% bias** ✅ |
| Max Actual Demand | 1,403 units | — |
| Max Predicted Demand | 1,294.78 units | 7.7% error at peak |

---

## ⚖️ Model Comparison

![Model Comparison](09_model_comparison.png)

| Criterion | SARIMA (0,1,2)(1,1,0,12) | Holt-Winters (Additive) |
|-----------|--------------------------|-------------------------|
| **RMSE** | 292.98 | **151.33** ✅ |
| **RMSE %** | — | **37.63%** ✅ |
| **Peak demand error** | **4.3%** ✅ | 7.7% |
| **Mean demand bias** | 6.5% | **2.78%** ✅ |
| Handles seasonality | Yes | Yes |
| Handles trend | Yes | Yes |
| Parameter tuning | Grid search (144 combos) | Automatic (MLE) |
| Interpretability | Moderate | High |
| Best use case | Seasonal peak prediction | Overall demand planning |

> **Conclusion:** Holt-Winters outperforms SARIMA on overall RMSE (47% lower) and average demand bias — better suited for monthly procurement planning. SARIMA excels at peak-period accuracy (4.3% vs 7.7%) — more valuable for seasonal inventory build-up decisions. Both models complement each other for a complete planning strategy.

---

## 📦 Libraries Used

| Library | Purpose |
|---------|---------|
| `pandas` | Data manipulation and time series handling |
| `numpy` | Numerical operations |
| `statsmodels` | ARIMA, SARIMA, Holt-Winters, ADF test, ACF/PACF |
| `matplotlib` | Visualisation |
| `itertools` | Grid search parameter combinations |

---

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/your-username/demand-forecasting.git
cd demand-forecasting

# 2. Install dependencies
pip install pandas numpy statsmodels matplotlib

# 3. Place the dataset
# Put sales_data_sample_utf8.csv in the src/ folder

# 4. Open the notebook
jupyter notebook Demand_Forecasting.ipynb
```

> Update the file path in **Cell 4** to point to your local copy of `sales_data_sample_utf8.csv`.

---

## 📂 Repository Structure

```
demand-forecasting/
│
├── src/
│   └── sales_data_sample_utf8.csv
│
├── plots/
│   ├── 01_monthly_demand.png
│   ├── 02_seasonal_decomposition.png
│   ├── 03_rolling_stats.png
│   ├── 04_acf.png
│   ├── 05_pacf.png
│   ├── 06_aic_comparison.png
│   ├── 07_sarima_forecast.png
│   ├── 08_holtwinters_forecast.png
│   └── 09_model_comparison.png
│
├── Demand_Forecasting.ipynb
└── README.md
```

---

## 📈 Model Theory Reference

### ARIMA & SARIMA

| Parameter | Full Name | Description |
|-----------|-----------|-------------|
| `p` | Auto-Regression | Lagged observations used as predictors |
| `d` | Integration | Number of differencing passes |
| `q` | Moving Average | Lagged forecast errors in the model |
| `P` | Seasonal AR | Seasonal autoregressive order |
| `D` | Seasonal I | Seasonal differencing order |
| `Q` | Seasonal MA | Seasonal moving average order |
| `m` | Period | Steps per seasonal cycle (12 = monthly) |

#### Model Selection Workflow

```
Raw Time Series
      │
      ▼
  ADF Test ──── Stationary? ── No ──► Difference (↑ d) → Re-test
      │
     Yes
      │
      ▼
ACF/PACF → p (PACF cutoff) and q (ACF cutoff)
      │
      ▼
Fit & compare MA / AR / ARMA / ARIMA by AIC
      │
      ▼
Seasonal pattern? → SARIMA Grid Search (P, D, Q, m)
      │
      ▼
Best AIC → Diagnostics → Forecast
```

---

### Exponential Smoothing

| Model | Handles | Parameters |
|-------|---------|------------|
| SES | Level only | `α` |
| Holt's Linear | Level + Trend | `α`, `β` |
| **Holt-Winters** | Level + Trend + Seasonality | `α`, `β`, `γ` |

**Seasonality types:**

| Type | Use When |
|------|----------|
| **Additive** | Seasonal swings stay constant in magnitude — *used here* |
| **Multiplicative** | Seasonal swings grow proportionally with the level |

#### Choosing the Right Model

```
Trend present?
    │
   No  ──────────────────► Simple Exponential Smoothing (SES)
    │
   Yes → Seasonality present?
              │
             No  ─────────► Holt's Linear Method
              │
             Yes → Swings constant or growing?
                        │
                     Constant ──► Holt-Winters Additive   ◄── Used here
                        │
                     Growing  ──► Holt-Winters Multiplicative
```

### Evaluation Metrics

| Metric | Notes |
|--------|-------|
| **RMSE** | Penalises large errors; same unit as data — primary metric used here |
| **sMAPE** | Symmetric MAPE; scale-independent; used for SARIMA evaluation |
