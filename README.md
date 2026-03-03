# S&P 500 Unsupervised Machine Learning — Stock Clustering & Factor Analysis

## Overview

This project applies **unsupervised machine learning** to the S&P 500 universe to discover natural groupings among stocks based on technical and fundamental features. By clustering stocks using monthly data, we can identify stocks with similar risk/return profiles — useful for portfolio construction, pair trading, and sector rotation strategies.

---

## Project Pipeline

```
S&P 500 Tickers
      ↓
Download 10-Year OHLCV Data (yfinance)
      ↓
Compute Technical Features (GKV, RSI, BBands, ATR, MACD, Dollar Volume)
      ↓
Resample to Monthly & Filter Top 150 Liquid Stocks
      ↓
Compute Multi-Horizon Returns
      ↓
Fama-French 5-Factor Rolling Regression
      ↓
Unsupervised ML (Clustering)
      ↓
Portfolio Construction
```

---

## Data Sources

| Source | Data |
|--------|------|
| [Wikipedia](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies) | S&P 500 constituent ticker list |
| [Yahoo Finance (yfinance)](https://github.com/ranaroussi/yfinance) | 10 years of daily OHLCV price data |
| [Kenneth French's Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | Fama-French 5-Factor monthly returns |

---

## Features Computed

### 1. Garman-Klass Volatility (GKV)

A more efficient estimator of daily volatility than close-to-close volatility, using all four price points (Open, High, Low, Close):

$$
\sigma^2_{GK} = \frac{1}{2}\left(\ln\frac{H}{L}\right)^2 - (2\ln 2 - 1)\left(\ln\frac{C}{O}\right)^2
$$

Where:
- $H$ = High price
- $L$ = Low price
- $C$ = Close price
- $O$ = Open price

It captures intraday price range and overnight gaps, making it superior to simple return-based volatility.

---

### 2. Relative Strength Index (RSI)

RSI measures the speed and magnitude of recent price changes to evaluate **overbought or oversold** conditions. It ranges from 0 to 100.

$$
RSI = 100 - \frac{100}{1 + RS}
$$

Where:

$$
RS = \frac{\text{Average Gain over } n \text{ periods}}{\text{Average Loss over } n \text{ periods}}
$$

- Period used: **20 days**
- RSI > 70 → typically overbought
- RSI < 30 → typically oversold

---

### 3. Bollinger Bands (BBands)

Bollinger Bands define a volatility envelope around a simple moving average (SMA):

$$
\text{Upper Band} = SMA_n + k \cdot \sigma_n
$$
$$
\text{Middle Band} = SMA_n
$$
$$
\text{Lower Band} = SMA_n - k \cdot \sigma_n
$$

Where:
- $n$ = 20-period window
- $k$ = 2 (standard deviations)
- $\sigma_n$ = rolling standard deviation of log(1 + Close)

Applied on log-transformed prices (`log1p`) to normalize scale across stocks.

---

### 4. Average True Range (ATR)

ATR measures **market volatility** by decomposing the typical daily range:

$$
TR = \max\left(H - L,\ |H - C_{prev}|,\ |L - C_{prev}|\right)
$$

$$
ATR_n = \frac{1}{n} \sum_{i=1}^{n} TR_i
$$

- Period used: **14 days**
- Normalized per stock: $(ATR - \mu_{ATR}) / \sigma_{ATR}$
- Higher ATR → higher volatility / wider price swings

---

### 5. MACD (Moving Average Convergence Divergence)

MACD captures **trend momentum** by comparing two exponential moving averages:

$$
MACD = EMA_{12} - EMA_{26}
$$

$$
\text{Signal Line} = EMA_9(\text{MACD})
$$

$$
\text{Histogram} = MACD - \text{Signal Line}
$$

- Period used: **20-day** fast EMA
- Normalized per stock: $(MACD - \mu) / \sigma$
- Positive MACD → bullish momentum; Negative → bearish

---

### 6. Dollar Volume

A liquidity measure representing the monetary value of shares traded:

$$
\text{Dollar Volume} = \frac{Close \times Volume}{10^6} \quad \text{(in millions)}
$$

Used to rank stocks by liquidity and filter the **top 150 most liquid** stocks each month.

---

## Monthly Return Features

Multi-horizon **compounded monthly returns** are computed to capture momentum across different lookback windows:

$$
r_{\text{lag}} = \left(\frac{P_t}{P_{t - \text{lag}}} \right)^{1/\text{lag}} - 1
$$

Computed for lags: **1, 2, 3, 6, 9, 12 months**

Outliers are clipped at the 0.5th and 99.5th percentile before compounding to reduce the effect of extreme price moves.

---

## Fama-French 5-Factor Model

The **Fama-French 5-Factor Model** extends the classic 3-factor model by adding profitability and investment factors:

$$
R_i - R_f = \alpha + \beta_1 (R_m - R_f) + \beta_2 SMB + \beta_3 HML + \beta_4 RMW + \beta_5 CMA + \epsilon
$$

| Factor | Description |
|--------|-------------|
| $R_m - R_f$ | Market excess return (Market Risk Premium) |
| $SMB$ | Small Minus Big — size factor |
| $HML$ | High Minus Low — value factor (book-to-market) |
| $RMW$ | Robust Minus Weak — profitability factor |
| $CMA$ | Conservative Minus Aggressive — investment factor |

A **5-year rolling OLS regression** is run for each stock monthly to estimate time-varying factor exposures (betas), which are used as features for clustering.

---

## Liquidity Filter

Each month, stocks are ranked by their **5-year rolling average dollar volume**:

$$
\overline{DV}_{t} = \frac{1}{60} \sum_{i=t-59}^{t} DV_i
$$

Only the **top 150 stocks** by this rank are retained each month, ensuring we focus on the most tradable universe.

---

## Requirements

Install all dependencies via:

```bash
pip install -r requirements.txt
```

Key libraries:
- `yfinance` — market data
- `pandas`, `numpy` — data manipulation
- `statsmodels` — rolling OLS regressions
- `pandas_ta` — technical indicators (requires Python ≥ 3.12)
- `scikit-learn` — unsupervised ML (KMeans, PCA, etc.)
- `matplotlib`, `plotly` — visualization

---

## Notes

- `pandas_datareader` is **incompatible with Python 3.13**. Fama-French data is fetched directly from Kenneth French's website instead.
- `pd.read_html()` requires wrapping HTML strings in `StringIO` in pandas 2.0+.
- Virtual environments (`quant-env/`, `quant-env-3.13/`) and generated files (`sp500.xlsx`) are excluded via `.gitignore`.
