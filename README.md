# News & Social-Media Sentiment for Stock Prediction · Apple (AAPL)

Master's thesis project · M.Sc. Data Science · IU International University of Applied Sciences (November 2026)

> *Original title (German):* Analyse des Einflusses von News- und Social-Media-Sentiment auf Finanzmarktbewegungen mithilfe von Machine Learning: Eine empirische Untersuchung am Beispiel der Apple-Aktie (AAPL)

This project tests whether sentiment from a financial social network (StockTwits) and from the financial press helps to predict the movements of Apple stock over six forecast horizons, from 1 to 20 trading days. The full analysis is one reproducible Jupyter notebook, structured along the six phases of **CRISP-DM**.

![AAPL close price](figures/01_aapl_close_price.png)

## Research question

> To what extent does sentiment analysis of financial media and social networks improve the prediction of Apple (AAPL) stock movements over six time horizons?

Two tasks were evaluated for each horizon (1, 3, 5, 7, 10 and 20 trading days):

- **Regression:** how strongly will the price move? Target: return in % after *d* days.
- **Classification:** will the price go up? Target: 1 if the return is positive, otherwise 0.

## Key results

| Task | Best model | Best horizon | Result | Success criterion |
|---|---|---|---|---|
| Classification | Random Forest | T+3 | **Accuracy 64.1 %** (50 of 78 test days) vs. 50.0 % for the baseline, i.e. **+14.1 percentage points** | Met |
| Regression | Random Forest | T+20 | R² = 0.042 (≈ 4 % of the price variation explained) | Met, but weak |

- XGBoost finds a similar signal at the same horizon (+10.3 points at T+3), which supports the robustness of the result.
- The most important indicators are the **7-day sentiment trend** and the **volume-weighted sentiment**: changes and intensity of sentiment matter more than its level.
- **Conclusion:** sentiment data contain a weak but real predictive signal for Apple, strongest around 3 trading days. This is consistent with public information being priced in gradually rather than instantly.

![Model comparison over the six horizons](figures/03_model_comparison_horizons.png)

<details>
<summary>Full comparison of the 48 models (mean and best value per model)</summary>

**Regression (R²)**

| Model | Mean R² | Best R² |
|---|---|---|
| Baseline (mean) | −0.02 | – |
| Linear regression | −0.11 | 0.000 |
| **Random Forest** | **−0.01** | **0.042 (T+20)** |
| XGBoost | −0.06 | 0.061 (T+20) |

**Classification (accuracy gain vs. baseline, in percentage points)**

| Model | Mean gain | Best gain |
|---|---|---|
| Baseline (most frequent direction) | 0.00 | – |
| Logistic regression | −1.27 | +3.89 |
| **Random Forest** | **+1.91** | **+14.10 (T+3)** |
| XGBoost | +0.56 | +10.26 (T+3) |

</details>

## Data

| Source | Content | Volume |
|---|---|---|
| [StockTwits sentiment data (Kaggle)](https://www.kaggle.com/datasets/bayillageda/stocktwits-sentiment-data) | Messages mentioning `$AAPL`, labelled by users as Bullish (+1), Neutral (0) or Bearish (−1) | 66,597 messages |
| [Apple financial news (Kaggle)](https://www.kaggle.com/datasets/frankossai/apple-stock-aapl-historical-financial-news-data) | News articles with sentiment polarity and positive / negative / neutral shares | 9,708 articles |
| Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance) | Daily prices (open, high, low, close, volume) | 497 trading days |

Period: March 2020 to March 2022. After an inner join on the date (days without sentiment are not filled with zeros), **410 trading days** remain. The data is downloaded by the notebook and is not stored in this repository.

![Sentiment time series](figures/02_sentiment_time_series.png)

## Method (CRISP-DM)

1. **Business understanding:** research question and success criteria, fixed *before* running the analysis. Models are judged by their lead over a baseline without sentiment, not by absolute accuracy.
2. **Data understanding:** collection of the three sources, daily aggregation, merge by date, exploratory analysis.
3. **Data preparation:**
   - 4 base features per trading day (social sentiment, number of posts, news polarity, number of articles) expanded into **21 indicators** (lags, trends, volume-weighted sentiment …)
   - all indicators shifted by one day (T−1) to avoid **look-ahead bias**
   - automatic feature selection per horizon: relevance with **Spearman** correlation, redundancy with the **VIF** → 6 to 8 indicators per horizon
4. **Modeling:** 2 tasks × 6 horizons × 4 models (baseline, linear / logistic regression, Random Forest, XGBoost) = **48 models**, chronological 80/20 train-test split without shuffling.
5. **Evaluation:** comparison against the baseline, automatic selection of the best model by its mean performance over all horizons, confusion matrix and feature importance.
6. **Deployment:** documentation of the findings. This is a scientific study, not investment advice.

| Confusion matrix · Random Forest, T+3 | Feature importance · Random Forest |
|---|---|
| ![Confusion matrix](figures/04_confusion_matrix_rf_t3.png) | ![Feature importance](figures/05_feature_importance_rf.png) |

## Limitations

- One stock and a two-year period that includes the COVID-19 market phase.
- A single chronological split with about 78 test days per horizon; a walk-forward validation would make the results more robust.
- No transaction costs or backtest: the result is a statistical signal, not a trading strategy.

## Repository structure

```
aapl-sentiment-stock-prediction/
├── notebooks/
│   └── masterarbeit_sentiment_aapl.ipynb   # complete analysis (CRISP-DM), with outputs
├── figures/                                # key charts used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

The notebook comments are written in German, as the thesis was submitted in German.

## How to run

```bash
git clone https://github.com/<RodrigueFomena>/aapl-sentiment-stock-prediction.git
cd aapl-sentiment-stock-prediction
pip install -r requirements.txt
jupyter notebook notebooks/masterarbeit_sentiment_aapl.ipynb
```

The Kaggle datasets are downloaded with [`kagglehub`](https://github.com/Kaggle/kagglehub). Depending on your setup, Kaggle API credentials may be required.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · statsmodels (VIF) · yfinance · kagglehub · Matplotlib · seaborn · Jupyter

## Author

**Rodrigue Ndountio Fomena** · M.Sc. Data Science · M.Sc. Geosciences
[LinkedIn](https://www.linkedin.com/in/rodrigue-ndountio-fomena-26895428/)
