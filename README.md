# Financial News Sentiment — Stock Direction Prediction

Uses FinBERT to score financial headlines (AAPL, TSLA) from NewsAPI, engineers sentiment features, and compares Logistic Regression, Random Forest, and XGBoost to predict whether the stock goes up or down the next day.

## How to Run

1. `pip install -r requirements.txt`
2. Set your NewsAPI key: `export NEWSAPI_KEY="your_key_here"`
3. Open `financial_news_sentiment.ipynb` in Jupyter and run all cells

> A valid NewsAPI key is required. The notebook does not use synthetic sample data.

## Key Finding

> **Best model: XGBoost (F1 = 0.667, Accuracy = 57%)** — the t-test showed a statistically significant difference in sentiment before UP vs DOWN days (p = 0.026), suggesting headline sentiment carries some signal. However, with only 7 test rows, the results are noisy and may not generalize. `sentiment_momentum` and `net_sentiment` were the top features. The pipeline scored **98 real headlines** across **27 trading days** with FinBERT.

## Built With

pandas, numpy, matplotlib, seaborn, scikit-learn, XGBoost, FinBERT (transformers), yfinance, NewsAPI
