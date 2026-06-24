# Financial News Sentiment — Stock Direction Prediction

Can FinBERT sentiment scores predict whether a stock goes up or down the next day? Scored 97 real headlines (AAPL + TSLA), engineered 6 sentiment features, and compared Logistic Regression, Random Forest, and XGBoost.

## TL;DR

XGBoost was the best model (F1 = 0.667, Accuracy = 57%). The t-test showed a statistically significant difference in sentiment before UP vs DOWN days (p = 0.026). `sentiment_momentum` (recent change in net sentiment) was the strongest predictor — the trend in news tone matters more than a single day's score. Results are noisy: only 35 trading days and 7 test rows.

## How to Run

```bash
# Set your NewsAPI key (free tier)
export NEWSAPI_KEY="your_key_here"

# Install dependencies
pip install -r requirements.txt

# Open the notebook and run all cells
jupyter notebook financial_news_sentiment.ipynb
```

> A valid NewsAPI key is required. The notebook does not use synthetic sample data.

## Key Findings

- **Sentiment predicts direction — modestly.** XGBoost beats the 50% baseline. T-test confirms signal (p = 0.026).
- **Momentum > raw score.** `sentiment_momentum` (change vs 3-day average) was the top feature — shifts in tone matter more than absolute levels.
- **Headline volume adds little.** `headline_count` was the weakest feature. Content quality dominates quantity.
- **Small data = fragile results.** 35 rows, 7 test rows. Swapping one prediction changes the winner.

## Charts

- **Net sentiment distribution** — daily scores show a mix of positive, negative, and neutral days
- **Sentiment vs price overlay** — how headline tone tracks stock price (AAPL example)
- **Confusion matrix** — XGBoost's prediction breakdown (3/4 UP correct, 1/3 DOWN correct)
- **Feature importance** — sentiment_momentum and net_sentiment dominate

## Statistical Test

Two-sample t-test comparing net sentiment before UP days (mean = 0.18) vs DOWN days (mean = −0.04): p = 0.026. The difference is statistically significant at the 5% level.

## Built With

pandas, numpy, matplotlib, seaborn, scikit-learn, XGBoost, FinBERT (transformers), yfinance, NewsAPI

## License

MIT
