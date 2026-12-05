"""24h price-change forecast -> AnomalyAndForecastEvent.forecasted_price_change.

DAMPED linear trend on the last 24h of prices (scikit-learn LinearRegression,
slope x 0.5). Why damped? An undamped trend overshoots every time a price move
stops; halving the slope is the classic fix (damped-trend exponential smoothing).
Why so simple?  It answers the business question ("where is the price heading
if nothing changes?"), is explainable in one sentence, and needs no extra
library. ARIMA / Prophet would add heavy dependencies for 24 points of history.
The evaluation compares it to the naive "no change" forecast.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

LOOKBACK = pd.Timedelta("24h")
HORIZON_HOURS = 24
MAX_ABS_CHANGE = 1.0  # never forecast more than +-100%
DAMPING = 0.5


def forecast_price_change(prices, horizon_hours=HORIZON_HOURS):
    """prices: Series indexed by timestamp. Returns the expected change as a fraction (0.12 = +12%)."""
    prices = prices.dropna().sort_index()
    recent = prices[prices.index >= prices.index[-1] - LOOKBACK] if len(prices) else prices
    if len(recent) < 3:
        return 0.0
    hours = ((recent.index - recent.index[0]).total_seconds() / 3600).to_numpy().reshape(-1, 1)
    model = LinearRegression().fit(hours, recent.to_numpy())
    level = float(model.predict(hours[-1:])[0])           # trend value "now"
    predicted = level + DAMPING * float(model.coef_[0]) * horizon_hours
    change = predicted / float(recent.iloc[-1]) - 1
    return float(np.clip(change, -MAX_ABS_CHANGE, MAX_ABS_CHANGE))
