"""Feature engineering: raw readings -> one feature row per warehouse per timestamp.

Every feature uses PAST data only (rolling windows + shift(1)), so the current
point is never part of its own baseline and no future information leaks in.
Windows are TIME-based ("7D", "6h"), so the same code works on the hourly
synthetic data and on the 10-minute live simulator stream.
"""
import numpy as np
import pandas as pd

BASELINE_WINDOW = "14D"  # what "normal" means (14-day moving baseline, as in the DS2 spec table 2)
OUTFLOW_WINDOW = "6h"    # how fast goods are leaving right now
MIN_POINTS = 6           # no score until we have at least 6 past points
MAX_COVER_DAYS = 365.0   # stock that never leaves -> capped at one year

FEATURE_COLUMNS = [
    "price_change_pct", "price_zscore", "acid_zscore", "days_of_cover", "ACID", "HUMIDITY",
]


def readings_to_wide(long_df):
    """Long format (node_code, timestamp, metric_type, value), as stored by Django
    in TelemetryReading -> wide format (one column per metric)."""
    wide = long_df.pivot_table(index=["node_code", "timestamp"], columns="metric_type",
                               values="value", aggfunc="mean").reset_index()
    wide.columns.name = None
    return wide


def _rolling_zscore(series):
    past = series.rolling(BASELINE_WINDOW, min_periods=MIN_POINTS)
    mean, std = past.mean().shift(1), past.std().shift(1)
    return (series - mean) / std.replace(0, np.nan)


def _features_one_warehouse(group):
    s = group.sort_values("timestamp").set_index("timestamp")
    out = pd.DataFrame(index=s.index)
    out["node_code"] = s["node_code"]
    for col in ("WEIGHT", "ACID", "HUMIDITY", "TEMP", "PRICE"):
        out[col] = s[col] if col in s else np.nan  # a metric may be missing (e.g. one REST reading)
    s = out  # from here on, always the 5 columns

    # Price: % above its recent normal. MEDIAN, not mean: the median is not pulled
    # up by the spike itself, so a slow speculative squeeze stays visible.
    past_median = s["PRICE"].rolling(BASELINE_WINDOW, min_periods=MIN_POINTS).median().shift(1)
    out["price_change_pct"] = s["PRICE"] / past_median - 1
    out["price_zscore"] = _rolling_zscore(s["PRICE"])
    out["acid_zscore"] = _rolling_zscore(s["ACID"])

    # Stock: kg that LEFT the warehouse (restocks count as 0), per day,
    # then how many days the current stock would last at that speed.
    left = (-s["WEIGHT"].diff()).clip(lower=0)
    hours = s.index.to_series().diff().dt.total_seconds() / 3600
    window_kg = left.rolling(OUTFLOW_WINDOW, min_periods=2).sum()
    window_h = hours.rolling(OUTFLOW_WINDOW, min_periods=2).sum()
    outflow_per_day = window_kg / window_h * 24
    cover = s["WEIGHT"] / outflow_per_day.where(outflow_per_day > 1e-6)
    out["outflow_kg_day"] = outflow_per_day
    out["days_of_cover"] = cover.fillna(MAX_COVER_DAYS).clip(upper=MAX_COVER_DAYS)
    out.loc[outflow_per_day.isna(), "days_of_cover"] = np.nan  # not enough history yet
    return out.reset_index()


def build_features(wide_df):
    """Wide readings (one or many warehouses) -> feature table, same row order per warehouse.
    Extra columns present in the input (labels...) are kept."""
    extra = [c for c in wide_df.columns
             if c not in ("node_code", "timestamp", "WEIGHT", "ACID", "HUMIDITY", "TEMP", "PRICE")]
    parts = [_features_one_warehouse(g) for _, g in wide_df.groupby("node_code", sort=False)]
    feats = pd.concat(parts, ignore_index=True)
    if extra:
        feats = feats.merge(wide_df[["node_code", "timestamp", *extra]],
                            on=["node_code", "timestamp"], how="left")
    return feats
