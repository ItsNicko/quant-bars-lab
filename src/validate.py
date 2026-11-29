"""
Statistical Validation of Bars
==============================

This module checks if our bars look "healthy" or if there's something
wrong with the data construction.

THE KEY CHECK: LAG-1 AUTOCORRELATION
====================================
In v3 (the fake data version), we split 1-minute bars into pseudo-ticks.
The lag-1 autocorrelation ROSE with cut fineness:
    Clock: -0.05, Volume: +0.20, Dollar: +0.22, Imbalance: +0.54

This was the SMOKING GUN - the construction manufactured the signal.
On REAL tick data, this pattern should COLLAPSE toward zero for
every bar type. If it doesn't, something is wrong.

WHAT THIS MODULE REPORTS (per bar type):
- n_bars: total number of bars
- n_days: unique trading days covered
- bars_per_day: average bars per day
- lag1_autocorr_ret: lag-1 autocorrelation of log returns (THE key number)
- ret_volatility: standard deviation of log returns
- duration_seconds: mean/median/p90 of bar duration
- volume_shares: mean/median/p90 of volume per bar
- trades_per_bar: mean/median/p90 of trades per bar

This module just reports numbers. The report layer interprets them.
"""

import numpy as np
import pandas as pd


def lag1_autocorr(x):
    """
    Calculate lag-1 autocorrelation of a series.

    Think of it like: "Does today's return tell me anything about
    tomorrow's return?"

    If autocorrelation is HIGH (positive): up bars tend to follow up bars
    If autocorrelation is HIGH (negative): up bars tend to follow down bars
    If autocorrelation is NEAR ZERO: returns are essentially random

    In our case, we want NEAR ZERO. High autocorrelation in v3 was the
    leak - the construction was handing each bar the next bar's direction.

    Args:
        x: array of returns (or any time series)

    Returns:
        float: autocorrelation at lag 1 (between -1 and 1)
    """
    x = np.asarray(x, dtype=float)

    # Need at least 3 points and some variance
    if len(x) < 3 or np.std(x) == 0:
        return 0.0

    # np.corrcoef returns a 2x2 matrix:
    # [[1, corr], [corr, 1]]
    # We want the off-diagonal element [0,1]
    correlation_matrix = np.corrcoef(x[:-1], x[1:])
    return float(correlation_matrix[0, 1])


def _dist(s):
    """
    Basic descriptive statistics: mean, median, 90th percentile.

    Args:
        s: array of numbers

    Returns:
        dict with keys 'mean', 'median', 'p90'
    """
    s = np.asarray(s, dtype=float)
    return {
        "mean": float(np.mean(s)),
        "median": float(np.median(s)),
        "p90": float(np.percentile(s, 90)),
    }


def validate_bars(bars_dict):
    """
    Validate all bar types in the dictionary.

    Args:
        bars_dict: {bar_type_name: bars_DataFrame}

    Returns:
        {bar_type_name: {metric_name: value}}
    """
    out = {}

    for name, bars in bars_dict.items():
        # Count unique trading days (normalize removes time component)
        days = bars["end_time"].dt.normalize().nunique()

        out[name] = {
            "n_bars": int(len(bars)),
            "n_days": int(days),
            "bars_per_day": float(len(bars) / max(days, 1)),
            "lag1_autocorr_ret": lag1_autocorr(bars["ret"].values),
            "ret_volatility": float(np.std(bars["ret"].values)),
            "duration_seconds": _dist(bars["duration_seconds"].values),
            "volume_shares": _dist(bars["volume"].values),
            "trades_per_bar": _dist(bars["n_trades"].values),
        }

    return out