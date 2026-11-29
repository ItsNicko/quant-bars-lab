"""
Bar Construction for Quant Bars Lab
====================================

This file builds "bars" from raw trade data. A bar is just a summary of
trading activity over some window. Think of it like a snapshot.

INPUT: A DataFrame of trades from fetch_ticks.py with columns:
    - timestamp: when the trade happened
    - price: trade price
    - size: number of shares traded
    - exchange: which exchange (IEX in our case)
    - conditions: trade conditions (we mostly ignore these)

THE TICK RULE (how we guess buy vs sell):
=========================================
The free Alpaca IEX feed doesn't tell us who initiated the trade
(buyer or seller). We estimate using the "tick rule":

    If price went UP vs previous trade -> BUY (+1)
    If price went DOWN vs previous trade -> SELL (-1)
    If price UNCHANGED -> carry previous trade's sign
    First trade -> defaults to BUY (+1)

This is an ESTIMATE, not ground truth. It's the standard fallback
when you don't have real aggressor flags. We document this clearly
because it matters for signed flow calculations.

FOUR BAR TYPES (all from the SAME trade stream):
================================================

1. CLOCK (1-min): One bar per calendar minute with at least one trade.
   Minutes with no trades produce no bar. This is the baseline.

2. VOLUME: Bar closes when cumulative shares traded reaches a threshold.
   More shares = bar closes faster. Captures "how much traded."

3. DOLLAR: Bar closes when cumulative dollar volume (price * size) reaches threshold.
   More money = bar closes faster. Captures "how much money moved."

4. IMBALANCE (de Prado style): Bar closes when buy/sell imbalance
   gets large enough. Within a bar, we track "theta" = running sum
   of signed trade volume. Bar closes when |theta| >= threshold.

   The threshold ADAPTS using exponential weighted moving average (EWMA):
   - Starts at: mean_abs_signed_trade_size * sqrt(target_trades_per_bar)
     The sqrt is because cumulative signed flow grows like sqrt(T),
     not like T (random walk scaling). Linear init would make first
     bars way too long.
   - After each bar closes: threshold = (1-alpha)*old + alpha*|theta|
   - alpha = 0.05 (weights recent bars 5%, old threshold 95%)
   - Floored at mean_abs_signed_trade_size (can't go to zero)

CALIBRATION (same approach as v3 lab.py):
=========================================
We want all bar types to produce roughly the same number of bars
as clock bars. So:

    volume_threshold = total_volume / n_clock_bars
    dollar_threshold = total_dollar_volume / n_clock_bars
    imbalance_init   = mean_abs_signed * sqrt(n_trades / n_clock_bars)

thresh_scale multiplies these for sensitivity runs (0.5 = smaller bars,
2.0 = larger bars).

EVERY BAR ROW CARRIES:
======================
start_time, end_time, open, high, low, close, volume, dollar_volume,
n_trades, signed_volume, duration_seconds, ret (log return vs previous
bar close, first bar uses log(close/open)). Also aliases: vol=volume,
ticks=n_trades for compatibility with v3 code.
"""

import numpy as np
import pandas as pd

# EWMA alpha for imbalance bars: how much to weight the latest bar's
# imbalance vs the old threshold. 0.05 = 5% new, 95% old.
IMB_EWMA_ALPHA = 0.05

# The four bar types we support
BAR_TYPES = ["Clock (1-min)", "Volume", "Dollar", "Imbalance"]


def sign_trades(trades):
    """
    Sign each trade as buy (+1) or sell (-1) using the tick rule.

    The tick rule (standard when no aggressor flag available):
    - Price up vs previous trade -> BUY (+1)
    - Price down vs previous trade -> SELL (-1)
    - Price unchanged -> carry previous trade's sign
    - First trade -> default BUY (+1)

    This is an ESTIMATE. Real aggressor flags would be better.
    We document this limitation everywhere.

    Args:
        trades: DataFrame with 'price' column (and 'size' for signed_volume)

    Returns:
        trades with added 'sign' (+1/-1) and 'signed_volume' (sign * size) columns
    """
    # Sort by time, reset index, copy so we don't modify original
    t = trades.sort_values("timestamp").reset_index(drop=True).copy()

    # Prices as numpy array for speed
    price = t["price"].astype(float).values

    # Price differences: prepend first price so arrays align
    diff = np.diff(price, prepend=price[0])

    # Sign of each difference: +1 up, -1 down, 0 unchanged
    sign = np.sign(diff)

    # Carry last nonzero sign forward over zeros (tick rule)
    last = 1.0  # First trade defaults to buy
    for i in range(len(sign)):
        if sign[i] == 0.0:
            sign[i] = last
        else:
            last = sign[i]

    # Add to dataframe
    t["sign"] = sign
    t["signed_volume"] = sign * t["size"].astype(float).values

    return t


def _empty_check(t):
    """Raise error if trades DataFrame is empty."""
    if len(t) == 0:
        raise ValueError("no trades supplied")


def _finalize(rows):
    """
    Convert list of bar dicts to DataFrame with calculated returns.

    Args:
        rows: list of dicts, each with bar OHLCV data

    Returns:
        DataFrame with bars + 'ret' column (log returns)
    """
    bars = pd.DataFrame(rows)

    # Previous bar's close for return calculation
    prev_close = bars["close"].shift(1)

    # First bar: log(close/open) since no previous bar
    first_ret = np.log(bars["close"].iloc[0] / bars["open"].iloc[0])

    # Log returns: log(current_close / previous_close)
    bars["ret"] = np.log(bars["close"] / prev_close)

    # Fix first bar (would be NaN)
    bars.loc[bars.index[0], "ret"] = first_ret

    # Aliases for v3 compatibility
    bars["vol"] = bars["volume"]
    bars["ticks"] = bars["n_trades"]

    return bars


def _agg_group(g):
    """
    Aggregate a group of trades into one bar dictionary.

    Args:
        g: DataFrame slice (all trades in this bar)

    Returns:
        dict with OHLCV and metadata
    """
    price = g["price"].values
    size = g["size"].values.astype(float)
    ts = g["timestamp"].values

    return {
        "start_time": pd.Timestamp(ts[0]),
        "end_time": pd.Timestamp(ts[-1]),
        "open": float(price[0]),
        "high": float(price.max()),
        "low": float(price.min()),
        "close": float(price[-1]),
        "volume": float(size.sum()),
        "dollar_volume": float((price * size).sum()),
        "n_trades": int(len(g)),
        "signed_volume": float(g["signed_volume"].sum()),
        "duration_seconds": float(
            (pd.Timestamp(ts[-1]) - pd.Timestamp(ts[0])).total_seconds()),
    }


def clock_bars(t):
    """
    Build clock bars (1-minute bars).

    Groups trades by calendar minute. Minutes with no trades
    produce no bar (we don't create empty bars).

    Args:
        t: signed trades DataFrame

    Returns:
        DataFrame of clock bars
    """
    # Floor timestamps to minute boundaries (e.g., 09:30:45 -> 09:30:00)
    minute = t["timestamp"].dt.floor("min")

    rows = []
    for _, g in t.groupby(minute, sort=True):
        row = _agg_group(g)
        # Bar start is the minute boundary, not first trade time
        row["start_time"] = pd.Timestamp(g["timestamp"].iloc[0]).floor("min")
        rows.append(row)

    return _finalize(rows)


def _cut_bars(t, cum_values, threshold):
    """
    Build bars that close when cumulative series crosses threshold multiples.

    Vectorized implementation for volume and dollar bars.

    Args:
        t: trades DataFrame
        cum_values: array of values to cumulate (volume or dollar volume)
        threshold: bar closes each time cumsum hits next multiple

    Returns:
        DataFrame of bars
    """
    # Cumulative sum
    cum = np.cumsum(cum_values)

    # Which bar each trade belongs to: integer division by threshold
    bid = (cum // threshold).astype(int)

    # Group by bar ID and aggregate
    rows = [_agg_group(g) for _, g in t.groupby(bid, sort=True)]

    return _finalize(rows)


def volume_bars(t, threshold):
    """
    Build volume bars.

    A new bar starts when cumulative volume reaches threshold.

    Args:
        t: signed trades DataFrame
        threshold: volume per bar (in shares)

    Returns:
        DataFrame of volume bars
    """
    return _cut_bars(t, t["size"].astype(float).values, threshold)


def dollar_bars(t, threshold):
    """
    Build dollar bars.

    A new bar starts when cumulative dollar volume (price * size)
    reaches threshold.

    Args:
        t: signed trades DataFrame
        threshold: dollar volume per bar (in dollars)

    Returns:
        DataFrame of dollar bars
    """
    flow = t["price"].astype(float).values * t["size"].astype(float).values
    return _cut_bars(t, flow, threshold)


def imbalance_bars(t, init_threshold, alpha=IMB_EWMA_ALPHA):
    """
    Build tick imbalance bars (de Prado style).

    Within a bar, theta = running sum of signed trade volume.
    Bar closes at FIRST trade where |theta| >= threshold.

    Threshold adapts via EWMA:
    - Start at init_threshold (floored at mean abs signed trade size)
    - After each bar: threshold = max((1-alpha)*old + alpha*|theta|, floor)
    - alpha = 0.05 by default

    Args:
        t: signed trades DataFrame
        init_threshold: starting imbalance threshold
        alpha: EWMA smoothing parameter (0.05)

    Returns:
        DataFrame of imbalance bars
    """
    # Extract arrays for speed (no pandas overhead in loop)
    price = t["price"].astype(float).values
    size = t["size"].astype(float).values
    sv = t["signed_volume"].values
    ts = t["timestamp"].values
    n = len(t)

    rows = []

    # Floor = mean abs signed trade size (threshold can't go below this)
    floor = float(np.abs(sv).mean())

    # Start with init_threshold, but at least floor
    threshold = max(float(init_threshold), floor)

    start = 0      # Start index of current bar
    theta = 0.0    # Running sum of signed volume

    for i in range(n):
        theta += sv[i]  # Add this trade's signed volume

        # Close bar if |theta| >= threshold AND at least one trade in bar
        if abs(theta) >= threshold and i > start:
            # Create bar from start to current trade (inclusive)
            rows.append(_agg_group(t.iloc[start:i + 1]))

            # Update threshold via EWMA, floored at minimum
            threshold = max((1.0 - alpha) * threshold
                            + alpha * abs(theta), floor)

            # Reset for next bar
            start = i + 1
            theta = 0.0

    # Handle remaining trades that didn't fill a complete bar
    if start < n:
        rows.append(_agg_group(t.iloc[start:n]))

    return _finalize(rows)


def build_bars(trades, thresh_scale=1.0):
    """
    Build all four bar types from one trades DataFrame.

    This is the main entry point. It signs trades, calibrates thresholds,
    and builds all bar types.

    Args:
        trades: raw trades DataFrame from fetch_ticks.py
        thresh_scale: multiplier for all thresholds (0.5 = smaller bars,
                      2.0 = larger bars). Default 1.0.

    Returns:
        Tuple of (bars_dict, calibration_dict)
        bars_dict: {bar_type_name: bars_DataFrame}
        calibration_dict: exact thresholds and stats for reproducibility
    """
    # Check we have data
    _empty_check(trades)

    # Step 1: Sign trades using tick rule
    t = sign_trades(trades)

    # Step 2: Build clock bars first (needed for calibration)
    clock = clock_bars(t)
    n_clock = len(clock)

    # Step 3: Calculate totals for calibration
    total_vol = float(t["size"].astype(float).sum())
    total_dollar = float(
        (t["price"].astype(float) * t["size"].astype(float)).sum())

    # Step 4: Calibrate volume and dollar thresholds so they produce
    # roughly same number of bars as clock bars
    vol_thresh = max(total_vol / n_clock, 1.0) * thresh_scale
    dol_thresh = max(total_dollar / n_clock, 1.0) * thresh_scale

    # Step 5: Imbalance bar initialization
    target_trades_per_bar = len(t) / n_clock
    mean_abs_signed = float(np.abs(t["signed_volume"]).mean())
    # Square root scaling: random walk grows like sqrt(T), not T
    imb_init = max(mean_abs_signed * np.sqrt(target_trades_per_bar),
                   1.0) * thresh_scale

    # Step 6: Build all four bar types
    bars = {
        "Clock (1-min)": clock,
        "Volume": volume_bars(t, vol_thresh),
        "Dollar": dollar_bars(t, dol_thresh),
        "Imbalance": imbalance_bars(t, imb_init),
    }

    # Step 7: Record calibration info for reproducibility
    calibration = {
        "n_trades": int(len(t)),
        "n_clock_bars": int(n_clock),
        "total_volume": total_vol,
        "total_dollar_volume": total_dollar,
        "volume_threshold_shares": float(vol_thresh),
        "dollar_threshold_dollars": float(dol_thresh),
        "imbalance_init_threshold_signed_shares": float(imb_init),
        "imbalance_ewma_alpha": IMB_EWMA_ALPHA,
        "target_trades_per_bar": float(target_trades_per_bar),
        "mean_abs_signed_trade_size": mean_abs_signed,
        "thresh_scale": float(thresh_scale),
        "bar_counts": {k: int(len(v)) for k, v in bars.items()},
    }

    return bars, calibration