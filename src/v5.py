"""
Version 5 analyses for Quant Bars Lab, answering the third
review: the charge that the project so far does not demonstrate
probability, expected value, or complex microstructure modeling.

Four workstreams, all computed from the trades already on disk:

  1. VPIN (Easley, Lopez de Prado, O'Hara): volume synchronized
     buckets per symbol, tick rule signed flow, VPIN as the
     rolling 50 bucket mean of the absolute imbalance share.
     Two tests: does VPIN predict the next bucket's signed
     return (direction) or its absolute return (volatility).
  2. Kyle's lambda and Amihud illiquidity: pooled and per day
     OLS of trade price changes on signed trade volume, a bar
     level version on clock bars, and Amihud ratios at daily
     and bar level.
  3. Expanded features and proper scoring: the original six
     features plus eight microstructure features, logistic
     regression, random forest and gradient boosting rerun on
     clock and imbalance bars under the identical walk-forward,
     graded with Brier score, log loss, expected calibration
     error, and Brier skill against a climatology forecaster
     that always predicts the training fold base rate.
  4. Expected value: breakeven accuracy for a symmetric bet
     given the measured average absolute bar move and each
     cost model, and a bootstrap of the primary backtests'
     traded bar returns.

Outputs results_v5.json and, through report.build_report_5,
Quant_Bars_Lab_v5.pdf and Quant_Bars_Lab_v5.md. Nothing here
changes results_v4.json or depth_results.json; the six feature
rerun is verified against results_v4.json before any expanded
number is trusted.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist, pearsonr
from sklearn.ensemble import HistGradientBoostingClassifier

# Get the directory this file is in
HERE = Path(__file__).resolve().parent

# Add current directory and parent to path for imports
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

# Import our modules
import lab  # noqa: E402
import bars as bars_mod  # noqa: E402
import experiment as exp_mod  # noqa: E402
import backtest as bt_mod  # noqa: E402
import depth as depth_mod  # noqa: E402
import report as report_mod  # noqa: E402

# Bar types to score
BAR_TYPES_SCORED = ["Clock (1-min)", "Imbalance"]

# Models to score
MODELS_SCORED = ["Logistic reg.", "Random forest",
                 "Gradient boosting"]

# Bootstrap settings
N_BOOT = 10000
BOOT_SEED = 7

# Cost settings
FLAT_COST_BPS = 3.0
SLIPPAGE_BPS = 1.0


def _jsonable(o):
    """
    Convert numpy types to Python native types for JSON serialization.
    """
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ---------------------------------------------------------------- 1. VPIN
def vpin_buckets(trades, buckets_per_day=50, window=50):
    """
    Build volume-synchronized VPIN buckets from regular hours trades.
    
    The full stream is signed with the tick rule first (the same
    signing bars.py uses), then regular hours trades are cut
    into buckets of equal volume: bucket size is total regular
    hours volume divided by (buckets_per_day times the number
    of trading days). A trade that straddles a boundary is
    split, part closing one bucket and part opening the next,
    the textbook construction. VPIN at bucket t is the mean of
    |signed volume| / bucket volume over the last `window`
    buckets; the first window - 1 buckets have no VPIN.
    
    Returns (bucket_frame, info).
    """
    # Sign trades using tick rule
    signed = bars_mod.sign_trades(trades)
    
    # Get regular hours trades
    t = depth_mod.regular_hours(signed)
    
    # Number of trading days
    n_days = int(t["timestamp"].dt.normalize().nunique())
    
    # Total volume in regular hours
    total_vol = float(t["size"].astype(float).sum())
    
    # Volume per bucket
    v_bucket = total_vol / (buckets_per_day * n_days)
    
    # Extract arrays for speed
    price = t["price"].astype(float).values
    size = t["size"].astype(float).values
    sign = t["sign"].astype(float).values
    ts = t["timestamp"].values
    
    rows = []
    cur_vol = 0.0  # Current bucket volume
    cur_sv = 0.0   # Current bucket signed volume
    
    # Process each trade
    for i in range(len(t)):
        remaining = float(size[i])
        
        # Handle trades that span bucket boundaries
        while remaining > 0:
            room = v_bucket - cur_vol
            take = min(room, remaining)
            cur_vol += take
            cur_sv += take * sign[i]
            remaining -= take
            
            # If bucket is full, close it
            if cur_vol >= v_bucket - 1e-9:
                rows.append({
                    "end_time": pd.Timestamp(ts[i]),
                    "close": float(price[i]),
                    "volume": cur_vol,
                    "signed_volume": cur_sv,
                })
                cur_vol = 0.0
                cur_sv = 0.0
    
    # Create DataFrame
    b = pd.DataFrame(rows)
    b["date"] = b["end_time"].dt.normalize()
    
    # Imbalance share = |signed_volume| / volume
    b["imbalance_share"] = (b["signed_volume"].abs()
                            / b["volume"])
    
    # VPIN = rolling mean of imbalance share
    b["vpin"] = b["imbalance_share"].rolling(window).mean()
    
    # Returns
    prev_close = b["close"].shift(1)
    b["ret"] = np.log(b["close"] / prev_close)
    
    info = {
        "buckets_per_day_target": buckets_per_day,
        "window": window,
        "n_days": n_days,
        "total_volume_regular_hours": total_vol,
        "bucket_size_shares": float(v_bucket),
        "n_buckets": int(len(b)),
        "n_trades_regular_hours": int(len(t)),
        "leftover_partial_bucket_volume": float(cur_vol),
    }
    return b, info


def vpin_analysis(trades):
    """
    Run VPIN analysis on trades.
    
    Returns VPIN stats and correlation tests.
    """
    b, info = vpin_buckets(trades)
    
    # Drop buckets without VPIN (first window-1)
    v = b.dropna(subset=["vpin"]).reset_index(drop=True)
    series = v["vpin"].values
    
    out = dict(info)
    out.update({
        "vpin_mean": float(series.mean()),
        "vpin_p50": float(np.percentile(series, 50)),
        "vpin_p90": float(np.percentile(series, 90)),
        "vpin_max": float(series.max()),
        "n_buckets_with_vpin": int(len(v)),
    })
    
    # Test: VPIN at bucket t vs bucket t+1 returns
    nxt_ret = b["ret"].values[1:]
    vpin_aligned = b["vpin"].values[:-1]
    ok = ~np.isnan(vpin_aligned) & ~np.isnan(nxt_ret)
    x = vpin_aligned[ok]
    r_signed = nxt_ret[ok]
    r_abs = np.abs(nxt_ret[ok])
    
    # Correlation with next bucket signed return (direction)
    c_dir = pearsonr(x, r_signed)
    # Correlation with next bucket absolute return (volatility)
    c_vol = pearsonr(x, r_abs)
    
    out.update({
        "n_test_pairs": int(ok.sum()),
        "corr_next_signed_ret": float(c_dir[0]),
        "corr_next_signed_ret_p": float(c_dir[1]),
        "corr_next_abs_ret": float(c_vol[0]),
        "corr_next_abs_ret_p": float(c_vol[1]),
    })
    
    # Busiest and quietest day by volume
    signed = bars_mod.sign_trades(trades)
    t = depth_mod.regular_hours(signed)
    day_vol = t.groupby(t["timestamp"].dt.normalize())["size"] \
        .sum()
    day_vpin = v.groupby("date")["vpin"].mean()
    
    # Ensure both indexes are timezone-naive for comparison
    if day_vpin.index.tz is not None:
        day_vpin.index = day_vpin.index.tz_localize(None)
    if day_vol.index.tz is not None:
        day_vol.index = day_vol.index.tz_localize(None)
    
    busiest = day_vol.idxmax()
    quietest = day_vol.idxmin()
    
    out["busiest_day"] = {
        "date": str(busiest.date()),
        "volume": float(day_vol.loc[busiest]),
        "mean_vpin": float(day_vpin.loc[busiest]),
    }
    out["quietest_day"] = {
        "date": str(quietest.date()),
        "volume": float(day_vol.loc[quietest]),
        "mean_vpin": float(day_vpin.loc[quietest]),
    }
    out["per_day_mean_vpin"] = {
        str(k.date()): float(val)
        for k, val in day_vpin.items()}
    
    return out, b


# ---------------------------------------------------------------- 2. Kyle
def _ols(x, y):
    """
    OLS regression of y on x with intercept.
    
    Returns slope statistics.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    
    # Design matrix with intercept
    X = np.column_stack([np.ones(n), x])
    
    # Solve least squares
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    
    # Residuals
    resid = y - X @ beta
    
    # Degrees of freedom
    dof = max(n - 2, 1)
    
    # Variance of residuals
    sigma2 = float(resid @ resid) / dof
    
    # Covariance matrix of coefficients
    cov = sigma2 * np.linalg.inv(X.T @ X)
    
    # Standard error of slope
    se = float(np.sqrt(cov[1, 1]))
    
    slope = float(beta[1])
    
    # R-squared
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else 0.0
    
    return {"slope": slope, "se": se,
            "t_stat": slope / se if se > 0 else 0.0,
            "r2": float(r2), "n": int(n),
            "intercept": float(beta[0])}


def _per_1000(stats):
    """Convert slope to per-1000-shares."""
    out = dict(stats)
    out["lambda_per_1000_shares"] = stats["slope"] * 1000.0
    out["se_per_1000_shares"] = stats["se"] * 1000.0
    return out


def kyle_analysis(trades, clock_bars_frame):
    """
    Calculate Kyle's lambda and Amihud illiquidity.
    
    Trade-level: OLS of price changes on signed volume
    Bar-level: OLS of bar close-to-close changes on bar signed volume
    Amihud: |return| / dollar volume
    """
    # Sign trades
    signed = bars_mod.sign_trades(trades)
    
    # Regular hours only
    t = depth_mod.regular_hours(signed)
    
    dp_all, sv_all = [], []
    per_day = []
    
    # Per-day trade-level Kyle lambda
    for date, g in t.groupby(t["timestamp"].dt.normalize(),
                             sort=True):
        p = g["price"].astype(float).values
        sv = g["signed_volume"].astype(float).values
        if len(p) < 3:
            continue
        dp = np.diff(p)
        q = sv[1:]
        s = _per_1000(_ols(q, dp))
        per_day.append({"date": str(date.date()), **s})
        dp_all.append(dp)
        sv_all.append(q)
    
    # Pooled trade-level
    pooled = _per_1000(_ols(np.concatenate(sv_all),
                            np.concatenate(dp_all)))
    
    mean_price = float(t["price"].astype(float).mean())
    pooled["lambda_bps_per_1000_shares"] = float(
        pooled["lambda_per_1000_shares"] / mean_price * 10000)
    pooled["mean_price_regular_hours"] = mean_price
    
    # Bar-level Kyle lambda on clock bars
    b = clock_bars_frame
    dp_bar = np.diff(b["close"].astype(float).values)
    q_bar = b["signed_volume"].astype(float).values[1:]
    bar_level = _per_1000(_ols(q_bar, dp_bar))
    bar_level["lambda_bps_per_1000_shares"] = float(
        bar_level["lambda_per_1000_shares"] / mean_price * 10000)
    
    # Amihud illiquidity
    # Daily: |daily log return| / daily dollar volume * 1e6
    t2 = t.copy()
    t2["dollar"] = t2["price"].astype(float) \
        * t2["size"].astype(float)
    g = t2.groupby(t2["timestamp"].dt.normalize())
    last_price = g["price"].last()
    day_dollar = g["dollar"].sum()
    day_ret = np.log(last_price / last_price.shift(1)).dropna()
    illiq = (day_ret.abs() / day_dollar.loc[day_ret.index]) * 1e6
    
    # Bar-level Amihud on clock bars
    bar_illiq = (b["ret"].abs() / b["dollar_volume"]) * 1e6
    
    return {
        "trade_level_pooled": pooled,
        "trade_level_per_day": per_day,
        "bar_level_clock": bar_level,
        "amihud_daily": {
            "mean_x1e6": float(illiq.mean()),
            "median_x1e6": float(illiq.median()),
            "n_days": int(len(illiq)),
            "per_day_x1e6": {
                str(k.date()): float(val)
                for k, val in illiq.items()},
        },
        "amihud_bar_clock": {
            "mean_x1e6": float(bar_illiq.mean()),
            "median_x1e6": float(bar_illiq.median()),
            "n_bars": int(len(bar_illiq)),
        },
    }


# ------------------------------------------------------- 3. Expanded Features and Scoring
# Original 6 features plus 8 new microstructure features
EXP_FEATS = lab.FEATS + [
    "prev_vpin", "prev_impact20", "prev_flow1", "prev_flow5",
    "prev_flow20", "prev_rvol20", "prev_ntrades", "prev_duration",
]

# Human-readable definitions for new features
EXP_FEATURE_DEFINITIONS = {
    "prev_vpin": "VPIN at the close of the previous bar: the "
                 "rolling 50 bucket mean absolute imbalance "
                 "share, from the last volume bucket completed "
                 "strictly before that bar closed",
    "prev_impact20": "mean over the previous 20 bars of the "
                     "bar's absolute log return per share of "
                     "absolute signed volume (the denominator "
                     "is floored at one share)",
    "prev_flow1": "signed volume over volume of the previous "
                  "bar",
    "prev_flow5": "signed volume summed over the previous 5 "
                  "bars over volume summed over the previous "
                  "5 bars",
    "prev_flow20": "signed volume summed over the previous "
                   "20 bars over volume summed over the "
                   "previous 20 bars",
    "prev_rvol20": "standard deviation of log returns over "
                   "the previous 20 bars",
    "prev_ntrades": "trade count of the previous bar (under "
                    "this pipeline's lag convention it carries "
                    "the same values as prev_ticks; it is "
                    "listed and kept because the specification "
                    "for this version named bar trade count "
                    "as an added feature)",
    "prev_duration": "duration in seconds of the previous "
                     "bar, first trade to last trade",
}


def vpin_at_bar_close(bars, buckets):
    """
    Get VPIN value known at each bar's close.
    
    Uses the last volume bucket completed strictly before
    the bar's end time. NaN where no bucket had completed yet.
    """
    # Get buckets with VPIN
    bk = buckets.dropna(subset=["vpin"])[
        ["end_time", "vpin"]].rename(
        columns={"end_time": "bucket_end"})
    
    # Bars with end_time
    left = bars[["end_time"]].copy()
    left["_row"] = np.arange(len(left))
    
    # Merge asof: last bucket before each bar
    merged = pd.merge_asof(
        left.sort_values("end_time"), bk.sort_values("bucket_end"),
        left_on="end_time", right_on="bucket_end",
        direction="backward", allow_exact_matches=False)
    
    merged = merged.sort_values("_row")
    return merged["vpin"].values


def make_dataset_expanded(bars, buckets):
    """
    Create dataset with original 6 features plus 8 expanded features.
    
    All features lagged with same convention as original:
    feature at a row uses bars up to previous bar.
    """
    # Get base dataset with original features
    base = lab.make_dataset(bars)
    
    b = bars.copy()
    ratio = b["signed_volume"] / b["volume"]
    
    # Kyle impact measure: |return| / |signed_volume| (floored at 1)
    impact = (b["ret"].abs()
              / b["signed_volume"].abs().clip(lower=1.0))
    
    raw = pd.DataFrame(index=b.index)
    
    # VPIN at previous bar close
    raw["prev_vpin"] = pd.Series(
        vpin_at_bar_close(bars, buckets), index=b.index).shift(1)
    
    # Rolling impact over 20 bars
    raw["prev_impact20"] = impact.rolling(20).mean().shift(1)
    
    # Flow ratios
    raw["prev_flow1"] = ratio.shift(1)
    raw["prev_flow5"] = (
        b["signed_volume"].rolling(5).sum()
        / b["volume"].rolling(5).sum()).shift(1)
    raw["prev_flow20"] = (
        b["signed_volume"].rolling(20).sum()
        / b["volume"].rolling(20).sum()).shift(1)
    
    # Rolling volatility over 20 bars
    raw["prev_rvol20"] = b["ret"].rolling(20).std().shift(1)
    
    # Trade count and duration
    raw["prev_ntrades"] = b["n_trades"].shift(1)
    raw["prev_duration"] = b["duration_seconds"].shift(1)
    
    # Join with base and drop NaN rows
    return base.join(raw, how="left").dropna().reset_index(
        drop=True)


def _fit_model(name, Xtr, ytr, Xte):
    """Fit a model and return test probabilities."""
    if name == "Gradient boosting":
        m = HistGradientBoostingClassifier(**depth_mod.GBM_PARAMS)
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]
    kind, model = lab.MODELS[name]()
    return lab._fit_predict(kind, model, Xtr, ytr, Xte)


def dump_scored(data, feats):
    """
    Get pooled walk-forward probabilities for scored models.
    
    Includes majority baseline and climatology forecaster
    (training fold base rate).
    """
    X = data[feats].values.astype(float)
    y = data["y"].values.astype(int)
    pooled = {}
    base_parts, clim_parts = [], []
    
    for _fold, tr, te in depth_mod._fold_iter(len(X)):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        ytr, yte = y[tr], y[te]
        
        # Majority baseline
        maj = 1.0 if ytr.mean() >= 0.5 else 0.0
        base_parts.append(np.full(len(yte), maj))
        
        # Climatology: training fold base rate
        clim_parts.append(np.full(len(yte), float(ytr.mean())))
        
        # Scored models
        for name in MODELS_SCORED:
            prob = _fit_model(name, Xtr, ytr, Xte)
            pooled.setdefault(name, []).append((yte, prob))
    
    # Concatenate
    out = {}
    for name, parts in pooled.items():
        out[name] = (np.concatenate([p[0] for p in parts]),
                     np.concatenate([p[1] for p in parts]))
    
    y_all = out[MODELS_SCORED[0]][0]
    out["Majority baseline"] = (y_all, np.concatenate(base_parts))
    out["Climatology"] = (y_all, np.concatenate(clim_parts))
    
    return out


def _ece(y, prob, n_bins=10):
    """
    Expected Calibration Error.
    
    Bins predictions and compares average prediction to
    empirical frequency in each bin.
    """
    y = np.asarray(y, dtype=float)
    prob = np.asarray(prob, dtype=float)
    idx = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for k in range(n_bins):
        m = idx == k
        if m.any():
            ece += m.mean() * abs(prob[m].mean() - y[m].mean())
    return float(ece)


def _score_cell(y, prob, y_clim, prob_clim):
    """
    Calculate all scoring metrics for a model.
    
    Includes Brier score, log loss, ECE, and skill scores
    vs climatology.
    """
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float)
    
    # Clip probabilities for log loss
    p = np.clip(prob, 1e-15, 1 - 1e-15)
    
    # Brier score
    brier = float(np.mean((prob - y) ** 2))
    
    # Log loss
    log_loss = float(-np.mean(y * np.log(p)
                              + (1 - y) * np.log(1 - p)))
    
    # Climatology scores
    pc = np.clip(prob_clim, 1e-15, 1 - 1e-15)
    brier_clim = float(np.mean((prob_clim - y_clim) ** 2))
    ll_clim = float(-np.mean(y_clim * np.log(pc)
                             + (1 - y_clim) * np.log(1 - pc)))
    
    # Accuracy and CI
    pred = (prob > 0.5).astype(int)
    acc = float((pred == y).mean())
    half = 1.96 * np.sqrt(acc * (1 - acc) / len(y))
    
    return {
        "n": int(len(y)),
        "accuracy": acc,
        "accuracy_ci95": [max(0.0, acc - half),
                          min(1.0, acc + half)],
        "brier": brier,
        "log_loss": log_loss,
        "ece": _ece(y, prob),
        "brier_climatology": brier_clim,
        "log_loss_climatology": ll_clim,
        "brier_skill_score": float(1.0 - brier / brier_clim)
        if brier_clim > 0 else 0.0,
        "beats_climatology_brier": bool(brier < brier_clim),
        "beats_climatology_log_loss": bool(log_loss < ll_clim),
    }


def reliability_table(y, prob, n_bins=10):
    """Generate reliability diagram data."""
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float)
    idx = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    rows = []
    for k in range(n_bins):
        m = idx == k
        rows.append({
            "bin_lo": k / n_bins,
            "bin_hi": (k + 1) / n_bins,
            "n": int(m.sum()),
            "mean_predicted": float(prob[m].mean())
            if m.any() else None,
            "empirical_frequency": float(y[m].mean())
            if m.any() else None,
        })
    return rows


def scoring_analysis(bars_by_symbol, buckets_by_symbol,
                     results_v4):
    """
    Run scoring analysis on clock and imbalance bars for both symbols.
    
    Verifies six-feature results against v4 and v4.1.
    """
    # Load v4.1 results for GBM verification
    depth_res = json.loads(
        (HERE / "depth_results.json").read_text())
    
    out = {}
    counts = {"cells": 0, "beats_brier": 0, "beats_log_loss": 0,
              "by_feature_set": {}}
    max_diff_v4 = 0.0
    max_diff_gbm = 0.0
    reliability = None
    
    for symbol, bars_dict in bars_by_symbol.items():
        out[symbol] = {}
        for bt in BAR_TYPES_SCORED:
            bars = bars_dict[bt]
            
            # Two datasets: original 6 features and expanded
            datasets = {
                "six": lab.make_dataset(bars),
                "expanded": make_dataset_expanded(
                    bars, buckets_by_symbol[symbol]),
            }
            
            out[symbol][bt] = {}
            
            for set_name, data in datasets.items():
                # Get pooled predictions
                dump = dump_scored(data, lab.FEATS
                                   if set_name == "six"
                                   else EXP_FEATS)
                
                yb, pb = dump["Majority baseline"]
                pred_b = (pb > 0.5).astype(int)
                yc, pc = dump["Climatology"]
                
                cell_block = {}
                
                for name in MODELS_SCORED:
                    y, prob = dump[name]
                    pred = (prob > 0.5).astype(int)
                    
                    # Scoring metrics
                    cell = _score_cell(y, prob, yc, pc)
                    
                    # McNemar vs baseline
                    cell.update(depth_mod.vs_baseline(
                        y, pred, pred_b))
                    
                    cell_block[name] = cell
                    
                    # Count stats
                    counts["cells"] += 1
                    counts["beats_brier"] += int(
                        cell["beats_climatology_brier"])
                    counts["beats_log_loss"] += int(
                        cell["beats_climatology_log_loss"])
                    
                    sub = counts["by_feature_set"].setdefault(
                        set_name, {"cells": 0, "beats_brier": 0,
                                   "beats_log_loss": 0})
                    sub["cells"] += 1
                    sub["beats_brier"] += int(
                        cell["beats_climatology_brier"])
                    sub["beats_log_loss"] += int(
                        cell["beats_climatology_log_loss"])
                    
                    # Verify against v4 for six-feature models
                    if set_name == "six":
                        if name in ("Logistic reg.",
                                    "Random forest"):
                            ref = results_v4["symbols"][symbol] \
                                ["results"][bt]["models"][name]
                            max_diff_v4 = max(
                                max_diff_v4,
                                abs(cell["accuracy"]
                                    - ref["accuracy"]))
                            if cell["n"] != ref["n"]:
                                raise ValueError(
                                    f"row count mismatch "
                                    f"{symbol} {bt} {name}")
                        elif name == "Gradient boosting":
                            ref = depth_res["benchmarks"][symbol] \
                                [bt]["Gradient boosting"]
                            max_diff_gbm = max(
                                max_diff_gbm,
                                abs(cell["accuracy"]
                                    - ref["accuracy"]))
                
                # Climatology reference
                cell_block["Climatology"] = {
                    "n": int(len(yc)),
                    "brier": float(np.mean((pc - yc) ** 2)),
                    "log_loss": float(-np.mean(
                        yc * np.log(np.clip(pc, 1e-15,
                                            1 - 1e-15))
                        + (1 - yc) * np.log(
                            1 - np.clip(pc, 1e-15, 1 - 1e-15)))),
                }
                
                cell_block["n_dataset_rows"] = int(len(data))
                out[symbol][bt][set_name] = cell_block
                
                # Save reliability for primary config
                if symbol == "GME" and bt == "Clock (1-min)" \
                        and set_name == "expanded":
                    y, prob = dump["Random forest"]
                    reliability = {
                        "symbol": symbol, "bar_type": bt,
                        "model": "Random forest",
                        "feature_set": "expanded",
                        "n": int(len(y)),
                        "ece": _ece(y, prob),
                        "bins": reliability_table(y, prob),
                    }
    
    verification = {
        "six_feature_max_abs_accuracy_diff_vs_v4": float(
            max_diff_v4),
        "six_feature_gbm_max_abs_accuracy_diff_vs_v41": float(
            max_diff_gbm),
        "verified": bool(max_diff_v4 < 5e-5
                         and max_diff_gbm < 5e-5),
    }
    return out, counts, reliability, verification


# ---------------------------------------------------------------- 4. Expected Value
def breakeven_analysis(bars_by_symbol, results_v4, depth_res):
    """
    Calculate breakeven accuracy for each bar type and cost model.
    
    p* = 0.5 * (1 + cost / mean_abs_move)
    """
    roll = depth_res["roll"]
    out = {}
    
    for symbol, bars_dict in bars_by_symbol.items():
        out[symbol] = {}
        
        # Spread cost for this symbol
        c_spread = roll[symbol]["roll_spread_bps"] / 2.0 \
            + SLIPPAGE_BPS
        
        for bt in bars_mod.BAR_TYPES:
            bars = bars_dict[bt]
            
            # Mean absolute bar move in bps
            m_bps = float(np.mean(np.abs(bars["ret"].values))
                          * 10000)
            
            # Best model from v4
            models = results_v4["symbols"][symbol]["results"] \
                [bt]["models"]
            best_name = max(
                ["Decision tree", "Random forest",
                 "Logistic reg.", "Neural net"],
                key=lambda m: models[m]["accuracy"])
            best = models[best_name]
            
            out[symbol][bt] = {
                "mean_abs_move_bps": m_bps,
                "n_bars": int(len(bars)),
                "best_model": best_name,
                "best_accuracy": float(best["accuracy"]),
                "best_accuracy_ci95": best["accuracy_ci95"],
                "cost_flat_bps": FLAT_COST_BPS,
                "cost_spread_bps": float(c_spread),
                "p_star_flat": float(
                    0.5 * (1 + FLAT_COST_BPS / m_bps)),
                "p_star_spread": float(
                    0.5 * (1 + c_spread / m_bps)),
                "ci_clears_p_star_flat": bool(
                    best["accuracy_ci95"][0]
                    > 0.5 * (1 + FLAT_COST_BPS / m_bps)),
                "ci_clears_p_star_spread": bool(
                    best["accuracy_ci95"][0]
                    > 0.5 * (1 + c_spread / m_bps)),
            }
    return out


def _traded_net_returns(bars, cost_bps):
    """
    Replicate backtest signal construction and return net returns
    of traded bars only.
    """
    data = lab.make_dataset(bars)
    X = data[lab.FEATS].values.astype(float)
    y = data["y"].values.astype(float)
    rets = data["ret"].values.astype(float)
    cut = int(0.7 * len(X))
    mu, sd = X[:cut].mean(0), X[:cut].std(0) + 1e-9
    kind, model = lab.MODELS["Random forest"]()
    prob = lab._fit_predict(kind, model, (X[:cut] - mu) / sd,
                            y[:cut], (X[cut:] - mu) / sd)
    prob_next = prob[1:]
    rets_next = rets[cut + 1:cut + 1 + len(prob_next)]
    out = {}
    bt_mod.COST_PER_CHANGE = cost_bps / 10000.0
    try:
        for thr in bt_mod.THRESHOLD_GRID:
            sig = (prob_next > thr).astype(float)
            changes = np.abs(np.diff(
                np.concatenate([[0.0], sig])))
            net = sig * rets_next - changes * bt_mod.COST_PER_CHANGE
            traded = sig > 0
            out[f"{thr:.2f}"] = net[traded]
    finally:
        bt_mod.COST_PER_CHANGE = 0.0003
    return out


def bootstrap_ev(gme_bars, results_v4, depth_res):
    """
    Bootstrap expected value of traded bars.
    
    Resamples traded bar net returns with replacement
    to get confidence intervals.
    """
    spread_bps = depth_res["backtest_costs"][
        "spread_cost_bps_per_change"]
    rng = np.random.default_rng(BOOT_SEED)
    out = {"n_resamples": N_BOOT, "seed": BOOT_SEED, "configs": {}}
    max_diff = 0.0
    
    for bt in ["Clock (1-min)", "Dollar"]:
        for label, cost in (("flat_3bps", FLAT_COST_BPS),
                            ("roll_spread", spread_bps)):
            traded = _traded_net_returns(gme_bars[bt], cost)
            
            for key, arr in traded.items():
                # Reference values for verification
                ref = (results_v4["symbols"]["GME"]["backtest"]
                       [bt]["thresholds"][key]
                       if label == "flat_3bps" else
                       depth_res["backtest_costs"]["bars"][bt]
                       [label][key])
                
                cfg = f"{bt} {key} {label}"
                
                if len(arr) == 0:
                    out["configs"][cfg] = {
                        "bar_type": bt, "threshold": key,
                        "cost_model": label, "n_traded_bars": 0,
                        "ev_mean_bps": None, "ci95_bps": None,
                        "ci_includes_zero_or_negative": None}
                    continue
                
                # Observed mean in bps
                obs = float(arr.mean() * 10000)
                max_diff = max(max_diff, abs(
                    obs - ref["net_edge_bps_per_traded_bar"]))
                
                # Bootstrap resampling
                idx = rng.integers(0, len(arr),
                                   size=(N_BOOT, len(arr)))
                means = arr[idx].mean(axis=1) * 10000
                lo, hi = np.percentile(means, [2.5, 97.5])
                
                out["configs"][cfg] = {
                    "bar_type": bt, "threshold": key,
                    "cost_model": label,
                    "n_traded_bars": int(len(arr)),
                    "ev_mean_bps": obs,
                    "ci95_bps": [float(lo), float(hi)],
                    "ci_includes_zero_or_negative": bool(lo <= 0),
                }
    
    out["reproduction_max_abs_diff_bps"] = float(max_diff)
    return out


# ---------------------------------------------------------------- main
def main():
    """Main function: run all v5 analyses and save results."""
    # Load data and previous results
    trades_by_symbol = report_mod.load_trades(HERE / "data_ticks")
    results_v4 = json.loads((HERE / "results_v4.json").read_text())
    depth_res = json.loads(
        (HERE / "depth_results.json").read_text())
    
    v5 = {}
    
    # Build bars and VPIN buckets for each symbol
    bars_by_symbol = {}
    buckets_by_symbol = {}
    v5["vpin"] = {}
    v5["kyle"] = {}
    
    for symbol, trades in trades_by_symbol.items():
        bars_dict, _cal = bars_mod.build_bars(trades)
        bars_by_symbol[symbol] = bars_dict
        
        # VPIN analysis
        vpin_out, buckets = vpin_analysis(trades)
        v5["vpin"][symbol] = vpin_out
        buckets_by_symbol[symbol] = buckets
        
        # Kyle analysis
        v5["kyle"][symbol] = kyle_analysis(
            trades, bars_dict["Clock (1-min)"])
        
        print(symbol, "VPIN mean", vpin_out["vpin_mean"],
              "corr dir", vpin_out["corr_next_signed_ret"],
              "corr vol", vpin_out["corr_next_abs_ret"])
    
    # Scoring analysis
    scoring, counts, reliability, verification = \
        scoring_analysis(bars_by_symbol, buckets_by_symbol,
                         results_v4)
    v5["scoring"] = scoring
    v5["scoring_counts"] = counts
    v5["reliability_primary"] = reliability
    v5["verification_scoring"] = verification
    print("scoring verification:", verification)
    print("scoring counts:", counts)
    
    # Verify six-feature rerun reproduces v4
    if not verification["verified"]:
        raise SystemExit(
            "six feature rerun does not reproduce v4; "
            "refusing to build v5 on unverified numbers")
    
    # Feature definitions
    v5["features"] = {
        "original_six": lab.FEATS,
        "expanded": EXP_FEATS,
        "expanded_definitions": {
            **exp_mod.FEATURE_DEFINITIONS,
            **EXP_FEATURE_DEFINITIONS},
    }
    
    # Breakeven analysis
    v5["breakeven"] = breakeven_analysis(
        bars_by_symbol, results_v4, depth_res)
    
    # Bootstrap EV
    v5["bootstrap_ev"] = bootstrap_ev(
        bars_by_symbol["GME"], results_v4, depth_res)
    print("bootstrap reproduction max diff (bps):",
          v5["bootstrap_ev"]["reproduction_max_abs_diff_bps"])
    
    # Save results
    (HERE / "results_v5.json").write_text(
        json.dumps(_jsonable(v5), indent=1))
    print("Wrote results_v5.json")
    
    # Generate report
    report_mod.build_report_5(
        results_v4, depth_res, _jsonable(v5),
        HERE / "Quant_Bars_Lab_v5.pdf",
        HERE / "Quant_Bars_Lab_v5.md",
        HERE / "charts_v4")
    print("Wrote Quant_Bars_Lab_v5.pdf and Quant_Bars_Lab_v5.md")


if __name__ == "__main__":
    main()
