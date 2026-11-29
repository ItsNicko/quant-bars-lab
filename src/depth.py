"""
Depth Analyses for Quant Bars Lab v4.1
======================================

This module answers the second external review of v4. The review said:
- Microstructure was described instead of measured
- Models were basic and one arm underpowered
- Headline tests ran against a coin flip instead of the majority baseline

This module does the arithmetic:

1. ROLL (1984) IMPLIED SPREAD from consecutive trade price changes
   in regular hours, plus tick-level lag-1 return autocorrelation.

2. BOUNCE AND SAMPLING CURVE: lag-1 autocorrelation of returns
   aggregated over k consecutive trades (k = 1, 5, 10, 25, 50, 100, 250).

3. TRADE SIGN ERROR STRUCTURE on GME quote days: tick rule signs
   vs quote rule signs from prevailing IEX quote, plus zero tick share.

4. POOLED OOS PREDICTIONS from exact v4 walk-forward rerun (verified
   against results_v4.json), then McNemar tests and binomial tests
   of every model vs majority baseline on identical rows, Bonferroni
   across 32 model cells.

5. MINIMUM DETECTABLE EFFECTS at 80% power for imbalance and clock arms.

6. TAILORED BENCHMARKS under identical walk-forward: momentum rule,
   reversal rule, order flow logistic, and gradient boosting.

7. IMBALANCE BAR SENSITIVITY at 0.5x and 2x initial threshold.

8. BACKTEST COST REALISM: flat 3 bps vs half Roll spread + 1 bp.

Outputs depth_results.json and the v4.1 report. Does NOT change
results_v4.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2 as chi2_dist, norm
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score,
                             matthews_corrcoef, roc_auc_score)

HERE = Path(__file__).resolve().parent

# Add current directory and parent to path for imports
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab  # noqa: E402
import bars as bars_mod  # noqa: E402
import validate as val_mod  # noqa: E402
import experiment as exp_mod  # noqa: E402
import backtest as bt_mod  # noqa: E402
import report as report_mod  # noqa: E402

# Bar type names
BAR_TYPES = bars_mod.BAR_TYPES

# Model names
MODELS = ["Decision tree", "Random forest", "Logistic reg.",
          "Neural net"]

# Dates where we have quote data for signing validation
QUOTE_DATES = ["2026-11-20", "2026-11-24", "2026-11-25"]

# Aggregation block sizes for bounce analysis
AGG_KS = [1, 5, 10, 25, 50, 100, 250]

# Number of model cells for Bonferroni correction
# 4 models x 4 bar types x 2 symbols = 32
N_CELLS = 32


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


# ---------------------------------------------------------------- helpers
def regular_hours(trades):
    """
    Filter trades to regular trading hours (09:30-16:00 America/NY).

    Args:
        trades: DataFrame with timestamp column

    Returns:
        Filtered and sorted DataFrame
    """
    t = trades.sort_values("timestamp").reset_index(drop=True)

    # Convert to minutes since midnight
    mins = t["timestamp"].dt.hour * 60 + t["timestamp"].dt.minute

    # Keep only 9:30-16:00 (570 to 960 minutes)
    return t[(mins >= 570) & (mins < 960)].reset_index(drop=True)


def _day_groups(t):
    """Group trades by trading day (normalize removes time)."""
    return t.groupby(t["timestamp"].dt.normalize(), sort=True)


def _pooled_pairs(arrays):
    """
    Concatenate (x[:-1], x[1:]) pairs from a list of arrays.

    This pools lag-1 pairs across all days for autocorrelation.

    Args:
        arrays: List of arrays (one per day)

    Returns:
        (x_concatenated, y_concatenated) for pooled autocorrelation
    """
    xs, ys = [], []
    for a in arrays:
        a = np.asarray(a, dtype=float)
        if len(a) >= 2:
            xs.append(a[:-1])
            ys.append(a[1:])
    if not xs:
        return np.array([]), np.array([])
    return np.concatenate(xs), np.concatenate(ys)


# ---------------------------------------------------------------- 1 and 2: Roll and Bounce
def roll_and_bounce(trades):
    """
    Calculate Roll implied spread and aggregation curve for one symbol.

    ROLL SPREAD (1984): If trades bounce between bid and ask, consecutive
    price changes are negatively correlated. The implied spread is:
        S = 2 * sqrt(max(0, -Cov(dP_t, dP_{t-1})))
    This prices the bounce in trade prints.

    BOUNCE CHECK: If negative autocorrelation is from bid-ask bounce,
    it should decay as trades are summed into bigger blocks (bounce is
    a one-trade effect). We check autocorrelation at block sizes k.

    Args:
        trades: DataFrame with price, timestamp

    Returns:
        dict with Roll stats and aggregation curve
    """
    # Get regular hours trades only
    t = regular_hours(trades)

    # Collect price changes and log returns by day
    dp_by_day, r_by_day = [], []

    for _, g in _day_groups(t):
        p = g["price"].astype(float).values
        if len(p) >= 2:
            dp_by_day.append(np.diff(p))           # Price changes
            r_by_day.append(np.diff(np.log(p)))    # Log returns

    # Pool lag-1 pairs across days for price changes
    x, y = _pooled_pairs(dp_by_day)

    # Lag-1 autocovariance of price changes
    autocov = float(np.cov(x, y, ddof=1)[0, 1]) if len(x) > 2 else 0.0

    # Roll spread = 2 * sqrt(-autocov), floored at 0
    spread = 2.0 * float(np.sqrt(max(0.0, -autocov)))

    # Mean price for basis points conversion
    mean_price = float(t["price"].astype(float).mean())

    # Pool log return pairs for tick-level autocorrelation
    rx, ry = _pooled_pairs(r_by_day)
    tick_ac = float(np.corrcoef(rx, ry)[0, 1]) if len(rx) > 2 else 0.0

    # Aggregation curve: autocorrelation at different block sizes
    agg = {}
    for k in AGG_KS:
        blocks = []
        for r in r_by_day:
            nb = len(r) // k
            if nb >= 2:
                # Reshape into blocks of size k and sum
                blocks.append(r[:nb * k].reshape(nb, k).sum(axis=1))
        bx, by = _pooled_pairs(blocks)
        agg[str(k)] = {
            "autocorr": float(np.corrcoef(bx, by)[0, 1])
                        if len(bx) > 2 else 0.0,
            "n_blocks": int(sum(len(b) for b in blocks)),
            "n_pairs": int(len(bx)),
            "approx_se": float(1.0 / np.sqrt(len(bx)))
                         if len(bx) > 0 else 0.0,
        }

    return {
        "n_trades_regular_hours": int(len(t)),
        "n_days": int(t["timestamp"].dt.normalize().nunique()),
        "mean_price": mean_price,
        "lag1_autocov_dp": autocov,
        "roll_spread_dollars": spread,
        "roll_spread_bps": float(spread / mean_price * 10000),
        "tick_ret_autocorr1": tick_ac,
        "aggregation": agg,
    }


# ---------------------------------------------------------------- 3: Signing Analysis
def signing_analysis(gme_trades, quotes_path):
    """
    Compare tick rule signs vs quote rule signs for GME on quote days.

    Also calculates zero tick share for full GME sample.

    QUOTE RULE (ground truth when available):
    - Trade price > midpoint -> BUY (+1)
    - Trade price < midpoint -> SELL (-1)
    - Trade price == midpoint -> AMBIGUOUS (0)

    TICK RULE (our estimate):
    - Price up vs previous -> BUY
    - Price down vs previous -> SELL
    - Price same -> carry previous sign

    We compare them on quote days using integer arithmetic in
    ten-thousandths of a dollar to avoid floating point errors.
    """
    # Sign trades using tick rule
    signed = bars_mod.sign_trades(gme_trades)
    price = signed["price"].astype(float).values

    # Zero tick share: fraction with same price as previous
    zero_tick_share = float(np.mean(price[1:] == price[:-1]))

    # Load quote data
    q = pd.read_csv(quotes_path, parse_dates=["timestamp"])
    q["timestamp"] = pd.to_datetime(q["timestamp"], utc=True) \
        .dt.tz_convert("America/New_York").dt.tz_localize(None)
    q = q[(q["bid"] > 0) & (q["ask"] > 0) & (q["ask"] >= q["bid"])] \
        .sort_values("timestamp").reset_index(drop=True)

    # Filter to quote days and regular hours
    day = signed[signed["timestamp"].dt.strftime("%Y-%m-%d")
                 .isin(QUOTE_DATES)].copy()
    mins = day["timestamp"].dt.hour * 60 + day["timestamp"].dt.minute
    day = day[(mins >= 570) & (mins < 960)].copy()
    day["date"] = day["timestamp"].dt.normalize()
    q["date"] = q["timestamp"].dt.normalize()

    # Merge each trade with PREVAILING quote (strictly before trade)
    merged = pd.merge_asof(
        day.sort_values("timestamp"),
        q[["timestamp", "date", "bid", "ask"]],
        on="timestamp", by="date", direction="backward",
        allow_exact_matches=False)
    matched_mask = merged["bid"].notna()
    matched = merged[matched_mask].copy()

    # Integer arithmetic in ten-thousandths of a dollar
    # Avoids floating point errors at midpoint
    pc = np.round(matched["price"].astype(float).values * 10000).astype(np.int64)
    bc = np.round(matched["bid"].astype(float).values * 10000).astype(np.int64)
    ac = np.round(matched["ask"].astype(float).values * 10000).astype(np.int64)

    # Quote rule sign: +1 above mid, -1 below mid, 0 at mid
    quote_sign = np.sign(2 * pc - (bc + ac)).astype(float)
    tick_sign = matched["sign"].astype(float).values
    size = matched["size"].astype(float).values

    # Definite signs (not at midpoint)
    definite = quote_sign != 0
    agree = definite & (tick_sign == quote_sign)
    disagree = definite & (tick_sign != quote_sign)
    n_def = int(definite.sum())

    # Quoted spread stats
    quoted_spread = (q["ask"] - q["bid"]).astype(float)
    q_mid = (q["ask"] + q["bid"]).astype(float) / 2.0

    return {
        "quote_days": QUOTE_DATES,
        "n_quotes": int(len(q)),
        "quoted_spread_median_bps": float(
            (quoted_spread / q_mid).median() * 10000),
        "quoted_spread_mean_bps": float(
            (quoted_spread / q_mid).mean() * 10000),
        "n_trades_on_quote_days": int(len(day)),
        "n_matched": int(matched_mask.sum()),
        "matched_share": float(matched_mask.mean()),
        "n_ambiguous_at_midpoint": int((quote_sign == 0).sum()),
        "ambiguous_share_of_matched": float(
            (quote_sign == 0).mean()) if len(matched) else 0.0,
        "n_definite": n_def,
        "agreement_rate": float(agree.sum() / n_def) if n_def else 0.0,
        "disagreement_rate": float(disagree.sum() / n_def)
                             if n_def else 0.0,
        "flipped_volume_share": float(
            size[disagree].sum() / size[definite].sum())
            if n_def and size[definite].sum() > 0 else 0.0,
        "zero_tick_share_full_gme": zero_tick_share,
        "zero_tick_count_full_gme": int(
            (price[1:] == price[:-1]).sum()),
        "n_trades_full_gme": int(len(signed)),
    }


# ---------------------------------------------------------------- 4 and 6: Baseline Tests and Benchmarks
def _fold_iter(n):
    """
    Generate fold indices for walk-forward validation.

    Yields (fold_number, train_slice, test_slice) tuples.
    """
    edges = np.linspace(0, n, exp_mod.N_TEST_FOLDS + 2).astype(int)
    for fold in range(1, exp_mod.N_TEST_FOLDS + 1):
        tr = slice(0, edges[fold] - exp_mod.LABEL_HORIZON)
        te = slice(edges[fold] + exp_mod.EMBARGO,
                   edges[fold + 1])
        if te.start >= te.stop or tr.stop <= 0:
            continue
        yield fold, tr, te


def dump_models(data):
    """
    Get pooled predictions from walk-forward for all models.

    Runs the IDENTICAL walk-forward as experiment.py and returns
    (y_true, prob) for each model plus majority baseline.

    Used for McNemar tests and benchmarks.
    """
    X = data[exp_mod.FEATS].values.astype(float)
    y = data["y"].values.astype(int)
    pooled_prob, pooled_true = {}, {}

    for _fold, tr, te in _fold_iter(len(X)):
        # Standardize on training fold
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        ytr, yte = y[tr], y[te]

        # Majority baseline
        maj = 1.0 if ytr.mean() >= 0.5 else 0.0
        pooled_prob.setdefault("Majority baseline", []).append(
            np.full(len(yte), maj))
        pooled_true.setdefault("Majority baseline", []).append(yte)

        # Each model
        for name, make in lab.MODELS.items():
            kind, model = make()
            prob = lab._fit_predict(kind, model, Xtr, ytr, Xte)
            pooled_prob.setdefault(name, []).append(prob)
            pooled_true.setdefault(name, []).append(yte)

    # Concatenate across folds
    return {name: (np.concatenate(pooled_true[name]),
                   np.concatenate(probs))
            for name, probs in pooled_prob.items()}


def _metrics_ps(y_true, pred, score):
    """
    Calculate metrics including probability scores.
    """
    y_true = np.asarray(y_true, dtype=int)
    pred = np.asarray(pred, dtype=int)
    score = np.asarray(score, dtype=float)
    n = len(y_true)
    acc = float((pred == y_true).mean())
    half = 1.96 * np.sqrt(acc * (1 - acc) / n)
    return {
        "n": int(n),
        "accuracy": acc,
        "accuracy_ci95": [max(0.0, acc - half),
                          min(1.0, acc + half)],
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, pred)),
        "mcc": float(matthews_corrcoef(y_true, pred)) if n > 1
               else 0.0,
        "auc": float(roc_auc_score(y_true, score))
               if len(np.unique(y_true)) == 2 else None,
    }


def vs_baseline(y_true, pred_model, pred_base):
    """
    McNemar test and binomial test vs baseline on IDENTICAL rows.

    McNemar: chi-square with continuity correction on discordant pairs
    b = model right, baseline wrong
    c = baseline right, model wrong
    stat = (|b - c| - 1)^2 / (b + c) ~ chi2(1)

    Binomial: two-sided test of model accuracy vs baseline rate
    """
    y_true = np.asarray(y_true, dtype=int)
    pred_model = np.asarray(pred_model, dtype=int)
    pred_base = np.asarray(pred_base, dtype=int)

    base_acc = float((pred_base == y_true).mean())

    # Discordant pairs
    b = int(((pred_model == y_true) & (pred_base != y_true)).sum())
    c = int(((pred_model != y_true) & (pred_base == y_true)).sum())

    if b + c > 0:
        stat = (abs(b - c) - 1) ** 2 / (b + c)
        p = float(chi2_dist.sf(stat, 1))
    else:
        stat, p = 0.0, 1.0

    # Binomial test vs baseline rate
    correct = int((pred_model == y_true).sum())
    binom_p = float(binomtest(correct, len(y_true), base_acc,
                              alternative="two-sided").pvalue)

    return {
        "baseline_accuracy": base_acc,
        "mcnemar_b_model_only": b,
        "mcnemar_c_baseline_only": c,
        "mcnemar_chi2_cc": float(stat),
        "mcnemar_p": p,
        "binom_p_vs_baseline_rate": binom_p,
    }


def baseline_tests(dumps_by_symbol, results_v4):
    """
    Per-cell tests against baseline with Bonferroni correction.

    Also verifies rerun reproduces v4 results (max accuracy diff < 5e-5).
    """
    out = {}
    max_diff = 0.0
    survivors, raw_wins = [], []

    for symbol, by_bt in dumps_by_symbol.items():
        out[symbol] = {}
        for bt, dump in by_bt.items():
            out[symbol][bt] = {}
            y_base, prob_base = dump["Majority baseline"]
            pred_base = (prob_base > 0.5).astype(int)
            ref = results_v4["symbols"][symbol]["results"][bt]

            for name in MODELS:
                y, prob = dump[name]
                pred = (prob > 0.5).astype(int)
                acc = float((pred == y).mean())
                ref_acc = ref["models"][name]["accuracy"]
                max_diff = max(max_diff, abs(acc - ref_acc))

                if len(y) != ref["models"][name]["n"]:
                    raise ValueError(
                        f"row count mismatch {symbol} {bt} {name}")

                t = vs_baseline(y, pred, pred_base)
                t["accuracy"] = acc
                t["n"] = int(len(y))
                t["mcnemar_p_bonferroni"] = float(
                    min(1.0, t["mcnemar_p"] * N_CELLS))
                out[symbol][bt][name] = t

                cell = f"{symbol} {bt} {name}"
                if acc > t["baseline_accuracy"] and t["mcnemar_p"] < 0.05:
                    raw_wins.append(cell)
                if acc > t["baseline_accuracy"] \
                        and t["mcnemar_p_bonferroni"] < 0.05:
                    survivors.append(cell)

    return out, {"max_abs_accuracy_diff_vs_v4": float(max_diff),
                 "verified": bool(max_diff < 5e-5),
                 "n_cells": N_CELLS,
                 "raw_mcnemar_wins": raw_wins,
                 "bonferroni_survivors": survivors,
                 "bonferroni_survivor_count": len(survivors)}


# ---------------------------------------------------------------- 5: Power Analysis
def power_mde(n, baseline):
    """
    Minimum detectable effect at 80% power, two-sided 5% test.

    Uses two-proportion normal approximation:
    MDE = (z_0.975 + z_0.80) * sqrt(2 * p * (1-p) / n)

    z_0.975 = 1.960, z_0.80 = 0.842
    """
    z = float(norm.ppf(0.975) + norm.ppf(0.80))
    mde = z * float(np.sqrt(2 * baseline * (1 - baseline) / n))
    return {"n": int(n), "baseline": float(baseline),
            "mde_accuracy_points": float(mde * 100)}


# ---------------------------------------------------------------- 6: Benchmarks
FLOW_FEATS = ["flow_ratio_1", "flow_ratio_5", "flow_ratio_2"]
GBM_PARAMS = {"max_iter": 200, "learning_rate": 0.06,
              "max_leaf_nodes": 31, "random_state": 7}


def make_flow_dataset(bars):
    """
    Create dataset with order flow features.

    Features:
      flow_ratio_1: previous bar's signed volume / volume
      flow_ratio_5: signed vol sum 5 bars / vol sum 5 bars
      flow_ratio_2: signed volume ratio two bars back
    """
    b = bars.copy()
    ratio = b["signed_volume"] / b["volume"]
    b["flow_ratio_1"] = ratio.shift(1)
    b["flow_ratio_5"] = (
        b["signed_volume"].rolling(5).sum()
        / b["volume"].rolling(5).sum()).shift(1)
    b["flow_ratio_2"] = ratio.shift(2)
    return lab.make_dataset(b)


def dump_benchmarks(bars):
    """
    Run benchmarks on identical folds as standard models.

    Benchmarks:
    - Momentum rule: predict same direction as prev_ret
    - Reversal rule: predict opposite direction
    - Order-flow logistic: logistic regression on flow features
    - Gradient boosting: HistGradientBoostingClassifier
    """
    data = lab.make_dataset(bars)
    flow = make_flow_dataset(bars)

    if len(flow) != len(data) or not np.array_equal(
            flow["y"].values, data["y"].values):
        raise ValueError("flow dataset rows do not align with "
                         "the standard dataset")

    X = data[exp_mod.FEATS].values.astype(float)
    XF = flow[FLOW_FEATS].values.astype(float)
    y = data["y"].values.astype(int)
    prev_ret = data["prev_ret"].values.astype(float)

    pooled = {}
    base_true, base_pred = [], []

    for _fold, tr, te in _fold_iter(len(X)):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        ytr, yte = y[tr], y[te]

        # Majority baseline
        maj = 1 if ytr.mean() >= 0.5 else 0
        base_true.append(yte)
        base_pred.append(np.full(len(yte), maj))

        # Momentum and reversal rules
        sd_ret = float(prev_ret[tr].std()) or 1.0
        score_mom = prev_ret[te]

        # Order flow logistic
        muf, sdf = XF[tr].mean(0), XF[tr].std(0) + 1e-9
        lr = LogisticRegression(max_iter=1000)
        lr.fit((XF[tr] - muf) / sdf, ytr)
        prob_flow = lr.predict_proba((XF[te] - muf) / sdf)[:, 1]

        # Gradient boosting
        gbm = HistGradientBoostingClassifier(**GBM_PARAMS)
        gbm.fit(Xtr, ytr)
        prob_gbm = gbm.predict_proba(Xte)[:, 1]

        # Package predictions
        fold_out = {
            "Momentum rule": (expit(score_mom / sd_ret),
                              score_mom),
            "Reversal rule": (expit(-score_mom / sd_ret),
                              -score_mom),
            "Order-flow logistic": (prob_flow, prob_flow),
            "Gradient boosting": (prob_gbm, prob_gbm),
        }

        for name, (prob, score) in fold_out.items():
            pooled.setdefault(name, []).append(
                (yte, (prob > 0.5).astype(int), score))

    y_base = np.concatenate(base_true)
    pred_base = np.concatenate(base_pred)

    out = {}
    for name, parts in pooled.items():
        yt = np.concatenate([p[0] for p in parts])
        pr = np.concatenate([p[1] for p in parts])
        sc = np.concatenate([p[2] for p in parts])
        m = _metrics_ps(yt, pr, sc)
        m.update(vs_baseline(yt, pr, pred_base))
        out[name] = m

    return out


# ---------------------------------------------------------------- 7: Imbalance Sensitivity
def imbalance_sensitivity(gme_trades, results_v4, dump_1x):
    """
    Test imbalance bars at 0.5x and 2x initial threshold.

    The 1x row comes from the verified v4 rerun.
    """
    rows = {}
    gme_ref = results_v4["symbols"]["GME"]

    for scale in (0.5, 2.0):
        bars_dict, _cal = bars_mod.build_bars(
            gme_trades, thresh_scale=scale)
        imb = bars_dict["Imbalance"]
        dump = dump_models(lab.make_dataset(imb))
        yb, pb = dump["Majority baseline"]
        pred_b = (pb > 0.5).astype(int)
        best_name, best = None, None

        for name in MODELS:
            y, prob = dump[name]
            pred = (prob > 0.5).astype(int)
            m = _metrics_ps(y, pred, prob)
            if best is None or m["accuracy"] > best[0]["accuracy"]:
                best_name, best = name, (m, vs_baseline(
                    y, pred, pred_b))

        rows[f"{scale:.1f}x"] = {
            "scale": scale,
            "n_bars": int(len(imb)),
            "lag1_autocorr_ret": val_mod.lag1_autocorr(
                imb["ret"].values),
            "best_model": best_name,
            "best_accuracy": best[0]["accuracy"],
            "best_accuracy_ci95": best[0]["accuracy_ci95"],
            "n": best[0]["n"],
            **{k: best[1][k] for k in (
                "baseline_accuracy", "mcnemar_p",
                "mcnemar_b_model_only", "mcnemar_c_baseline_only")},
        }

    # 1x from verified rerun
    yb, pb = dump_1x["Majority baseline"]
    pred_b = (pb > 0.5).astype(int)
    best_name, best = None, None
    for name in MODELS:
        y, prob = dump_1x[name]
        pred = (prob > 0.5).astype(int)
        m = _metrics_ps(y, pred, prob)
        if best is None or m["accuracy"] > best[0]["accuracy"]:
            best_name, best = name, (m, vs_baseline(y, pred, pred_b))

    rows["1.0x"] = {
        "scale": 1.0,
        "n_bars": int(gme_ref["calibration"]["bar_counts"]
                      ["Imbalance"]),
        "lag1_autocorr_ret": float(gme_ref["validation"]
                                     ["Imbalance"]
                                     ["lag1_autocorr_ret"]),
        "best_model": best_name,
        "best_accuracy": best[0]["accuracy"],
        "best_accuracy_ci95": best[0]["accuracy_ci95"],
        "n": best[0]["n"],
        **{k: best[1][k] for k in (
            "baseline_accuracy", "mcnemar_p",
            "mcnemar_b_model_only", "mcnemar_c_baseline_only")},
    }
    return rows


# ---------------------------------------------------------------- 8: Backtest Costs
def backtest_costs(gme_bars_dict, results_v4, roll_gme_bps):
    """
    Backtest GME clock and dollar bars under two cost models:
    1. Flat 3 bps per position change
    2. Half Roll spread + 1 bp slippage
    """
    spread_cost_bps = roll_gme_bps / 2.0 + 1.0
    out = {"roll_spread_bps_gme": float(roll_gme_bps),
           "spread_cost_bps_per_change": float(spread_cost_bps),
           "flat_cost_bps_per_change": 3.0, "bars": {}}
    max_diff = 0.0

    try:
        for bt in ["Clock (1-min)", "Dollar"]:
            entry = {}
            for label, cost in (
                    ("flat_3bps", 0.0003),
                    ("roll_spread", spread_cost_bps / 10000.0)):
                bt_mod.COST_PER_CHANGE = cost
                res = bt_mod.backtest(gme_bars_dict[bt],
                                      "Random forest")
                entry[label] = {
                    key: {
                        "net_edge_bps_per_traded_bar":
                            r["net_edge_bps_per_traded_bar"],
                        "n_traded_bars": r["n_traded_bars"],
                        "n_position_changes":
                            r["n_position_changes"],
                        "total_return": r["total_return"],
                        "win_rate": r["win_rate"],
                    } for key, r in res["thresholds"].items()}

                # Verify flat cost reproduces v4 exactly
                if label == "flat_3bps":
                    ref = results_v4["symbols"]["GME"]["backtest"][
                        bt]["thresholds"]
                    for key, r in res["thresholds"].items():
                        max_diff = max(max_diff, abs(
                            r["net_edge_bps_per_traded_bar"]
                            - ref[key]["net_edge_bps_per_traded_bar"]))

            out["bars"][bt] = entry
    finally:
        bt_mod.COST_PER_CHANGE = 0.0003

    out["flat_reproduction_max_abs_diff"] = float(max_diff)
    return out


# ---------------------------------------------------------------- main
def main():
    """Main function: run all depth analyses and save results."""
    # Load trades and previous results
    trades_by_symbol = report_mod.load_trades(HERE / "data_ticks")
    results_v4 = json.loads((HERE / "results_v4.json").read_text())
    depth = {}

    # 1. Roll and bounce for each symbol
    depth["roll"] = {}
    depth["bounce_aggregation"] = {}
    for symbol, trades in trades_by_symbol.items():
        rb = roll_and_bounce(trades)
        depth["roll"][symbol] = {
            k: rb[k] for k in (
                "n_trades_regular_hours", "n_days", "mean_price",
                "lag1_autocov_dp", "roll_spread_dollars",
                "roll_spread_bps", "tick_ret_autocorr1")}
        depth["bounce_aggregation"][symbol] = rb["aggregation"]

    # 2. Signing analysis for GME (skip if quote file missing)
    quotes_path = HERE / "data_ticks" / "gme_quotes_signing.csv"
    if quotes_path.exists():
        depth["signing"] = signing_analysis(
            trades_by_symbol["GME"], quotes_path)
    else:
        print("Skipping signing analysis: quote file not found")
        depth["signing"] = {}

    # 3. & 6. Baseline tests and benchmarks
    dumps, benchmarks = {}, {}
    bars_by_symbol = {}
    for symbol, trades in trades_by_symbol.items():
        bars_dict, _cal = bars_mod.build_bars(trades)
        bars_by_symbol[symbol] = bars_dict
        dumps[symbol] = {}
        benchmarks[symbol] = {}
        for bt in BAR_TYPES:
            dumps[symbol][bt] = dump_models(
                lab.make_dataset(bars_dict[bt]))
            benchmarks[symbol][bt] = dump_benchmarks(
                bars_dict[bt])

    tests, verification = baseline_tests(dumps, results_v4)
    depth["baseline_tests"] = tests
    depth["verification"] = verification
    depth["benchmarks"] = benchmarks
    print("verification:", verification)

    # 5. Power analysis
    gme_res = results_v4["symbols"]["GME"]["results"]
    depth["power"] = {
        "imbalance_gme": power_mde(
            gme_res["Imbalance"]["models"]["Random forest"]["n"],
            gme_res["Imbalance"]["models"]["Majority baseline"]
            ["accuracy"]),
        "clock_gme": power_mde(
            gme_res["Clock (1-min)"]["models"]["Random forest"]
            ["n"],
            gme_res["Clock (1-min)"]["models"]["Majority baseline"]
            ["accuracy"]),
    }

    # 7. Imbalance sensitivity
    depth["imbalance_sensitivity"] = imbalance_sensitivity(
        trades_by_symbol["GME"], results_v4, dumps["GME"]
        ["Imbalance"])

    # 8. Backtest costs
    depth["backtest_costs"] = backtest_costs(
        bars_by_symbol["GME"], results_v4,
        depth["roll"]["GME"]["roll_spread_bps"])
    print("backtest flat reproduction max diff:",
          depth["backtest_costs"]["flat_reproduction_max_abs_diff"])

    # Save results
    (HERE / "depth_results.json").write_text(
        json.dumps(_jsonable(depth), indent=1))
    print("Wrote depth_results.json")

    # Generate report
    report_mod.build_report_41(
        results_v4, _jsonable(depth),
        HERE / "Quant_Bars_Lab_v4_1.pdf",
        HERE / "Quant_Bars_Lab_v4_1.md",
        HERE / "charts_v4")
    print("Wrote Quant_Bars_Lab_v4_1.pdf and "
          "Quant_Bars_Lab_v4_1.md")


if __name__ == "__main__":
    main()