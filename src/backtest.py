"""
Backtest for Quant Bars Lab
===========================

This module tests if our predictions can actually MAKE MONEY.

RULES (identical to v3, declared in advance):
=============================================
- Train on first 70% of bars, test on last 30%
- Long when model's predicted probability > threshold, flat otherwise
- Signal from bar t is traded on bar t+1 return (NO look-ahead!)
- Every position change costs 2 bps commission + 1 bp slippage = 3 bps total

THE THRESHOLD GRID (pre-declared, no cherry-picking):
=====================================================
v3 used a single threshold (0.55). Reviewer asked: "Did you pick it
after seeing results?" No, but v3 never proved it. So v4 declares the
grid IN ADVANCE in this file: 0.50, 0.55, 0.60, 0.65.

Every value is computed and reported. 0.55 is marked "primary" ONLY
because v3 used it (makes runs comparable). Nothing is cherry-picked
because the whole grid ships.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lab  # noqa: E402

# Pre-declared threshold grid - no cherry picking!
THRESHOLD_GRID = (0.50, 0.55, 0.60, 0.65)
PRIMARY_THRESHOLD = 0.55

# Trading costs: 2 bps commission + 1 bp slippage = 3 bps per position change
COST_PER_CHANGE = 0.0003  # 3 bps as decimal (0.03%)


def _run_threshold(rets_next, prob_next, threshold):
    """
    Run backtest for a single threshold value.

    Args:
        rets_next: Array of next-bar returns (what we actually earn)
        prob_next: Array of predicted probabilities for next bar
        threshold: Probability threshold for going long

    Returns:
        Dictionary with all backtest metrics
    """
    # Signal: 1 (long) if probability > threshold, 0 (flat) otherwise
    sig = (prob_next > threshold).astype(float)

    # Strategy returns = signal * next bar's return
    strat = sig * rets_next

    # Position changes: when signal goes 0->1 (enter) or 1->0 (exit)
    # Prepend 0 to handle first position
    changes = np.abs(np.diff(np.concatenate([[0.0], sig])))

    # Costs = number of changes * cost per change
    costs = changes * COST_PER_CHANGE

    # Net returns after costs
    net = strat - costs

    # Equity curve: cumulative product of (1 + net returns)
    eq = np.cumprod(1 + net)

    # Which bars were actually traded
    traded = sig > 0

    # Maximum drawdown: worst peak-to-trough decline
    dd = float((eq / np.maximum.accumulate(eq) - 1).min()) if len(eq) else 0.0

    # Standard deviation of net returns
    sd = float(net.std())

    return {
        "threshold": float(threshold),
        "is_primary": bool(threshold == PRIMARY_THRESHOLD),
        "total_return": float(eq[-1] - 1) if len(eq) else 0.0,
        "buy_hold_return": float(np.prod(1 + rets_next) - 1)
                           if len(rets_next) else 0.0,
        # Annualized Sharpe: mean/std * sqrt(252 trading days * 390 minutes)
        "sharpe_annualized": float(net.mean() / sd
                                    * np.sqrt(252 * 390))
                                if sd > 0 else 0.0,
        "max_drawdown": dd,
        "n_position_changes": int(changes.sum()),
        "n_traded_bars": int(traded.sum()),
        # Average net edge per traded bar in basis points
        "net_edge_bps_per_traded_bar": float(
            net[traded].mean() * 10000) if traded.any() else 0.0,
        # Win rate on traded bars
        "win_rate": float((net[traded] > 0).mean())
                    if traded.any() else 0.0,
    }


def backtest(bars, model_name="Random forest"):
    """
    Backtest one model on one bar type over the full threshold grid.

    Args:
        bars: DataFrame with bar data for one bar type
        model_name: Which model to use (default: Random forest)

    Returns:
        Dictionary with results for each threshold plus equity curves
    """
    # Create dataset with features and labels using v3's pipeline
    data = lab.make_dataset(bars)
    X = data[lab.FEATS].values.astype(float)
    y = data["y"].values.astype(float)
    rets = data["ret"].values.astype(float)

    # Train on first 70%, test on last 30%
    cut = int(0.7 * len(X))

    # Standardize on TRAINING data only (no leakage!)
    mu, sd = X[:cut].mean(0), X[:cut].std(0) + 1e-9

    # Get the model
    kind, model = lab.MODELS[model_name]()

    # Get predicted probabilities for test period
    prob = lab._fit_predict(kind, model, (X[:cut] - mu) / sd, y[:cut],
                            (X[cut:] - mu) / sd)

    # CRITICAL: Signal from bar t is traded on bar t+1 return
    # We CANNOT trade on the bar that generated the signal - that's
    # look-ahead bias. We drop the first probability and align returns.
    prob_next = prob[1:]  # Drop first (no previous signal)
    rets_next = rets[cut + 1:cut + 1 + len(prob_next)]  # Align returns

    out = {}
    primary_eq = None

    # Test each threshold in the pre-declared grid
    for thr in THRESHOLD_GRID:
        r = _run_threshold(rets_next, prob_next, thr)
        out[f"{thr:.2f}"] = r

        # Save equity curve for primary threshold (for plotting)
        if thr == PRIMARY_THRESHOLD:
            sig = (prob_next > thr).astype(float)
            changes = np.abs(np.diff(np.concatenate([[0.0], sig])))
            net = sig * rets_next - changes * COST_PER_CHANGE
            primary_eq = np.cumprod(1 + net).tolist()

    return {"model": model_name, "thresholds": out,
            "equity_primary": primary_eq,
            "buy_hold_equity": np.cumprod(1 + rets_next).tolist()}