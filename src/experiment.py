"""
Walk-Forward Experiment for Quant Bars Lab
==========================================

This is the MAIN experiment runner. It takes bars, builds features/labels,
runs walk-forward validation, and evaluates models.

KEY PRINCIPLE: SAME CODE AS v3
==============================
We deliberately use the EXACT same features, models, hyperparameters,
and leakage guards as v3 (lab.py in parent folder). Only the DATA
changes: from pseudo-ticks to real trades. This makes the two runs
directly comparable.

FEATURES (from lab.FEATS, all lagged 1 bar - NO LOOK-AHEAD):
============================================================
- prev_ret:    previous bar's log return
- prev_ret2:   log return two bars back
- prev_ret5:   mean log return over previous 5 bars
- prev_vol:    log(1 + previous bar's volume in shares)
- prev_ticks:  previous bar's trade count
- prev_rvol:   std of log returns over previous 5 bars (realized vol)

LABEL:
======
1 if next bar's log return > 0 (up), 0 if <= 0 (down).
Simple binary classification: "will the next bar go up?"

WALK-FORWARD VALIDATION (why not random split?):
================================================
Time series CANNOT use random train/test split - that leaks future
into past. Instead:

- 4 test folds over expanding windows
- Fold 1: Train [0...t1], Test [t1+5...t2]
- Fold 2: Train [0...t2], Test [t2+5...t3]
- Fold 3: Train [0...t3], Test [t3+5...t4]
- Fold 4: Train [0...t4], Test [t4+5...end]

At each boundary:
- Last training row PURGED (its label uses first test bar's return)
- First 5 test rows EMBARGOED (their features use training bars)
- Features standardized on TRAINING fold only (no leakage!)

METRICS (pooled across 4 folds):
================================
- Accuracy, Balanced Accuracy, Precision, Recall, MCC, AUC
- Majority baseline accuracy on SAME test rows
- One-sided binomial p-value vs 50% coin flip
- 95% CI on accuracy (normal approximation: ±1.96√(acc(1-acc)/n))

FOUR MODELS (no tuning - fair fight):
=====================================
1. Decision Tree: hand-rolled, max_depth=3
2. Random Forest: sklearn, 200 trees, max_depth=4, min_samples_leaf=20
3. Logistic Regression: sklearn, max_iter=1000, C=1.0
4. Neural Net: hand-rolled MLP, 1 hidden layer, 16 tanh units, Adam lr=0.01, 300 epochs
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (balanced_accuracy_score, matthews_corrcoef,
                             precision_score, recall_score,
                             roc_auc_score)

# This file's directory
HERE = Path(__file__).resolve().parent

# Add parent directory to path so we can import lab.py (v3 pipeline)
sys.path.insert(0, str(HERE.parent))
import lab  # noqa: E402  (v3 pipeline: FEATS, MODELS, make_dataset)

# Import constants from lab.py so we stay consistent with v3
FEATS = lab.FEATS
LOOKBACK = lab.LOOKBACK            # 5 bars for feature windows
LABEL_HORIZON = lab.LABEL_HORIZON  # 1 bar ahead
N_TEST_FOLDS = 4
EMBARGO = LOOKBACK                 # Skip 5 rows at fold boundary

# Model descriptions (copied from v3 for reproducibility)
MODEL_HYPERPARAMETERS = {
    "Decision tree": "hand rolled in lab.py: max_depth=3, a node "
                     "becomes a leaf below 30 rows or on a pure "
                     "label, split candidates are the 0.1 to 0.9 "
                     "quantiles of each feature, a split needs at "
                     "least 15 rows on each side",
    "Random forest": "sklearn RandomForestClassifier: "
                     "n_estimators=200, max_depth=4, "
                     "min_samples_leaf=20, random_state=7",
    "Logistic reg.": "sklearn LogisticRegression: max_iter=1000, "
                     "default C=1.0 and lbfgs solver",
    "Neural net": "hand rolled MLP in lab.py: one hidden layer of "
                  "16 tanh units, Adam (lr=0.01, beta1=0.9, "
                  "beta2=0.999), 300 epochs, seed 0",
}

# Human-readable feature definitions
FEATURE_DEFINITIONS = {
    "prev_ret": "log return of the previous bar",
    "prev_ret2": "log return two bars back",
    "prev_ret5": "mean log return over the previous 5 bars",
    "prev_vol": "log of one plus the previous bar's volume in shares",
    "prev_ticks": "trade count of the previous bar",
    "prev_rvol": "standard deviation of log returns over the "
                 "previous 5 bars",
}


def _metrics(y_true, prob):
    """
    Calculate all metrics for a model's predictions.

    Args:
        y_true: Actual labels (0 or 1)
        prob: Predicted probabilities of class 1 (up)

    Returns:
        Dict with all metrics including 95% CI and binomial p-value
    """
    y_true = np.asarray(y_true, dtype=int)
    prob = np.asarray(prob, dtype=float)

    # Convert probabilities to predictions at 0.5 threshold
    pred = (prob > 0.5).astype(int)

    n = len(y_true)
    correct = int((pred == y_true).sum())
    acc = correct / n

    # 95% CI using normal approximation
    # Formula: accuracy ± 1.96 * sqrt(accuracy * (1-accuracy) / n)
    half = 1.96 * np.sqrt(acc * (1 - acc) / n)

    return {
        "n": int(n),
        "correct": correct,
        "accuracy": float(acc),
        "accuracy_ci95": [float(max(0.0, acc - half)),
                          float(min(1.0, acc + half))],
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred,
                                           zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred)) if n > 1 else 0.0,
        "auc": float(roc_auc_score(y_true, prob))
               if len(np.unique(y_true)) == 2 else None,
        "binom_pvalue_vs_0.5": float(binomtest(
            correct, n, 0.5, alternative="greater").pvalue),
    }


def walk_forward_metrics(data, n_test_folds=N_TEST_FOLDS,
                         embargo=EMBARGO):
    """
    Run walk-forward validation with expanding windows.

    This is the core experiment function. It:
    1. Splits data into expanding training windows and test folds
    2. Standardizes features on training data ONLY (prevents leakage)
    3. Trains each model on training fold
    4. Evaluates on test fold
    5. Pools results across all folds

    Args:
        data: DataFrame from lab.make_dataset (features + labels + timestamps)
        n_test_folds: Number of test folds (default 4)
        embargo: Rows to skip at fold boundary (default 5)

    Returns:
        Tuple of (pooled_metrics, fold_detail, fold_dates)
        - pooled_metrics: {model_name: {metric: value}} across all folds
        - fold_detail: list of {fold, model, metrics} for per-fold inspection
        - fold_dates: list of {fold, train_start, train_end, test_start, test_end}
    """
    # Extract features (X), labels (y), and timestamps
    X = data[FEATS].values.astype(float)
    y = data["y"].values.astype(int)
    times = data["end_time"].values if "end_time" in data else None
    n = len(X)

    # Create fold boundaries - equally spaced indices
    # n_test_folds + 2 because we need boundaries for train AND test
    # e.g., 4 folds -> 6 edges: [0, e1, e2, e3, e4, n]
    edges = np.linspace(0, n, n_test_folds + 2).astype(int)

    # Storage for pooling across folds
    pooled_prob, pooled_true = {}, {}
    fold_rows, fold_dates = [], []

    # Loop through each test fold
    for fold in range(1, n_test_folds + 1):
        # Training: from start to fold boundary (minus label horizon)
        tr = slice(0, edges[fold] - LABEL_HORIZON)

        # Test: after embargo period to next boundary
        te = slice(edges[fold] + embargo, edges[fold + 1])

        # Skip if not enough data
        if te.start >= te.stop or tr.stop <= 0:
            continue

        # CRITICAL: Standardize on TRAINING data only!
        # This prevents look-ahead bias (using future stats to normalize)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        ytr, yte = y[tr], y[te]

        # Majority baseline: predict the majority class from training
        maj = 1.0 if ytr.mean() >= 0.5 else 0.0

        # Record fold date ranges for reporting
        dates = {"fold": fold}
        if times is not None:
            dates["train_start"] = str(pd.Timestamp(times[tr.start]))
            dates["train_end"] = str(pd.Timestamp(times[tr.stop - 1]))
            dates["test_start"] = str(pd.Timestamp(times[te.start]))
            dates["test_end"] = str(pd.Timestamp(times[te.stop - 1]))
        fold_dates.append(dates)

        # Evaluate majority baseline
        base = _metrics(yte, np.full(len(yte), maj))
        fold_rows.append({"fold": fold, "model": "Majority baseline",
                          **base})
        pooled_prob.setdefault("Majority baseline", []).append(
            np.full(len(yte), maj))
        pooled_true.setdefault("Majority baseline", []).append(yte)

        # Evaluate each model
        for name, make in lab.MODELS.items():
            kind, model = make()
            prob = lab._fit_predict(kind, model, Xtr, ytr, Xte)
            m = _metrics(yte, prob)
            fold_rows.append({"fold": fold, "model": name, **m})
            pooled_prob.setdefault(name, []).append(prob)
            pooled_true.setdefault(name, []).append(yte)

    # Pool results across all folds
    out = {}
    for name, probs in pooled_prob.items():
        m = _metrics(np.concatenate(pooled_true[name]),
                     np.concatenate(probs))
        out[name] = m

    # Add majority baseline accuracy for easy comparison
    base_acc = out["Majority baseline"]["accuracy"]
    for name, m in out.items():
        m["majority_baseline_accuracy"] = float(base_acc)

    return out, fold_rows, fold_dates


def run_experiment(bars_dict):
    """
    Run walk-forward experiment for every bar type.

    Args:
        bars_dict: {bar_type_name: bars_DataFrame}

    Returns:
        Tuple of (results, fold_detail) keyed by bar type
        - results: {bar_type: {n_bars, n_scored, models: {model: metrics}}}
        - fold_detail: {bar_type: list of {fold, model, metrics}}
    """
    results, fold_detail = {}, {}

    for bar_type, bars in bars_dict.items():
        # Create dataset with features and labels using v3's make_dataset
        data = lab.make_dataset(bars)

        # Run walk-forward validation
        metrics, fold_rows, fold_dates = walk_forward_metrics(data)

        # Store results
        results[bar_type] = {
            "n_bars": int(len(bars)),
            "n_scored": int(len(data)),
            "models": metrics,
            "fold_dates": fold_dates,
        }
        fold_detail[bar_type] = fold_rows

    return results, fold_detail