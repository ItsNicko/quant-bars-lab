"""
End to end self-test of the v4 pipeline on SYNTHETIC data.

This file exists to check the code, nothing more. It generates a
fake trade stream (a random walk with bursty trade intensity),
runs bars, validation, the walk-forward experiment, and the
backtest on it, asserts the machinery works, and renders a sample
report into test_output/ with SYNTHETIC in the file names and in
the report metadata. Synthetic numbers must never be quoted as
results. Real results come only from report.py run on trades
fetched by fetch_ticks.py.

Run:  python test_pipeline.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Get the directory this file is in
HERE = Path(__file__).resolve().parent

# Add current directory to path for imports
sys.path.insert(0, str(HERE))

# Import our modules
import bars as bars_mod      # noqa: E402
import validate as val_mod   # noqa: E402
import experiment as exp_mod  # noqa: E402
import backtest as bt_mod    # noqa: E402
import report as rep_mod     # noqa: E402

# Output directory for test results
OUT = HERE / "test_output"


def synthetic_trades(seed=11, days=3, minutes_per_day=390):
    """
    Generate SYNTHETIC trade stream for testing.
    
    Random walk prices, lognormal sizes, trade intensity with
    intraday U shape plus random bursts.
    """
    rng = np.random.default_rng(seed)
    rows = []
    price = 100.0
    day0 = pd.Timestamp("2026-11-02 09:30")
    
    for d in range(days):
        burst_level = 1.0
        for m in range(minutes_per_day):
            frac = m / minutes_per_day
            # U-shaped intraday volume pattern
            u_shape = 1.0 + 1.6 * (2 * frac - 1) ** 2
            
            # Random bursts
            if rng.random() < 0.02:
                burst_level = float(rng.uniform(2.0, 5.0))
            
            # Burst decay
            burst_level = 1.0 + (burst_level - 1.0) * 0.9
            
            # Expected trades this minute
            lam = 26 * u_shape * burst_level
            n = int(rng.poisson(lam))
            
            minute_start = day0 + pd.Timedelta(days=d, minutes=m)
            offsets = np.sort(rng.uniform(0, 60, size=n))
            
            for off in offsets:
                # Random walk price
                price *= float(np.exp(rng.normal(0, 0.0006)))
                rows.append({
                    "timestamp": minute_start
                                 + pd.Timedelta(seconds=float(off)),
                    "price": round(price, 2),
                    "size": int(rng.lognormal(4.2, 0.9)) + 1,
                    "exchange": "SYNTH",
                    "conditions": "",
                })
    
    return pd.DataFrame(rows)


def check(cond, msg):
    """
    Simple assertion helper with nice output.
    """
    if not cond:
        raise AssertionError(msg)
    print(f"  ok: {msg}")


def main():
    """Main test function."""
    print("SYNTHETIC self-test: generating fake trades")
    trades = synthetic_trades()
    print(f"  {len(trades):,} synthetic trades")
    check(len(trades) > 10000, "synthetic stream has substance")

    print("Building bars")
    bars_dict, cal = bars_mod.build_bars(trades)
    
    # Check each bar type
    for bt in bars_mod.BAR_TYPES:
        b = bars_dict[bt]
        check(len(b) > 100, f"{bt}: {len(b):,} bars produced")
        
        # Check no NaN in important columns
        for col in ["open", "high", "low", "close", "volume",
                    "n_trades", "signed_volume", "duration_seconds",
                    "ret"]:
            check(not b[col].isna().any(), f"{bt}: no NaNs in {col}")
    
    # Check bar counts are in comparable range (within 4x)
    counts = cal["bar_counts"]
    ratio = max(counts.values()) / min(counts.values())
    check(ratio < 4.0,
          f"bar counts in a comparable range (max/min = {ratio:.2f})")

    print("Validating bars")
    val = val_mod.validate_bars(bars_dict)
    
    for bt in bars_mod.BAR_TYPES:
        ac = val[bt]["lag1_autocorr_ret"]
        check(np.isfinite(ac) and abs(ac) < 0.9,
              f"{bt}: lag-1 autocorr finite ({ac:+.3f})")

    print("Running walk-forward experiment")
    results, _fold_detail = exp_mod.run_experiment(bars_dict)
    
    for bt in bars_mod.BAR_TYPES:
        for m in exp_mod.MODEL_HYPERPARAMETERS:
            pass
        
        for name, mm in results[bt]["models"].items():
            # Check all metrics present and finite
            for key in ["accuracy", "balanced_accuracy", "precision",
                        "recall", "mcc", "auc",
                        "binom_pvalue_vs_0.5",
                        "majority_baseline_accuracy"]:
                v = mm[key]
                check(v is not None and np.isfinite(v),
                      f"{bt} / {name}: {key} present")
            
            # Check CI brackets accuracy
            lo, hi = mm["accuracy_ci95"]
            check(0.0 <= lo <= mm["accuracy"] <= hi <= 1.0,
                  f"{bt} / {name}: CI brackets the accuracy")
        
        check(len(results[bt]["fold_dates"]) == 4,
              f"{bt}: 4 fold date ranges recorded")

    print("Running backtest over the threshold grid")
    bt_out = bt_mod.backtest(bars_dict["Imbalance"],
                             "Random forest")
    
    for key in ["0.50", "0.55", "0.60", "0.65"]:
        check(key in bt_out["thresholds"],
              f"threshold {key} reported")
    check(bt_out["thresholds"]["0.55"]["is_primary"],
          "0.55 marked primary, grid intact")

    print("Assembling full results and rendering a sample report")
    meta = {"date_range": "SYNTHETIC TEST DATA, not real trades",
            "feed": "synthetic", "source": "test_pipeline.py "
            "random walk generator", "synthetic": True}
    full = rep_mod.assemble_results({"SYNTH": trades}, meta)
    
    # Save synthetic results
    (OUT / "results_v4_SYNTHETIC_TEST.json").write_text(
        json.dumps(full, indent=1))
    
    # Generate sample report
    pdf_path = OUT / "Quant_Bars_Lab_v4_SYNTHETIC_TEST.pdf"
    md_path = OUT / "Quant_Bars_Lab_v4_SYNTHETIC_TEST.md"
    rep_mod.build_report(full, pdf_path, md_path,
                         OUT / "charts_synthetic")
    
    check(pdf_path.exists() and pdf_path.stat().st_size > 10000,
          f"sample PDF rendered ({pdf_path.stat().st_size:,} bytes)")
    check(md_path.exists(), "sample MD rendered")

    print("SELF-TEST PASSED (synthetic data only, code check only)")


if __name__ == "__main__":
    main()
