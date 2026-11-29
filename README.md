# Quant Bars Lab

**Information bars vs clock bars, tested on real tick data.**

Nicko Franco, November 2026.

---

## TL;DR

A quant with a master's degree said in a reel that clock bars (regular time bars) are mostly noise and information bars (volume, dollar, and imbalance bars) are the fix. I tested that claim on real trade data.

**His premise was right.** Minutes are not equal. Busy minutes hold most of the volume and most of the price movement.

**His payoff did not survive.** On real data, no model beat guessing the majority direction. Not one, and not close once trading costs are counted.

---

## What I Actually Did

### v1 to v3: The Fake Win

I built the first pipeline on constructed data: 1-minute bars split into 5 pseudo-ticks each. Random forest on imbalance bars hit 66.5% accuracy. I thought I had something.

I did not. Splitting a bar into 5 pieces gives each piece the parent bar's direction, so the model was reading my construction back to me. The lag-1 autocorrelation climbed from -0.05 on clock bars to +0.54 on imbalance bars as the cuts got finer. That was the leak, and the accuracy ranking copied it exactly.

**Lesson:** a result that looks too good is a bug until it proves otherwise.

### v4: The Honest Rerun

I fetched real trades from Alpaca (IEX feed):

- GME: 53,727 trades (Nov 9 to 29, 2026)
- SPY: 376,339 trades (same period, control ticker)

I rebuilt all 4 bar types one trade at a time, nothing split:

| Bar Type      | Bars (GME) | Bars/Day | Trades/Bar |
| ------------- | ---------- | -------- | ---------- |
| Clock (1-min) | 5,012      | 358      | 10.7       |
| Volume        | 4,843      | 346      | 11.1       |
| Dollar        | 4,846      | 346      | 11.1       |
| **Imbalance** | **313**    | **22**   | **172**    |

Walk-forward validation: 4 folds, expanding window, purge and embargo so nothing leaks.

**Result:** the best model was random forest on dollar bars at 58.5%. The majority baseline on the same rows was 58.7%. The confidence interval [56.9%, 60.1%] sits right on top of the baseline. On SPY, every model finished at or below its baseline. Nothing glows on either ticker.

### v4.1: "You Didn't Measure the Microstructure"

A reviewer said I described limitations instead of measuring them. Fair. So I measured them:

- **Roll (1984) implied spread:** GME 1.81 bps, SPY 0 bps, from trade prints only
- **Bounce aggregation curve:** GME tick-level autocorrelation -0.021, no clean decay; SPY flat
- **Signing quality:** this pull has no quote file, so the tick rule stands unchecked here. In v4.1, on the earlier pull with quotes, the tick rule agreed with the quote rule on 66.1% of trades
- **Proper baseline test:** McNemar against the majority baseline on identical rows, Bonferroni across 32 cells
- **Benchmarks:** momentum, reversal, order-flow logistic, gradient boosting
- **Power analysis:** the clock arm could see a 3.1 point edge; the imbalance arm needs 13.1 points (only 227 test rows)

**Result:** 0 of 32 cells beat the baseline after correction. 0 before correction either.

I also tested imbalance sensitivity at 0.5x, 1x, and 2x starting thresholds. The EWMA adapts and the counts converge (334, 313, 256). The bottleneck is not the starting threshold. It is that one small exchange only supports a few hundred honest imbalance bars in 14 days.

### v5: "Where's the Probability and EV?"

Four more workstreams:

**VPIN** (Easley, Lopez de Prado, O'Hara), the volume-synchronized toxicity measure:

- GME: mean 0.489, correlation with next return -0.046 (p = 0.265). Null
- SPY: mean 0.186, correlation near zero. Null

**Kyle's lambda** (price impact): real, but it is a cost, not a signal.

- GME: 3.15 bps per 1,000 shares
- SPY: 1.40 bps per 1,000 shares

**Expanded features:** 14 features (the original 6 plus VPIN, impact, flow ratios, duration), scored with Brier, log loss, ECE, and Brier skill against climatology. Of 24 cells, 4 beat climatology on Brier and 3 on log loss. Most of the wins sit on the imbalance arm, which is the weakly powered one.

**Breakeven accuracy:** p\* = 0.5 x (1 + cost / mean absolute move). No model's confidence interval clears breakeven at a flat 3 bps cost or at the 1.91 bps spread cost.

**Bootstrap EV:** 10,000 resamples, clock and dollar bars, 4 thresholds, 2 cost models. Every interval includes zero or worse.

### v5.1: "What About Real Costs and Adaptation?"

**Cost ladder.** Without quote data, every spread rung falls back to the Roll estimate:

| Rung | Description                          | Cost                |
| ---- | ------------------------------------ | ------------------- |
| Low  | Half the Roll spread + 1 bp slippage | 1.91 bps            |
| Mid  | Effective spread / 2 + 1 bp          | 1.91 bps (fallback) |
| High | Quoted half spread + 1 bp            | 1.91 bps (fallback) |
| Flat | v4 reference                         | 3.00 bps            |

Even at 1.91 bps, no EV interval clears zero. In the earlier v5.1 run with real quotes, the ladder did separate (1.77 prints-implied, 2.87 measured effective, 6.61 quoted) and the answer did not change.

**Frozen imbalance** (no EWMA adaptation):

- GME: 0.5x = 14,358 bars, 1x = 7,541, 2x = 3,398
- SPY: 0.5x = 34,164, 1x = 14,705, 2x = 5,739
- Adaptation measured: half-life 13.5 bars, final threshold 24.9x the initial one on GME
- Freezing changes the bar counts completely, and it kills the autocorrelation: the adaptive bars' -0.20 falls to between -0.004 and -0.012 with the threshold frozen. The reversion was in the construction, not the market

**Capacity check:** train on 80%, trade the full sample at bar frequency. Out of sample reproduces v4 and v4.1 exactly (max difference 0.000). Gradient boosting and the neural net overfit hard (train 94%, out of sample 50%). No capacity constraint for the decision tree, random forest, or logistic regression at this scale.

---

## The One Report to Read

**`report/Quant_Bars_Lab_Complete.pdf`**

One consolidated report covering v1 through v5.1:

- Every key table in plain English
- Charts embedded (autocorrelation, accuracy vs baseline, equity curve)
- Full reproducibility appendix (code, data, hyperparameters, fold dates)
- What would settle the claim (SIP feed, aggressor flags, more tickers, longer sample), specified and priced

The old individual reports are gone. This one supersedes them all.

---

## What's in This Repo

```
quant-bars-lab/
├── src/                          # All source files, freshman-style comments
│   ├── bars.py                   # Build 4 bar types, tick-rule signing
│   ├── validate.py               # Autocorrelation, validation metrics
│   ├── experiment.py             # Walk-forward, models, metrics
│   ├── backtest.py               # Threshold-grid backtest
│   ├── report.py                 # Report generation (all versions)
│   ├── depth.py                  # v4.1: microstructure, baselines, power, costs
│   ├── v5.py                     # VPIN, Kyle lambda, expanded features, scoring, bootstrap
│   ├── patch.py                  # v5.1: cost ladder, frozen imbalance, capacity
│   ├── lab.py                    # Shared models, features, dataset
│   ├── fetch_ticks.py            # Alpaca data fetch
│   ├── test_pipeline.py          # Synthetic honesty check (run this first)
│   ├── results_v4.json           # v4 walk-forward results
│   ├── depth_results.json        # v4.1 full numeric results
│   ├── results_v5.json           # v5 scoring, VPIN, Kyle, breakeven, bootstrap
│   ├── results_v51.json          # v5.1 cost ladder, frozen, capacity
│   ├── data_ticks/               # Raw trade CSVs (GME, SPY), gitignored
│   └── charts_v4/                # Charts for the v4.1 report
├── report/
│   ├── Quant_Bars_Lab_Complete.md    # Source markdown
│   ├── Quant_Bars_Lab_Complete.pdf   # READ THIS
│   ├── autocorr.png
│   ├── accuracy.png
│   └── equity.png
├── build_pdf.py                  # PDF generator (reportlab)
├── DEVLOG.md                     # Day-by-day progress log
└── README.md                     # This file
```

---

## How to Reproduce

**Prereqs:** Python 3.10+, numpy, pandas, matplotlib, scikit-learn, reportlab, scipy.

**Data:** a free Alpaca account (IEX feed only: one exchange, single-digit market share, no aggressor flags). Keys go in environment variables. Nothing is hardcoded.

```bash
# 1. Fetch data (takes about 2 min)
export APCA_API_KEY_ID=your_key
export APCA_API_SECRET_KEY=your_secret
python src/fetch_ticks.py

# 2. Run the v4 walk-forward
python src/experiment.py          # results_v4.json

# 3. Run the v4.1 depth analyses
python src/depth.py               # depth_results.json

# 4. Run v5 (VPIN, Kyle, scoring, bootstrap)
python src/v5.py                  # results_v5.json

# 5. Run v5.1 (cost ladder, frozen, capacity)
python src/patch.py               # results_v51.json

# 6. Build the consolidated PDF
python build_pdf.py               # report/Quant_Bars_Lab_Complete.pdf
```

**Synthetic honesty check** (no keys, no downloads, runs in seconds):

```bash
python src/test_pipeline.py
```

On data with nothing to find, the pipeline finds nothing. That is the check v3 failed.

---

## The Data (Limitations Up Front)

| Item          | Detail                                                                        |
| ------------- | ----------------------------------------------------------------------------- |
| **Source**    | Alpaca Market Data API, historical trades, feed = `iex`                       |
| **Period**    | 2026-11-09 to 2026-11-29 (14 trading days)                                    |
| **GME**       | 53,727 total trades, 11,643 in regular hours (09:30 to 16:00 ET)              |
| **SPY**       | 376,339 total trades, 109,380 in regular hours                                |
| **Signing**   | Tick rule (price up = buy, price down = sell, flat = carry last). An estimate |
| **No quotes** | No quote file in this pull, so signing validation is skipped in this run      |

> **Why this matters:** IEX is a slice, not the whole market. The tick rule mislabels some trades. Every signed volume number is an estimate. I would rather say that plainly than hide it in a footnote.

---

## Headline Numbers (The Honest Version)

| Metric                                       | Value                                        |
| -------------------------------------------- | -------------------------------------------- |
| Best accuracy (GME)                          | 58.5% (RF on dollar bars)                    |
| Majority baseline (same rows)                | 58.7%                                        |
| Cells beating baseline (Bonferroni)          | **0 / 32**                                   |
| VPIN correlation with next return            | -0.046 (p = 0.265), null                     |
| Kyle lambda (GME)                            | 3.15 bps per 1k shares, a cost, not a signal |
| Cells beating climatology (Brier)            | 4 / 24                                       |
| Bootstrap EV intervals clearing zero         | **0 / 16**                                   |
| Roll implied spread (GME)                    | 1.81 bps                                     |
| Cost ladder rungs (all equal without quotes) | 1.91 bps                                     |
| Frozen imbalance bars (GME 0.5x / 1x / 2x)   | 14,358 / 7,541 / 3,398                       |

---

## What's Still Open

| Need                                  | Why It Matters                                                                        |
| ------------------------------------- | ------------------------------------------------------------------------------------- |
| **SIP feed (full consolidated tape)** | IEX is about 1 to 3% of market volume. One exchange is not the market                 |
| **Exchange aggressor flags**          | The tick rule is a guess. True signing needs the quote midpoint or the aggressor flag |
| **More tickers**                      | GME (meme stock) and SPY (mega-cap ETF) are two data points                           |
| **Multiple volatility regimes**       | 14 days in Nov 2026 is one regime                                                     |
| **Longer sample for imbalance**       | 313 bars now. About 2,000+ needed for 80% power at a 5 point MDE                      |

The free Alpaca feed will not fix any of this. Expanding the sample means paying for data, so I priced it: one month of Alpaca Algo Trader Plus (the full SIP tape) is $99, and the full spec is in the report's Definitive Run section. Priced, not purchased. That is a money decision, not a code change.

---

## My Position

> **The premise is true (minutes are unequal). The payoff is unproven (no reliable edge after costs). Tested, not believed, not dismissed.**

This was a learning exercise, not trading advice. If you use this for real money, that is on you.

---

_DEVLOG.md has the day-by-day if you are curious. The code has verbose comments explaining what, why, and how, written so a freshman could follow it, because I basically was one when I started this._
