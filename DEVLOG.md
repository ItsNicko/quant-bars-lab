# Development Log: Quant Bars Lab

**What this is:** my notes on how this project actually went, in the order it actually happened. Started knowing basically nothing about market microstructure. Ended with a consolidated report and a lot of null results.

**Period:** November 25 to 29, 2026. Most of the research happened on the first day. The rest was packaging, cleanup, and verification.

**Repo:** `quant-bars-lab`

---

## The Real Timeline

### Wednesday, Nov 25: Everything

This started with a saved Instagram reel. A quant with a master's degree argued that clock bars are mostly noise, that information bars are the fix, and that simpler models beat neural networks on market data. His one hard number: on GME, November 18, the busier half of the minutes held 81% of the shares traded and 63% of the price movement.

**The simulated run (v1 to v3).** I built the pipeline before I had real tick data, so the first versions ran on 1-minute bars split into 5 pseudo-ticks each. Random forest on imbalance bars hit 66.5% accuracy. Then I checked my own work and found the leak: each pseudo-tick inherited the parent minute's direction, so the model was reading my construction back to me. Lag-1 autocorrelation told the story: clock -0.05, volume +0.20, dollar +0.22, imbalance +0.54. The finer the cut, the higher the number. The signal was manufactured.

**The premise check.** On real 1-minute data, his example day checked out: the busier half of the minutes held 89.2% of the shares and 63.2% of the movement, close to the 81% and 63% he claimed. His premise was true. On clean clock bars, no model beat the majority baseline. That split, true premise and unproven payoff, never changed again. Everything after this was depth.

**v4: real tick data.** I created a free Alpaca account and pulled genuine trades from the IEX feed. (The cleaned pipeline in this repo runs on the final pull: GME 53,727 trades and SPY 376,339 trades, Nov 9 to 29, 2026.) I rebuilt all 4 bar types one trade at a time, nothing split, nothing inherited. Walk-forward: 4 folds, expanding window, purge and embargo. Result: best model was random forest on dollar bars at 58.5%, against a majority baseline of 58.7% on the same rows. SPY, the control, sat at or below baseline everywhere. The +0.54 artifact was gone.

**The first review** praised the leak investigation and told me to go to tick level and measure the microstructure instead of describing it. That became the pattern for the rest of the day: a review landed, I built the answer, same day.

**v4.1: measuring the limitations.** Roll implied spread from trade prints: GME 1.81 bps on the current pull. Signing graded against real quotes on the earlier pull: the tick rule agreed with the quote rule on 66.1% of trades, and 56.3% of GME trades printed at the same price as the previous one, where the tick rule is guessing. McNemar against the majority baseline on identical rows, Bonferroni across 32 cells: 0 wins, before or after correction. Power: the clock arm could detect a 3.1 point edge; the imbalance arm, with 227 test rows, needs 13.1 points. The imbalance null is weak evidence and I said so.

**v5: probability and expected value.** VPIN predicted neither direction nor volatility on either ticker (GME correlation with next return -0.046, p = 0.265). Kyle's lambda is real: GME 3.15 bps per 1,000 shares against SPY 1.40, and Amihud illiquidity puts GME at roughly 140x SPY. It is a cost of trading, not a signal. Proper scoring changed nothing: 4 of 24 cells beat climatology on Brier, 3 on log loss, by almost nothing. Breakeven accuracies sat far above every model's confidence interval, and all 10 bootstrap EV intervals included zero.

**v5.1: costs, frozen thresholds, capacity.** A "Flaws and Blind Spots" review hit the cost accounting, and it was right. The cost ladder from real quotes separated properly: 1.77 bps prints-implied, 2.87 measured effective, 3.00 flat, 6.61 quoted. The EV interval covered zero at every rung. The frozen-threshold arm settled the last open question: the adaptive imbalance bars' negative autocorrelation (-0.20 on that pull, -0.33 on the current one) falls to between -0.004 and -0.012 when the threshold stops adapting. The reversion was an artifact of the construction, threshold included. Capacity: gradient boosting trained at 93.9% and held 50.7% out of sample. The simple models reproduced exactly.

By the end of Nov 25 the study was a 51-page report, v5.1, with one limitation left that no patch could fix: the sample itself. 14 trading days, one exchange, two tickers, one quiet regime.

### Thursday, Nov 26: Packaging

I staged a GitHub-ready package: README, manifest, the pipeline files, the v4 through v5.1 reports, and the results JSONs. The raw tick CSVs (about 29 MB) stayed out. Nothing was published. The repo decision, name and public or private, was left open.

### Saturday, Nov 28: The Zip

The staged package went out as a zip (26 files). A five-reviewer board scored my resume the same day and all five named the same remaining fix: publish Quant Bars Lab. The package was ready. The decision was not mine to rush, and it stayed open.

### Sunday, Nov 29: Cleanup and Consolidation

I cleaned the code myself and consolidated the whole arc into one report: `Quant_Bars_Lab_Complete.pdf`, v1 through v5.1 in plain language, written so a freshman with Calc 2, intro programming, and engineering statistics can follow every word.

Then a correction pass on that report, because the first consolidated draft had real faults:

- It blamed the 66.5% on the reel creator's code. Wrong. The leak was in my pipeline, and his actual claim (the 81% and 63% premise numbers) verified true.
- Its cost ladder labeled Roll-derived numbers as effective and quoted spreads. Relabeled honestly: without quote data the rungs collapse to 1.91 bps, and the v5.1 quote ladder is cited separately.
- It read the imbalance autocorrelation as market mean reversion. The frozen test says otherwise, and the report now says so in both places.
- 27 em dashes removed. My rule is zero.

I also priced the definitive run and put it in the report: 10 tickers, 12 months, the full consolidated tape. Alpaca Algo Trader Plus for one month is $99. Priced, not purchased.

Final verification: every pipeline re-ran end to end and the outputs reproduce (max difference 0.000). Charts embedded: `autocorr.png`, `accuracy.png`, `equity.png`.

---

## What I Actually Produced

| File                                 | What It Is                                   |
| ------------------------------------ | -------------------------------------------- |
| `src/results_v4.json`                | v4 walk-forward results                      |
| `src/depth_results.json`             | v4.1 microstructure, baselines, power        |
| `src/results_v5.json`                | v5 VPIN, Kyle, scoring, breakeven, bootstrap |
| `src/results_v51.json`               | v5.1 cost ladder, frozen, capacity           |
| `report/Quant_Bars_Lab_Complete.md`  | Consolidated markdown source                 |
| `report/Quant_Bars_Lab_Complete.pdf` | **The one PDF to read**                      |
| `report/autocorr.png`                | Autocorrelation by bar type                  |
| `report/accuracy.png`                | Accuracy vs baseline with CIs                |
| `report/equity.png`                  | Equity curve                                 |
| `src/data_ticks/`                    | Raw trade CSVs (gitignored)                  |
| `build_pdf.py`                       | PDF generator                                |
| `DEVLOG.md`                          | This file                                    |

---

## The Numbers That Matter

| Metric                               | Value                     |
| ------------------------------------ | ------------------------- |
| GME trades (total)                   | 53,727                    |
| SPY trades (total)                   | 376,339                   |
| GME trades (regular hours)           | 11,643                    |
| SPY trades (regular hours)           | 109,380                   |
| Clock bars (GME)                     | 5,012                     |
| Imbalance bars (GME, 1x)             | 313                       |
| Roll spread (GME)                    | 1.81 bps                  |
| Kyle lambda (GME)                    | 3.15 bps per 1k shares    |
| VPIN mean (GME)                      | 0.489                     |
| Best accuracy (GME)                  | 58.5% (RF on dollar bars) |
| Majority baseline (same rows)        | 58.7%                     |
| Cells beating baseline (Bonferroni)  | **0 / 32**                |
| Cells beating climatology (Brier)    | 4 / 24                    |
| Bootstrap EV intervals clearing zero | **0 / 16**                |

---

## What Would Actually Settle This

| Need                                  | Why                                                                                   |
| ------------------------------------- | ------------------------------------------------------------------------------------- |
| **SIP feed (full consolidated tape)** | IEX is about 1 to 3% of market volume. One exchange is not the market                 |
| **Exchange aggressor flags**          | The tick rule is a guess. True signing needs the quote midpoint or the aggressor flag |
| **More tickers**                      | GME (meme stock) and SPY (mega-cap ETF) are two data points                           |
| **Multiple volatility regimes**       | 14 days in Nov 2026 is one regime                                                     |
| **Longer sample for imbalance**       | 313 bars now. About 2,000+ needed for 80% power at a 5 point MDE                      |

The free Alpaca feed will not fix any of this. Expanding the sample means paying for data. I priced it ($99 for one month of the full SIP tape; full spec in the report). That is a money decision, not a code change.

---

## My Position (Same as the Report)

> **The premise is true (minutes are unequal). The payoff is unproven (no reliable edge after costs). Tested, not believed, not dismissed.**

This was a learning exercise, not trading advice. If you use this for real money, that is on you.

---

_The honest timeline is the short one: five versions in a day, each one answering a review, then four days of packaging and cleanup. The code has verbose comments explaining what, why, and how, written so a freshman could follow it, because I basically was one when I started this._
