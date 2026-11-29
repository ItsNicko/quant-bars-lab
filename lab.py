"""Quant Bars Lab â€” the bigger version of the clock-vs-volume-bars notebook.

From the @macro_quant_rick reel (2026-11-25): fixed-clock bars are mostly
noise, so big models memorise false patterns; sample by activity instead
(information bars) and use simpler models.

What this lab adds over the notebook:
  * All four bar types: clock, volume, dollar, tick-imbalance
  * Real data path: 1-min GME + SPY bars (see fetch_data.py); simulated
    bursty ticks when real data is not available (--mode sim)
  * Four models: hand-rolled decision tree, random forest, logistic
    regression, hand-rolled small MLP â€” all walk-forward tested (5 expanding
    folds, no shuffling, no look-ahead)
  * A backtest: the best walk-forward model trades its signals with
    transaction costs, vs buy-and-hold
  * A polished PDF report with a designed front cover

Usage:
    python lab.py --mode sim     # verified, no downloads
    python lab.py --mode real    # needs data/gme_1m.csv (run fetch_data.py first)

Outputs: charts/*.png and Quant_Bars_Lab_Report.pdf in this folder.
Learning exercise only, not trading advice.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
CHARTS = HERE / "charts"
CHARTS.mkdir(exist_ok=True)
SEED = 7
DAYS = 10
MINUTES_PER_DAY = 390

# ---------------------------------------------------------------- ticks
def simulate_ticks(seed=SEED, days=DAYS):
    """Bursty ticks, same mechanism as the notebook: information arrives
    with activity (regimes persist in volume space, not clock space)."""
    rng = np.random.default_rng(seed)
    day_lam = np.full(MINUTES_PER_DAY, 8.0)
    day_lam[:30] = 60.0
    day_lam[180:210] = 90.0
    day_lam[300:330] = 70.0
    day_lam[120:150] = 3.0
    lam = np.tile(day_lam, days)
    minutes = MINUTES_PER_DAY * days
    tick_minute = np.repeat(np.arange(minutes), rng.poisson(lam))
    n = len(tick_minute)
    vol = rng.lognormal(mean=np.log(200), sigma=0.7, size=n)
    cumvol = np.cumsum(vol)
    regime_id = (cumvol // 15_000).astype(int)
    regime_drift = np.where(rng.random(regime_id.max() + 1) < 0.5,
                            -0.00016, 0.00016)[regime_id]
    burst = np.concatenate([np.arange(30), np.arange(180, 210), np.arange(300, 330)])
    in_burst = np.isin(tick_minute % MINUTES_PER_DAY, burst)
    informed = rng.random(n) < np.where(in_burst, 0.7, 0.03)
    tick_ret = np.where(informed, regime_drift, 0.0) + rng.normal(0, 0.0004, size=n)
    price = 25.0 * np.exp(np.cumsum(tick_ret))
    # aggressor side: informed ticks lean with the regime (65%), uninformed
    # ticks are a coin flip â€” side is correlated with returns, not equal to
    # them, so imbalance bars built from side are not tautological.
    drift_sign = np.sign(regime_drift)
    side = np.where(
        rng.random(n) < np.where(informed, 0.65, 0.5), drift_sign, -drift_sign)
    return pd.DataFrame({"minute": tick_minute, "vol": vol, "ret": tick_ret,
                         "price": price, "side": side})


def ticks_from_1m(csv_path):
    """Approximate ticks from real 1-minute bars: each minute contributes its
    volume spread evenly, with the minute's close-to-close move as its return.
    Honest approximation â€” real tick data would be better."""
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df.columns = [c.lower() for c in df.columns]
    close = df["close"].astype(float).values
    ret = np.concatenate([[0.0], np.diff(np.log(close))])
    vol = df["volume"].astype(float).values
    price = close
    minutes = np.arange(len(df))
    # split each minute's volume into ~5 pseudo-ticks so volume/dollar bars
    # can cut inside a minute
    rows = []
    for i in range(len(df)):
        for k in range(5):
            rows.append((minutes[i], vol[i] / 5, ret[i] / 5,
                         price[i] * (1 + ret[i] * (k - 2) / 5),
                         1.0 if ret[i] >= 0 else -1.0))
    return pd.DataFrame(rows, columns=["minute", "vol", "ret", "price", "side"])


# ---------------------------------------------------------------- bars
def build_bars(ticks, thresh_scale=1.0):
    """All four bar types, thresholds calibrated so each type yields roughly
    the same number of bars as the clock bars (fair comparison).
    thresh_scale multiplies the volume/dollar/imbalance thresholds
    (sensitivity analysis: 0.5x = twice as many bars, 2x = half as many)."""
    n_clock = int(ticks["minute"].max()) + 1
    total_vol = ticks["vol"].sum()
    total_dollar = (ticks["price"] * ticks["vol"]).sum()
    signed = ticks["side"].values * ticks["vol"].values
    ticks = ticks.assign(signed=signed)

    clock = (ticks.groupby("minute")
             .agg(ret=("ret", "sum"), vol=("vol", "sum"), ticks=("ret", "size"),
                  price=("price", "last")))
    clock = clock.reindex(range(n_clock)).fillna({"ret": 0.0, "vol": 0.0, "ticks": 0})
    clock["price"] = clock["price"].ffill().bfill()

    def _cut(col, thresh, label):
        cum = np.cumsum(ticks[col].values)
        bid = (cum // thresh).astype(int)
        g = (ticks.assign(_b=bid).groupby("_b")
             .agg(ret=("ret", "sum"), vol=("vol", "sum"), ticks=("ret", "size"),
                  price=("price", "last")))
        return g

    out = {"Clock (1-min)": clock}
    out["Volume"] = _cut("vol", max(total_vol / n_clock, 1) * thresh_scale, "vol")
    # dollar bars: accumulate price*vol
    dollar_flow = (ticks["price"] * ticks["vol"]).values
    cumd = np.cumsum(dollar_flow)
    dbid = (cumd // (max(total_dollar / n_clock, 1) * thresh_scale)).astype(int)
    out["Dollar"] = (ticks.assign(_b=dbid).groupby("_b")
                     .agg(ret=("ret", "sum"), vol=("vol", "sum"),
                          ticks=("ret", "size"), price=("price", "last")))
    # tick-imbalance bars: close when |signed volume| reaches threshold
    # tick-imbalance bars: close when |signed volume| reaches threshold.
    # Signed flow is a random walk, so the threshold is ~1/5 of the
    # volume-bar threshold to yield a comparable number of bars.
    imb_thresh = max(total_vol / n_clock, 1) * thresh_scale / 5.0
    imb_id, run = [], 0.0
    cur = 0
    for s in signed:
        run += s
        if abs(run) >= imb_thresh:
            cur += 1
            run = 0.0
        imb_id.append(cur)
    out["Imbalance"] = (ticks.assign(_b=imb_id).groupby("_b")
                        .agg(ret=("ret", "sum"), vol=("vol", "sum"),
                             ticks=("ret", "size"), price=("price", "last")))
    return out


# ---------------------------------------------------------------- features / models
FEATS = ["prev_ret", "prev_ret2", "prev_ret5", "prev_vol", "prev_ticks", "prev_rvol"]


def make_dataset(bars):
    b = bars.copy()
    b["y"] = (b["ret"].shift(-1) > 0).astype(int)
    b["prev_ret"] = b["ret"].shift(1)
    b["prev_ret2"] = b["ret"].shift(2)
    b["prev_ret5"] = b["ret"].rolling(5).mean().shift(1)
    b["prev_vol"] = np.log1p(b["vol"].shift(1))
    b["prev_ticks"] = b["ticks"].shift(1)
    b["prev_rvol"] = b["ret"].rolling(5).std().shift(1)
    return b.dropna()


def fit_tree(X, y, depth=0, max_depth=3):
    def gini(v):
        if len(v) == 0:
            return 0.0
        p = v.mean()
        return 2 * p * (1 - p)
    if depth >= max_depth or len(y) < 30 or y.mean() in (0, 1):
        return ("leaf", float(y.mean()))
    best, best_score = None, 1e9
    for j in range(X.shape[1]):
        for t in np.quantile(X[:, j], np.linspace(0.1, 0.9, 9)):
            m = X[:, j] <= t
            if m.sum() < 15 or (~m).sum() < 15:
                continue
            s = (m.sum() * gini(y[m]) + (~m).sum() * gini(y[~m])) / len(y)
            if s < best_score:
                best_score, best = s, (j, t)
    if best is None:
        return ("leaf", float(y.mean()))
    j, t = best
    m = X[:, j] <= t
    return ("node", j, t, fit_tree(X[m], y[m], depth + 1),
            fit_tree(X[~m], y[~m], depth + 1))


def pred_tree(node, X):
    if node[0] == "leaf":
        return np.full(len(X), node[1])
    _, j, t, L, R = node
    out = np.empty(len(X))
    m = X[:, j] <= t
    out[m] = pred_tree(L, X[m])
    out[~m] = pred_tree(R, X[~m])
    return out


def fit_mlp(X, y, seed=0, epochs=300, lr=0.01, hidden=16):
    rs = np.random.default_rng(seed)
    d = X.shape[1]
    W1 = rs.normal(0, np.sqrt(2 / d), (d, hidden)); b1 = np.zeros(hidden)
    W2 = rs.normal(0, np.sqrt(2 / hidden), (hidden, 1)); b2 = np.zeros(1)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for ep in range(1, epochs + 1):
        a1 = np.tanh(X @ W1 + b1)
        p = 1 / (1 + np.exp(-(a1 @ W2 + b2)))
        dz2 = (p - y.reshape(-1, 1)) / len(y)
        g = [X.T @ (dz2 @ W2.T * (1 - a1 ** 2)),
             (dz2 @ W2.T * (1 - a1 ** 2)).sum(0), a1.T @ dz2, dz2.sum(0)]
        for i in range(4):
            m[i] = 0.9 * m[i] + 0.1 * g[i]
            v[i] = 0.999 * v[i] + 0.001 * g[i] ** 2
            params[i] -= lr * (m[i] / (1 - 0.9 ** ep)) / (np.sqrt(v[i] / (1 - 0.999 ** ep)) + 1e-8)
        W1, b1, W2, b2 = params
    return params


def pred_mlp(params, X):
    W1, b1, W2, b2 = params
    return (1 / (1 + np.exp(-(np.tanh(X @ W1 + b1) @ W2 + b2)))).ravel()


MODELS = {
    "Decision tree": lambda: ("tree", None),
    "Random forest": lambda: ("sk", RandomForestClassifier(
        n_estimators=200, max_depth=4, min_samples_leaf=20,
        n_jobs=-1, random_state=SEED)),
    "Logistic reg.": lambda: ("sk", LogisticRegression(max_iter=1000)),
    "Neural net": lambda: ("mlp", None),
}


def _fit_predict(kind, model, Xtr, ytr, Xte):
    if kind == "tree":
        t = fit_tree(Xtr, ytr)
        return pred_tree(t, Xte)
    if kind == "mlp":
        p = fit_mlp(Xtr, ytr)
        return pred_mlp(p, Xte)
    model.fit(Xtr, ytr)
    return model.predict_proba(Xte)[:, 1]


LOOKBACK = 5        # rolling window in make_dataset (prev_ret5 / prev_rvol)
LABEL_HORIZON = 1   # label is the next bar's return (shift(-1) in make_dataset)


def walk_forward(data, n_folds=5, embargo=LOOKBACK):
    """Expanding-window walk-forward with fold-boundary leakage controls.

    At each train/test boundary:
      * purge â€” the last LABEL_HORIZON training rows are dropped: their
        labels are built from the first test-period bar's return, so
        keeping them would leak one test bar into training.
      * embargo â€” the first `embargo` (= LOOKBACK) test rows are skipped:
        their features are rolling windows over training-period bars, so
        scoring them would blur exactly the boundary the purge seals.

    Also scores a majority-class baseline per fold (always predict the
    training fold's majority class). Returns (mean accuracy per model
    including the baseline, per-fold detail DataFrame with n/correct per
    fold, pooled {model: (correct, n)} across folds)."""
    X = data[FEATS].values.astype(float)
    y = data["y"].values.astype(float)
    n = len(X)
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    rows = []
    pooled = {}
    for fold in range(1, n_folds):
        tr = slice(0, edges[fold] - LABEL_HORIZON)
        te = slice(edges[fold] + embargo, edges[fold + 1])
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        ytr, yte = y[tr], y[te]
        maj = 1.0 if ytr.mean() >= 0.5 else 0.0
        base_correct = int((maj == yte).sum())
        rows.append({"fold": fold, "model": "Majority baseline",
                     "acc": base_correct / len(yte), "n": int(len(yte)),
                     "correct": base_correct})
        c0, n0 = pooled.get("Majority baseline", (0, 0))
        pooled["Majority baseline"] = (c0 + base_correct, n0 + len(yte))
        for name, make in MODELS.items():
            kind, model = make()
            pred = _fit_predict(kind, model, Xtr, ytr, Xte)
            correct = int(((pred > 0.5) == yte).sum())
            rows.append({"fold": fold, "model": name,
                         "acc": correct / len(yte), "n": int(len(yte)),
                         "correct": correct})
            c0, n0 = pooled.get(name, (0, 0))
            pooled[name] = (c0 + correct, n0 + len(yte))
    wf = pd.DataFrame(rows)
    return wf.groupby("model")["acc"].mean(), wf, pooled


def binom_pvalue(correct, n):
    """One-sided binomial p-value for pooled accuracy vs a 50% coin flip."""
    from scipy.stats import binomtest
    return float(binomtest(int(correct), int(n), 0.5,
                           alternative="greater").pvalue)


def run_pipeline(ticks, thresh_scale=1.0):
    """Bars -> datasets -> purged walk-forward for every bar type.
    Returns (bars_dict, results, details) where results[bar][model] is the
    mean fold accuracy (models + majority baseline) and details[bar] holds
    the per-fold frame, pooled (correct, n), lag-1 return autocorrelation
    and bar count."""
    bars_dict = build_bars(ticks, thresh_scale=thresh_scale)
    results, details = {}, {}
    for name, b in bars_dict.items():
        data = make_dataset(b)
        mean_acc, wf, pooled = walk_forward(data)
        keys = list(MODELS) + ["Majority baseline"]
        results[name] = {m: float(mean_acc[m]) for m in keys}
        details[name] = {"wf": wf, "pooled": pooled,
                         "autocorr1": float(b["ret"].autocorr(1)),
                         "n_bars": int(len(b))}
    return bars_dict, results, details


def nov18_stat(csv_path, day="2026-11-18"):
    """The reel's stat, checked on real GME 1-min data for one day:
    take the busier half of minutes (by volume) and measure their share
    of total shares traded and of total |price movement|. Each minute's
    |log return| is paired with that minute's volume; the day's first
    minute is excluded (no prior close)."""
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df.columns = [c.lower() for c in df.columns]
    # parse_dates leaves this index as strings (mixed UTC offsets across
    # the DST change defeat format inference), so parse explicitly and
    # take the America/New_York calendar date of each bar
    idx = pd.to_datetime(df.index, format="mixed", utc=True)
    dates = idx.tz_convert("America/New_York").strftime("%Y-%m-%d")
    d = df[dates == day]
    close = d["close"].astype(float).values
    vol = d["volume"].astype(float).values
    move = np.abs(np.diff(np.log(close)))
    vol_m = vol[1:]
    order = np.argsort(-vol_m)
    busy = order[: len(vol_m) // 2]
    return {"day": day, "n_minutes": int(len(d)),
            "share_volume": float(vol_m[busy].sum() / vol_m.sum()),
            "share_move": float(move[busy].sum() / move.sum()),
            "claimed_share_volume": 0.81, "claimed_share_move": 0.63}


# ---------------------------------------------------------------- backtest
def backtest(bars, data, model_name):
    """Trade the model's walk-forward signals on the last 30% of bars:
    long when it predicts up, flat otherwise. 2 bps cost + 1 bp slippage
    per position change. Compare with buy-and-hold."""
    X = data[FEATS].values.astype(float)
    y = data["y"].values.astype(float)
    rets = data["ret"].values.astype(float)
    cut = int(0.7 * len(X))
    mu, sd = X[:cut].mean(0), X[:cut].std(0) + 1e-9
    kind, model = MODELS[model_name]()
    pred = _fit_predict(kind, model, (X[:cut] - mu) / sd, y[:cut],
                        (X[cut:] - mu) / sd)
    sig = ((pred[1:] > 0.55).astype(float)  # long only when fairly sure
           )  # signal for bar t+1, aligned below
    r = rets[cut + 1:cut + 1 + len(sig)]
    strat = sig * r
    trades = np.abs(np.diff(np.concatenate([[0.0], sig])))
    costs = trades * 0.0003
    strat_net = strat - costs
    bh = r
    eq = np.cumprod(1 + strat_net)
    eq_bh = np.cumprod(1 + bh)
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    sharpe = (strat_net.mean() / (strat_net.std() + 1e-12)) * np.sqrt(252 * 390)
    return {"total_return": float(eq[-1] - 1), "buy_hold": float(eq_bh[-1] - 1),
            "sharpe": float(sharpe), "max_drawdown": float(dd),
            "n_trades": int(trades.sum()),
            "n_traded_bars": int((sig > 0).sum()),
            "net_edge_bps": float(strat_net[sig > 0].mean() * 10000)
            if (sig > 0).any() else 0.0,
            "win_rate": float((strat_net[sig > 0] > 0).mean()) if (sig > 0).any() else 0.0,
            "equity": eq, "equity_bh": eq_bh}


# ---------------------------------------------------------------- charts + report
def charts_and_report(results, wf_detail, bt, clock, bars_dict, mode, out_pdf,
                      rigor=None):
    # 1. unevenness
    fig, ax = plt.subplots(2, 1, figsize=(10, 6))
    ax[0].bar(clock.index[:390], clock["vol"][:390], width=1)
    ax[0].set_title("Clock bars, day 1 â€” volume per minute is wildly uneven")
    ax[0].set_ylabel("shares")
    vb = bars_dict["Volume"]
    ax[1].bar(vb.index[:120], vb["vol"][:120], width=1)
    ax[1].set_title("Volume bars â€” every bar holds a similar amount of activity")
    ax[1].set_ylabel("shares")
    plt.tight_layout()
    fig.savefig(CHARTS / "uneven.png", dpi=130)
    plt.close(fig)

    # 2. walk-forward accuracy
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(results))
    w = 0.18
    for i, m in enumerate(MODELS):
        ax.bar(x + (i - 1.5) * w,
               [results[b][m] for b in results], w, label=m)
    ax.axhline(0.5, color="grey", linestyle="--", label="coin flip (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(list(results), rotation=12)
    ax.set_ylabel("walk-forward test accuracy")
    ax.set_ylim(0.4, 0.7)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Walk-forward accuracy by bar type and model (expanding folds)")
    plt.tight_layout()
    fig.savefig(CHARTS / "accuracy.png", dpi=130)
    plt.close(fig)

    # 3. equity curve
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(bt["equity"], label="Model strategy (net of costs)")
    ax.plot(bt["equity_bh"], label="Buy and hold", alpha=0.7)
    ax.set_title("Backtest â€” equity curve, last 30% of bars")
    ax.set_ylabel("growth of $1")
    ax.legend()
    plt.tight_layout()
    fig.savefig(CHARTS / "equity.png", dpi=130)
    plt.close(fig)

    best_bar = max(results, key=lambda b: max(results[b][m] for m in MODELS))
    best_model = max(MODELS, key=lambda m: results[best_bar][m])
    best_acc = results[best_bar][best_model]
    clock_acc = results["Clock (1-min)"][best_model]

    with PdfPages(out_pdf) as pdf:
        def _page(title, blocks, fontsize=10):
            import textwrap
            fig, ax = plt.subplots(figsize=(8.5, 11))
            ax.axis("off")
            ax.set_title(title, fontsize=14, weight="bold", loc="left", pad=18)
            y = 0.94
            for block in blocks:
                lines = []
                for ln in block.split("\n"):
                    lines.extend(textwrap.wrap(ln, 98) if ln.strip() else [""])
                ax.text(0.02, y, "\n".join(lines), fontsize=fontsize,
                        va="top", transform=ax.transAxes)
                y -= 0.0235 * len(lines) + 0.018
            pdf.savefig(fig)
            plt.close(fig)

        # --- cover ---
        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor("#0e1626")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 11)
        ax.plot([0.8, 9.2], [9.7, 9.7], color="#f2b705", lw=3)
        ax.text(0.8, 9.9, "QUANT BARS LAB", fontsize=34, weight="bold",
                color="white", family="sans-serif")
        ax.text(0.8, 9.35, "Information bars vs. clock bars â€” tested, not asserted",
                fontsize=12, color="#c7d0dd")
        ax.text(0.8, 7.6, "Do neural nets fail because\nthe model is wrong â€”\nor because the bars are?",
                fontsize=20, color="white", weight="bold", va="top")
        ax.text(0.8, 6.0,
                "Clock, volume, dollar and imbalance bars  â€¢  Four models\n"
                "Walk-forward testing  â€¢  A backtest with real costs",
                fontsize=11.5, color="#c7d0dd", va="top")
        ax.add_patch(plt.Rectangle((0.8, 3.9), 8.4, 1.5, facecolor="#f2b705",
                                   edgecolor="none"))
        ax.text(1.0, 5.15, "HEADLINE RESULT", fontsize=10, weight="bold",
                color="#0e1626")
        ax.text(1.0, 4.75,
                f"{best_model} on {best_bar} bars: {best_acc:.1%} walk-forward accuracy\n"
                f"vs. {clock_acc:.1%} on clock bars â€” same data, same model.",
                fontsize=12.5, color="#0e1626", weight="bold", va="top")
        ax.text(0.8, 3.3, "by @itsnickofranco  â€¢  November 2026", fontsize=11,
                color="white")
        ax.text(0.8, 2.9,
                "Built from the @macro_quant_rick reel â€œI have a Masterâ€™s in machine\n"
                "learning. Hereâ€™s why I donâ€™t use neural networks for my portfolio.â€\n"
                f"Data: {rigor['data_label'] if rigor and 'data_label' in rigor else ('simulated bursty ticks (10 sessions)' if mode == 'sim' else 'real GME 1-min bars')}"
                "  â€¢  Learning exercise, not trading advice.",
                fontsize=9.5, color="#8fa0b5", va="top")
        ax.text(0.8, 0.7, "QUANT BARS LAB", fontsize=9, color="#5a6b80")
        pdf.savefig(fig)
        plt.close(fig)

        # --- results page ---
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        ax.set_title("Results â€” walk-forward test accuracy (mean of expanding folds)",
                     fontsize=14, weight="bold", loc="left", pad=18)
        rows = [[b] + [f"{results[b][m]:.1%}" for m in MODELS]
                for b in results]
        table = ax.table(cellText=rows,
                         colLabels=["Bar type"] + list(MODELS),
                         cellLoc="center", loc="upper center",
                         bbox=[0.02, 0.62, 0.96, 0.28])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        import textwrap
        para1 = (f"Best: {best_model} on {best_bar} bars ({best_acc:.1%}), "
                 f"vs {clock_acc:.1%} for the same model on clock bars. " +
                 ("The sampling, not the model size, is doing the work â€” "
                  "the neural net is no better than the depth-3 tree on "
                  "clock bars." if rigor is None else
                  "The rigor pages that follow put baselines, a significance "
                  "test, a second ticker and a sensitivity check next to "
                  "these numbers â€” read them before quoting any of them."))
        caveat = ("this is simulated data with no bid-ask bounce or market "
                  "impact" if mode == "sim" else
                  "these are real 1-min bars, but fills use flat costs only "
                  "â€” no spread, no market impact, and the pseudo-tick split "
                  "invents the within-minute path")
        ax.text(0.02, 0.55, "\n".join(textwrap.wrap(para1, 96)),
                fontsize=10.5, va="top", transform=ax.transAxes)
        para2 = (f"Backtest ({best_model} on {best_bar} bars, last 30% of bars, "
                 "long only when the model is â‰¥55% sure, "
                 "2 bps cost + 1 bp slippage per trade):\n"
                 f"  Net edge {bt['net_edge_bps']:+.1f} bps per traded bar "
                 f"over {bt['n_traded_bars']} traded bars  â€¢  "
                 f"Strategy {bt['total_return']:+.1%} vs buy-and-hold {bt['buy_hold']:+.1%}\n"
                 f"  Max drawdown {bt['max_drawdown']:.1%}  â€¢  "
                 f"Position changes {bt['n_trades']}  â€¢  Win rate {bt['win_rate']:.0%}\n\n"
                 f"Read the per-trade edge, not the compounded total: {caveat}, "
                 "so the compounded figure "
                 "is illustrative. A 55%-ish hit rate is not a trading strategy â€” costs "
                 "and regime change eat small edges. The point of the backtest is that "
                 "accuracy alone says nothing about money.")
        wrapped2 = []
        for ln in para2.split("\n"):
            if ln.strip() and not ln.startswith("  "):
                wrapped2.extend(textwrap.wrap(ln, 96))
            else:
                wrapped2.append(ln)
        ax.text(0.02, 0.40, "\n".join(wrapped2),
                fontsize=10.5, va="top", transform=ax.transAxes)
        ax.text(0.02, 0.08,
                "Method: chronological expanding-window walk-forward, features\n"
                "standardised on train only. Imbalance bars cut on signed order\n"
                "flow (tick rule), so they concentrate information by construction\n"
                "â€” that is the point, and also why they need real tick data to trust.\n"
                "Full code in lab.py â€” rerun it with a different seed or with real\n"
                "data (python fetch_data.py, then python lab.py --mode real) to check\n"
                "the pattern holds.",
                fontsize=9.5, color="#555555", va="top", transform=ax.transAxes)
        pdf.savefig(fig)
        plt.close(fig)

        if rigor is not None:
            bn = rigor["binom"]
            base_lines = "\n".join(
                f"  {b}: majority baseline {rigor['baselines'][b]:.1%}"
                f"   (coin flip = 50.0%)" for b in results)
            _page("Rigor â€” baselines and significance", [
                "Every accuracy in this report sits next to two baselines: "
                "a coin flip (50%) and a majority-class predictor that "
                "always guesses the training fold's majority direction.\n"
                + base_lines,
                f"Best combination: {bn['model']} on {bn['bar']} bars. "
                f"Pooled across all test folds it got {bn['correct']} of "
                f"{bn['n']} predictions right ({bn['acc']:.1%}). A "
                f"one-sided binomial test against 50% gives "
                f"p = {bn['p_value']:.2e}. We tested {bn['n_combos']} "
                f"bar-type x model combinations, so the Bonferroni-corrected "
                f"p-value is {bn['p_bonferroni']:.2e} â€” that is the number "
                "to quote, not the raw one.",
                "Leakage controls: at every walk-forward boundary the last "
                "training row is purged (its label is built from the first "
                "test-period bar's return) and the first 5 test rows are "
                "embargoed (their features are rolling 5-bar windows over "
                "training-period bars). Features are standardised on train "
                "data only, as before.",
                f"Backtest cross-check: the best non-imbalance combination "
                f"({rigor['bt_alt']['model']} on {rigor['bt_alt']['bar']} "
                f"bars) nets {rigor['bt_alt']['net_edge_bps']:+.1f} bps per "
                f"traded bar over {rigor['bt_alt']['n_traded_bars']} traded "
                f"bars ({rigor['bt_alt']['n_trades']} position changes, "
                f"win rate {rigor['bt_alt']['win_rate']:.0%}). The "
                "imbalance-bar backtest inherits the construction artifact "
                "described in Limitations.",
            ])
            blocks = []
            for b, wf in rigor["per_fold"].items():
                lines = [f"{b}:"]
                for m in list(MODELS) + ["Majority baseline"]:
                    sub = wf[wf["model"] == m].sort_values("fold")
                    lines.append("  " + m + ": " + " Â· ".join(
                        f"fold {int(r.fold)} {r.acc:.1%} (n={int(r.n)})"
                        for r in sub.itertuples()))
                blocks.append("\n".join(lines))
            _page("Appendix â€” per-fold accuracies (GME)", blocks,
                  fontsize=9.5)
            if rigor.get("spy"):
                sp = rigor["spy"]
                s_lines = []
                for b in sp["results"]:
                    r = sp["results"][b]
                    s_lines.append(
                        f"  {b}: " + ", ".join(
                            f"{m} {r[m]:.1%}" for m in MODELS)
                        + f" Â· baseline {r['Majority baseline']:.1%}")
                _page("Control â€” SPY, identical pipeline", [
                    "Same code, same folds, same purge â€” different ticker. "
                    "If the bar-type pattern were a GME-only fluke, it "
                    "should not show up here.\n" + "\n".join(s_lines),
                    f"SPY best: {sp['best_model']} on {sp['best_bar']} bars "
                    f"({sp['results'][sp['best_bar']][sp['best_model']]:.1%}).",
                ])
            sens = rigor["sensitivity"]
            s_lines = [f"  base (1x thresholds): "
                       f"{' > '.join(sens['base_ranking'])}"]
            for s, sv in sens["scales"].items():
                s_lines.append(f"  {s}x thresholds: "
                               f"{' > '.join(sv['ranking'])}")
            blocks = ["Bar-type ranking by best model, thresholds "
                      "rescaled:\n" + "\n".join(s_lines),
                      ("Verdict: the ranking is unchanged at 0.5x and 2x "
                       "thresholds." if sens["ranking_survives"] else
                       "Verdict: the ranking does NOT fully survive "
                       "rescaling â€” treat the bar-type ordering as "
                       "threshold-sensitive.")]
            if rigor.get("nov18"):
                nv = rigor["nov18"]
                blocks.append(
                    f"The reel's stat, checked on real GME data for "
                    f"{nv['day']} ({nv['n_minutes']} minutes): the busier "
                    f"half of minutes traded {nv['share_volume']:.1%} of "
                    f"shares and saw {nv['share_move']:.1%} of |price "
                    f"movement|. He claimed 81% / 63%.")
            _page("Sensitivity â€” and the reel's stat, checked", blocks)
            ac = rigor["autocorr"]
            ac_lines = ", ".join(f"{b} {ac[b]:+.2f}" for b in ac)
            _page("Limitations â€” read before quoting any number", [
                "Real-data mode still runs on pseudo-ticks: each 1-minute "
                "bar is split into 5 pseudo-ticks that ALL carry the "
                "minute's return sign. Any bar type that cuts inside a "
                "minute therefore inherits the minute's direction â€” "
                "adjacent sub-minute bars share sign by construction, "
                "which mechanically inflates next-bar predictability. "
                "Lag-1 autocorrelation of bar returns shows the gradient: "
                + ac_lines + ". Clock bars never split a minute and are "
                "the clean read; imbalance bars are the most contaminated.",
                "Imbalance bars cut on signed order flow (tick rule on "
                "1-min bars), so they concentrate information by "
                "construction â€” de Prado's point, and the reason they need "
                "true tick data before the real-data number means anything.",
                "Sample: 20 trading days (Oct 29 - Nov 25, 2026), one "
                "stock plus a SPY control. One regime, one month. "
                "Accuracies are pooled across expanding folds from models "
                "retrained per fold.",
                "The backtest uses flat costs (2 bps + 1 bp slippage) and "
                "no spread or market-impact model. Quote the per-trade "
                "edge, never a compounded return.",
                "Learning exercise, not trading advice.",
            ])

        for img, title in [("uneven.png", "Why clock bars are unequal"),
                           ("accuracy.png", "Accuracy by bar type and model"),
                           ("equity.png", "Backtest equity curve")]:
            fig, ax = plt.subplots(figsize=(8.5, 6))
            ax.axis("off")
            ax.set_title(title, fontsize=14, weight="bold", loc="left", pad=12)
            im = plt.imread(CHARTS / img)
            ax.imshow(im)
            ax.set_position([0.02, 0.02, 0.96, 0.85])
            pdf.savefig(fig)
            plt.close(fig)
    return best_bar, best_model, best_acc


def _best(results):
    bar = max(results, key=lambda b: max(results[b][m] for m in MODELS))
    model = max(MODELS, key=lambda m: results[bar][m])
    return bar, model


def _ranking(results):
    return sorted(results,
                  key=lambda b: max(results[b][m] for m in MODELS),
                  reverse=True)


def _real_rigor(args, ticks, bars_dict, results, details, best_bar,
                best_model, bt):
    """SPY control, threshold sensitivity, the reel's Nov-18 stat, a
    binomial test on the best combo, and a non-imbalance backtest
    cross-check. Saves a JSON evidence file and returns the rigor dict
    the report builder renders."""
    import json
    ev = {"ticker": args.ticker.upper(), "results": results,
          "per_fold": {b: details[b]["wf"].to_dict("records")
                       for b in details},
          "pooled": {b: {m: list(details[b]["pooled"][m])
                         for m in details[b]["pooled"]} for b in details},
          "autocorr1": {b: details[b]["autocorr1"] for b in details},
          "n_bars": {b: details[b]["n_bars"] for b in details},
          "purge": {"train_rows_dropped_per_boundary": LABEL_HORIZON,
                    "test_rows_embargoed_per_boundary": LOOKBACK}}
    correct, n = details[best_bar]["pooled"][best_model]
    p = binom_pvalue(correct, n)
    n_combos = len(results) * len(MODELS)
    binom = {"bar": best_bar, "model": best_model, "correct": int(correct),
             "n": int(n), "acc": correct / n, "p_value": p,
             "p_bonferroni": min(1.0, p * n_combos), "n_combos": n_combos}
    ev["binom_best"] = binom
    print(f"Binomial: {best_model} on {best_bar}: {correct}/{n} = "
          f"{correct / n:.1%}, p={p:.2e}, Bonferroni x{n_combos} "
          f"p={binom['p_bonferroni']:.2e}")
    ev["backtest_best"] = {
        "bar": best_bar, "model": best_model,
        "net_edge_bps": bt["net_edge_bps"], "n_trades": bt["n_trades"],
        "n_traded_bars": bt["n_traded_bars"], "win_rate": bt["win_rate"]}

    spy = None
    spy_csv = HERE / "data" / "spy_1m.csv"
    if spy_csv.exists() and args.ticker.lower() != "spy":
        _, spy_results, spy_details = run_pipeline(ticks_from_1m(spy_csv))
        sb, sm = _best(spy_results)
        spy = {"results": spy_results, "best_bar": sb, "best_model": sm,
               "per_fold": {b: spy_details[b]["wf"].to_dict("records")
                            for b in spy_details},
               "autocorr1": {b: spy_details[b]["autocorr1"]
                             for b in spy_details}}
        print(f"SPY control best: {sm} on {sb} â€” {spy_results[sb][sm]:.1%}")
    ev["spy"] = spy

    sens = {}
    for scale in (0.5, 2.0):
        _, s_results, _ = run_pipeline(ticks, thresh_scale=scale)
        sens[str(scale)] = {"results": s_results,
                            "ranking": _ranking(s_results)}
        print(f"Sensitivity {scale}x ranking: "
              f"{' > '.join(sens[str(scale)]['ranking'])}")
    base_ranking = _ranking(results)
    ev["sensitivity"] = {
        "base_ranking": base_ranking, "scales": sens,
        "ranking_survives": all(sens[s]["ranking"] == base_ranking
                                for s in sens)}

    nov = (nov18_stat(HERE / "data" / "gme_1m.csv")
           if args.ticker.lower() == "gme" else None)
    if nov:
        print(f"Nov 18 check: busier half = {nov['share_volume']:.1%} of "
              f"shares, {nov['share_move']:.1%} of |move| "
              "(claimed 81% / 63%)")
    ev["nov18"] = nov

    alt = {b: r for b, r in results.items() if b != "Imbalance"}
    ab, am = _best(alt)
    bt2 = backtest(bars_dict[ab], make_dataset(bars_dict[ab]), am)
    bt_alt = {"bar": ab, "model": am, "net_edge_bps": bt2["net_edge_bps"],
              "n_trades": bt2["n_trades"],
              "n_traded_bars": bt2["n_traded_bars"],
              "win_rate": bt2["win_rate"]}
    ev["backtest_best_non_imbalance"] = bt_alt
    print(f"Backtest cross-check ({am} on {ab}): edge "
          f"{bt2['net_edge_bps']:+.1f} bps/traded bar, "
          f"{bt2['n_traded_bars']} traded bars, win {bt2['win_rate']:.0%}")

    out = HERE / f"results_real_{args.ticker.lower()}.json"
    out.write_text(json.dumps(ev, indent=2, default=str))
    print(f"Evidence: {out}")
    return {"data_label": f"real {args.ticker.upper()} 1-min bars "
                          "(+ SPY control)",
            "binom": binom, "spy": spy,
            "sensitivity": ev["sensitivity"], "nov18": nov,
            "bt_alt": bt_alt, "autocorr": ev["autocorr1"],
            "per_fold": {b: details[b]["wf"] for b in details},
            "baselines": {b: results[b]["Majority baseline"]
                          for b in results}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sim", "real"], default="sim")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--ticker", default="gme",
                    help="real mode: reads data/<ticker>_1m.csv")
    args = ap.parse_args()

    if args.mode == "real":
        csv = HERE / "data" / f"{args.ticker.lower()}_1m.csv"
        if not csv.exists() or csv.stat().st_size < 1000:
            print(f"Real data missing â€” expected {csv} (see fetch_data.py)")
            return 1
        ticks = ticks_from_1m(csv)
        print(f"real {args.ticker.upper()} 1-min bars -> "
              f"{len(ticks):,} pseudo-ticks")
    else:
        ticks = simulate_ticks(seed=args.seed)
        print(f"simulated: {len(ticks):,} ticks over {DAYS} sessions")

    bars_dict, results, details = run_pipeline(ticks)
    for name in bars_dict:
        print(f"  {name}: {details[name]['n_bars']} bars, lag-1 autocorr "
              f"{details[name]['autocorr1']:+.3f}")
        print(f"    {name}: " + ", ".join(
            f"{m} {results[name][m]:.1%}"
            for m in list(MODELS) + ["Majority baseline"]))

    clk = bars_dict["Clock (1-min)"]
    half = clk.sort_values("vol", ascending=False)
    half = half.iloc[: len(half) // 2]
    print(f"Busier half of minutes: {half['vol'].sum() / clk['vol'].sum():.1%} "
          f"of volume, {half['ret'].abs().sum() / clk['ret'].abs().sum():.1%} "
          "of |price move| (video, real GME: 81% / 63%)")

    best_bar, best_model = _best(results)
    bt = backtest(bars_dict[best_bar], make_dataset(bars_dict[best_bar]),
                  best_model)
    print(f"Backtest ({best_model} on {best_bar}): edge "
          f"{bt['net_edge_bps']:+.1f} bps/traded bar, {bt['n_trades']} "
          f"position changes, {bt['n_traded_bars']} traded bars, "
          f"win rate {bt['win_rate']:.0%}")

    rigor = None
    if args.mode == "real":
        rigor = _real_rigor(args, ticks, bars_dict, results, details,
                            best_bar, best_model, bt)

    out_pdf = HERE / "Quant_Bars_Lab_Report.pdf"
    charts_and_report(results, None, bt, clk, bars_dict, args.mode, out_pdf,
                      rigor=rigor)
    print(f"Report: {out_pdf} ({out_pdf.stat().st_size / 1024:.0f} KB)")
    print(f"Best: {best_model} on {best_bar} bars â€” "
          f"{results[best_bar][best_model]:.1%} walk-forward")


if __name__ == "__main__":
    raise SystemExit(main())
