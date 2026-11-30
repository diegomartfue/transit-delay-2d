"""Summarize the follow-up experiments into one markdown report + figures.

Usage (from code/):  python summarize_extra.py [--results ../results]
Writes ../results/extra/summary.md and ../results/extra/fig_*.png

Main number throughout: "CNN vs LSTM (%)" = 100 * (CNN MAE - LSTM MAE) / LSTM MAE, using MAE averaged
over the 1-4 timepoint horizons. Negative = the 2D CNN is better (ArrivalNet reports about -34%).
"Sig." counts horizons whose 95% day-bootstrap CI excludes 0, as (favoring CNN / favoring LSTM).
"""
import argparse, json, os
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = {"Persistence": "#8a8a8a", "Linear": "#f2a600", "LSTM": "#257de0", "LSTM-stops": "#00b894",
     "CNN-2D": "#f47230", "FoldCNN": "#ee7fac"}
MARK = {"Persistence": "x", "Linear": "D", "LSTM": "o", "LSTM-stops": "^", "CNN-2D": "s", "FoldCNN": "P"}
INK = "#1a1a1a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e3e3e3", "axes.edgecolor": "#888888",
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def load(d):
    if not os.path.exists(f"{d}/metrics.csv"):
        return None
    m = pd.read_csv(f"{d}/metrics.csv")
    s = pd.read_csv(f"{d}/significance.csv")
    info = json.load(open(f"{d}/run_info.json"))
    avg = m[m.subset == "all"].groupby("model").mae_mean.mean()
    return dict(m=m, sig=s, info=info, avg=avg)


def pct(r, a="CNN-2D", b="LSTM"):
    return 100 * (r["avg"][a] - r["avg"][b]) / r["avg"][b]


def sig_counts(r, comp="LSTM - CNN-2D"):
    """(# horizons where B wins significantly, # where A wins) for comparison 'A - B'."""
    g = r["sig"][r["sig"].comparison == comp]
    return int(((g.ci_low > 0)).sum()), int(((g.ci_high < 0)).sum())


def fmt_sig(r, comp="LSTM - CNN-2D"):
    b_wins, a_wins = sig_counts(r, comp)
    return f"{b_wins} / {a_wins}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    a = ap.parse_args()
    R, X = a.results, f"{a.results}/extra"
    os.makedirs(X, exist_ok=True)
    lines = ["# Follow-up experiments", "",
             "**CNN vs LSTM (%)**: change in MAE (averaged over 1 to 4 timepoints ahead) of the 2D CNN relative "
             "to the LSTM. Negative means the CNN is better; ArrivalNet reports about -34% on buses. "
             "**Sig. (CNN / LSTM)**: number of horizons (out of 4) where the 95% day-bootstrap CI shows a "
             "significant win for the CNN / for the LSTM.", ""]

    # ---------- E1: random vs date split ----------
    rows = []
    for r in ["111", "28"]:
        for split, d in [("date (main)", f"{R}/route_{r}"), ("random", f"{X}/random_split/route_{r}")]:
            res = load(d)
            if res:
                rows.append(dict(route=r, split=split, LSTM=res["avg"]["LSTM"], CNN=res["avg"]["CNN-2D"],
                                 pct=pct(res), sig=fmt_sig(res),
                                 vs_persist=100 * (res["avg"]["LSTM"] - res["avg"]["Persistence"]) / res["avg"]["Persistence"]))
    if rows:
        df = pd.DataFrame(rows)
        lines += ["## E1. Does the split explain the gap with the paper?", "",
                  "| Route | Split | LSTM MAE | CNN MAE | CNN vs LSTM (%) | Sig. (CNN / LSTM) | LSTM vs persistence (%) |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {x.route} | {x.split} | {x.LSTM:.1f} | {x.CNN:.1f} | {x.pct:+.1f} | {x.sig} | {x.vs_persist:+.1f} |"
                  for x in df.itertuples()]
        lines.append("")
        fig, ax = plt.subplots(figsize=(6, 3))
        routes = list(dict.fromkeys(df.route))
        w = 0.36
        for k, (split, col) in enumerate([("date (main)", C["LSTM"]), ("random", C["CNN-2D"])]):
            vals = [df[(df.route == r) & (df.split == split)].pct.squeeze() if len(df[(df.route == r) & (df.split == split)]) else np.nan for r in routes]
            xs = np.arange(len(routes)) + (k - 0.5) * w
            ax.bar(xs, vals, width=w, color=col, label=f"{split} split")
            for x_, v in zip(xs, vals):
                if not np.isnan(v):
                    ax.annotate(f"{v:+.1f}%", (x_, v), xytext=(0, 3 if v >= 0 else -3),
                                textcoords="offset points", ha="center",
                                va="bottom" if v >= 0 else "top", fontsize=9)
        ax.axhline(0, color=INK, lw=0.8)
        ax.margins(y=0.25)
        ax.set_xticks(range(len(routes)))
        ax.set_xticklabels([f"Route {r}" for r in routes])
        ax.set_ylabel("CNN vs LSTM MAE (%)\n< 0: CNN better")
        ax.legend(frameon=False, fontsize=9, loc="upper right")
        fig.tight_layout()
        fig.savefig(f"{X}/fig_split_effect.png", dpi=200)
        plt.close(fig)

    # ---------- E2 + E5: history sweep with FoldCNN ----------
    rows, periods = [], Counter()
    for r in ["111", "28"]:
        for P in [4, 8, 16, 32]:
            res = load(f"{X}/history/route_{r}_P{P}")
            if not res:
                continue
            row = dict(route=r, P=P, **{k: res["avg"].get(k, np.nan) for k in ["Persistence", "Linear", "LSTM", "CNN-2D", "FoldCNN"]})
            row["cnn_pct"] = pct(res)
            row["fold_pct"] = pct(res, "FoldCNN") if "FoldCNN" in res["avg"] else np.nan
            row["sig"] = fmt_sig(res)
            row["fold_sig"] = fmt_sig(res, "LSTM - FoldCNN") if "FoldCNN" in res["avg"] else "-"
            row["cnn_params"] = res["info"]["models"].get("CNN-2D", {}).get("params")
            rows.append(row)
            for run in res["info"]["models"].get("FoldCNN", {}).get("runs", []):
                periods[(r, P, tuple(run.get("fft_periods") or []))] += 1
    if rows:
        df = pd.DataFrame(rows)
        lines += ["## E2 + E5. Longer history, and FFT period folding (FoldCNN)", "",
                  "CNN-2D is resized at every history length to about 76k parameters, the LSTM's size.", "",
                  "| Route | Trips (P) | LSTM | CNN-2D | FoldCNN | CNN vs LSTM (%) | Sig. CNN | FoldCNN vs LSTM (%) | Sig. FoldCNN (Fold / LSTM) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {x['route']} | {x['P']} | {x['LSTM']:.1f} | {x['CNN-2D']:.1f} | {x['FoldCNN']:.1f} | {x['cnn_pct']:+.1f} | {x['sig']} | {x['fold_pct']:+.1f} | {x['fold_sig']} |"
                  for x in df.to_dict("records")]
        lines += ["", "Cycle lengths (in time steps) that FoldCNN's FFT picked on the test set:", ""]
        for (r, P, per), n in sorted(periods.items()):
            lines.append(f"- route {r}, P={P}: {list(per)} ({n} seed{'s' if n > 1 else ''})")
        lines.append("")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, r in zip(axes, ["111", "28"]):
            g = df[df.route == r]
            for mname in ["Persistence", "Linear", "LSTM", "CNN-2D", "FoldCNN"]:
                ax.plot(g.P, g[mname], marker=MARK[mname], color=C[mname], label=mname, lw=2)
            ax.set_xscale("log", base=2)
            ax.set_xticks([4, 8, 16, 32])
            ax.set_xticklabels(["4", "8", "16", "32"])
            ax.set_xlabel("Previous trips in the input (P)")
            ax.set_title(f"Route {r} Inbound")
        axes[0].set_ylabel("Test MAE, avg over horizons (s)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=5, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.88))
        fig.savefig(f"{X}/fig_history_sweep.png", dpi=200)
        plt.close(fig)

    # ---------- E3: fair CNN ----------
    rows = []
    for r in ["111", "28"]:
        for setting, d in [("main (CNN 53k, lr 1e-3)", f"{R}/route_{r}"),
                           ("fair (CNN ~76k, lr 5e-4, patience 8)", f"{X}/fair_cnn/route_{r}")]:
            res = load(d)
            if res:
                cnn_runs = res["info"]["models"]["CNN-2D"]["runs"]
                rows.append(dict(route=r, setting=setting, LSTM=res["avg"]["LSTM"], CNN=res["avg"]["CNN-2D"],
                                 stops=res["avg"]["LSTM-stops"], pct=pct(res), sig=fmt_sig(res),
                                 params=res["info"]["models"]["CNN-2D"]["params"],
                                 epochs="/".join(str(x["epochs"]) for x in cnn_runs)))
    if rows:
        lines += ["## E3. A size-matched, gently trained CNN", "",
                  "| Route | Setting | CNN params | CNN epochs (per seed) | LSTM | LSTM-stops | CNN-2D | CNN vs LSTM (%) | Sig. (CNN / LSTM) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {x['route']} | {x['setting']} | {x['params']:,} | {x['epochs']} | {x['LSTM']:.1f} | {x['stops']:.1f} | {x['CNN']:.1f} | {x['pct']:+.1f} | {x['sig']} |"
                  for x in rows]
        lines.append("")

    # ---------- E4: more routes ----------
    rows = []
    for r, d in [("111", f"{R}/route_111"), ("28", f"{R}/route_28"),
                 ("66", f"{X}/more_routes/route_66"), ("22", f"{X}/more_routes/route_22"),
                 ("23", f"{X}/more_routes/route_23")]:
        res = load(d)
        if res:
            rows.append(dict(route=r, n_test=res["info"]["n_samples"]["test"], LSTM=res["avg"]["LSTM"],
                             CNN=res["avg"]["CNN-2D"], pct=pct(res), stops_pct=pct(res, "LSTM-stops"),
                             sig=fmt_sig(res),
                             vs_persist=100 * (res["avg"]["LSTM"] - res["avg"]["Persistence"]) / res["avg"]["Persistence"]))
    if rows:
        df = pd.DataFrame(rows)
        lines += ["## E4. Five routes", "",
                  "| Route | Test windows | LSTM | CNN-2D | CNN vs LSTM (%) | Sig. (CNN / LSTM) | LSTM-stops vs LSTM (%) | LSTM vs persistence (%) |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {x.route} | {x.n_test:,} | {x.LSTM:.1f} | {x.CNN:.1f} | {x.pct:+.1f} | {x.sig} | {x.stops_pct:+.1f} | {x.vs_persist:+.1f} |"
                  for x in df.itertuples()]
        lines += ["", f"Mean CNN vs LSTM across {len(df)} routes: **{df.pct.mean():+.1f}%** "
                  f"(range {df.pct.min():+.1f} to {df.pct.max():+.1f}).", ""]
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar([f"Route {r}" for r in df.route], df.pct, color=C["CNN-2D"], width=0.6)
        for i, v in enumerate(df.pct):
            ax.annotate(f"{v:+.1f}%", (i, v), xytext=(0, 3 if v >= 0 else -3), textcoords="offset points",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
        ax.axhline(0, color=INK, lw=0.8)
        ax.margins(y=0.25)
        ax.set_ylabel("CNN vs LSTM MAE (%)\n< 0: CNN better")
        fig.tight_layout()
        fig.savefig(f"{X}/fig_routes.png", dpi=200)
        plt.close(fig)

    os.makedirs(X, exist_ok=True)
    open(f"{X}/summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {X}/summary.md and figures")


if __name__ == "__main__":
    main()
