"""Summary figures for the poster and report, built from results/route_*/.

Usage (from code/):
  python make_figures.py --style report   # small fonts, for the 2-page report
  python make_figures.py --style poster   # large fonts, for the 36x24 poster
  add --data ../data/mbta_111_inbound.csv to also draw an example input grid
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Validated categorical palette (fixed order) + neutral gray for the no-model baseline.
C = {"LSTM": "#257de0", "CNN-2D": "#f47230", "LSTM-stops": "#00b894", "Linear": "#f2a600",
     "Persistence": "#8a8a8a"}
MARK = {"LSTM": "o", "CNN-2D": "s", "LSTM-stops": "^", "Linear": "D", "Persistence": "x"}
ORDER = ["Persistence", "Linear", "LSTM", "LSTM-stops", "CNN-2D"]
ROUTES = [("111", "Route 111 Inbound"), ("28", "Route 28 Inbound")]
INK, GRID = "#1a1a1a", "#e3e3e3"

# ArrivalNet (Li, Wolf & Wang, 2024), Tables II-III, average MAE in seconds
PAPER = {"Dresden bus": (54.4, 35.85), "Dresden tram": (53.8, 34.45)}  # (LSTM, ArrivalNet-3 CNN)


def style(kind):
    s = 1.0 if kind == "report" else 2.6
    plt.rcParams.update({"font.size": 8 * s, "axes.titlesize": 8.5 * s, "axes.labelsize": 8 * s,
                         "xtick.labelsize": 7 * s, "ytick.labelsize": 7 * s, "legend.fontsize": 7 * s,
                         "axes.edgecolor": "#888888", "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": GRID,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    return s


def load(res_dir, r):
    m = pd.read_csv(f"{res_dir}/route_{r}/metrics.csv")
    sig = pd.read_csv(f"{res_dir}/route_{r}/significance.csv")
    return m, sig


def fig_paper_vs_ours(res_dir, out, s, size):
    rows = [(f"Paper: {k}", 100 * (l - c) / l, "paper") for k, (l, c) in PAPER.items()]
    for r, name in ROUTES:
        a = load(res_dir, r)[0]
        a = a[a.subset == "all"].groupby("model").mae_mean.mean()
        rows.append((f"Ours: MBTA {name.split(' Inbound')[0].lower()}",
                     100 * (a["LSTM"] - a["CNN-2D"]) / a["LSTM"], "ours"))
    fig, ax = plt.subplots(figsize=size)
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, kind) in zip(y, rows):
        ax.barh(yi, v, height=0.6, color=C["LSTM"] if kind == "paper" else C["CNN-2D"])
        ax.text(max(v, 0) + 1, yi, f"{v:+.1f}%", va="center", ha="left",
                fontsize=plt.rcParams["font.size"])
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-4, 46)
    ax.set_xlabel("MAE reduction, 2D CNN vs. LSTM (%)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_mae_horizon(res_dir, out, s, size):
    fig, axes = plt.subplots(1, 2, figsize=size, sharey=False)
    for ax, (r, name) in zip(axes, ROUTES):
        a = load(res_dir, r)[0]
        a = a[a.subset == "all"]
        for mname in ORDER:
            g = a[a.model == mname]
            ax.errorbar(g.horizon, g.mae_mean, yerr=g.mae_std, marker=MARK[mname], ms=4 * s, lw=1.6 * s / 1.3,
                        capsize=2 * s, color=C[mname], label=mname)
        ax.set_title(name)
        ax.set_xlabel("Timepoints ahead")
        ax.set_xticks([1, 2, 3, 4])
    axes[0].set_ylabel("Test MAE (seconds)")
    h, l = axes[0].get_legend_handles_labels()
    ncol = 5
    fig.legend(h, l, loc="upper center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88 if s < 2 else 0.85))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_ci(res_dir, out, s, size):
    comps = [("LSTM - CNN-2D", "LSTM minus CNN-2D", C["LSTM"], "o"),
             ("LSTM-stops - CNN-2D", "LSTM-stops minus CNN-2D", C["LSTM-stops"], "^")]
    fig, axes = plt.subplots(1, 2, figsize=size, sharey=True)
    for ax, (r, name) in zip(axes, ROUTES):
        sig = load(res_dir, r)[1]
        for k, (comp, lab, col, mk) in enumerate(comps):
            g = sig[sig.comparison == comp]
            x = g.horizon + (k - 0.5) * 0.22
            ax.errorbar(x, g.mae_diff, yerr=[g.mae_diff - g.ci_low, g.ci_high - g.mae_diff], fmt=mk,
                        ms=4 * s, capsize=2.5 * s, lw=1.2 * s / 1.2, color=col, label=lab)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(name)
        ax.set_xlabel("Timepoints ahead")
        ax.set_xticks([1, 2, 3, 4])
    axes[0].set_ylabel("MAE difference (s)\n< 0: CNN-2D worse")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2 if s < 2 else 1, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86 if s < 2 else 0.86))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_grid(data, out, s, size, P=8, K=4):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from src.dataset import load_days
    days = load_days(data, drop_last_stop=True)
    D, tod = days[3]["D"], days[3]["tod"]
    j = int(np.argmin(np.abs(tod - 8.0)))  # a morning-peak trip
    s_ = 5
    g = D[j - P + 1:j + 1, s_ - K + 1:s_ + 1] / 60
    fig, ax = plt.subplots(figsize=size)
    im = ax.imshow(g, cmap="Oranges", aspect="auto")
    for (i, k), v in np.ndenumerate(g):
        ax.text(k, i, f"{v:.1f}", ha="center", va="center", fontsize=plt.rcParams["font.size"] * 0.9,
                color="white" if v > g.max() * 0.6 else INK)
    ax.set_xticks(range(K))
    ax.set_xticklabels([f"s-{K - 1 - k}" if k < K - 1 else "s (now)" for k in range(K)])
    ax.set_yticks(range(P))
    ax.set_yticklabels([f"trip -{P - 1 - i}" if i < P - 1 else "current" for i in range(P)])
    ax.set_xlabel("Recent timepoints")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05)
    cb.set_label("Delay (min)")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def _avg(d):
    m = pd.read_csv(f"{d}/metrics.csv")
    return m[m.subset == "all"].groupby("model").mae_mean.mean()


def ruled_out_rows(res_dir):
    """(label, [(value %, marker kind, route)]) for every condition we tested.
    value = 100 * (2D model MAE - LSTM MAE) / LSTM MAE, averaged over horizons; < 0 means 2D is better."""
    X = f"{res_dir}/extra"
    pc = lambda a, m="CNN-2D": 100 * (a[m] - a["LSTM"]) / a["LSTM"]
    rows = [("Paper (Dresden)", [(100 * (c - l) / l, "paper", k.split()[-1]) for k, (l, c) in PAPER.items()])]
    rows.append(("Main result", [(pc(_avg(f"{res_dir}/route_{r}")), "cnn", r) for r, _ in ROUTES]))
    rows.append(("E1 random split", [(pc(_avg(f"{X}/random_split/route_{r}")), "cnn", r) for r, _ in ROUTES]))
    rows.append(("E2 history 4-32", [(pc(_avg(f"{X}/history/route_{r}_P{P}")), "cnn", r)
                                            for r, _ in ROUTES for P in [4, 8, 16, 32]]))
    rows.append(("E3 matched CNN", [(pc(_avg(f"{X}/fair_cnn/route_{r}")), "cnn", r) for r, _ in ROUTES]))
    rows.append(("E4 more routes", [(pc(_avg(f"{X}/more_routes/route_{r}")), "cnn", r) for r in ["66", "22", "23"]]))
    rows.append(("E5 FFT folding", [(pc(_avg(f"{X}/history/route_{r}_P{P}"), "FoldCNN"), "fold", r)
                                               for r, _ in ROUTES for P in [4, 8, 16, 32]]))
    return rows


def fig_ruled_out(res_dir, out, s, size):
    rows = ruled_out_rows(res_dir)
    style_of = {"paper": (C["LSTM"], "D"), "cnn": (C["CNN-2D"], "o"), "fold": ("#ee7fac", "P")}
    fig, ax = plt.subplots(figsize=size)
    ax.axvspan(-3, 3, color="#f2f2f2", zorder=0)
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    for i, (label, pts) in enumerate(rows):
        y = len(rows) - 1 - i
        for v, kind, _ in pts:
            col, mk = style_of[kind]
            ax.plot(v, y, mk, color=col, ms=5.5 * s, alpha=0.85, mec="white", mew=0.6 * s, zorder=3)
        if label.startswith("Paper"):
            ax.annotate(f"{max(v for v, _, _ in pts):+.0f} to {min(v for v, _, _ in pts):+.0f}%",
                        (max(v for v, _, _ in pts), y), xytext=(8, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=plt.rcParams["font.size"] * 0.9, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(-40, 7)
    ax.set_xticks([-40, -30, -20, -10, 0])
    ax.set_xlabel("MAE change vs. LSTM (%), < 0 = 2D better")
    ours = [v for lab, pts in rows if not lab.startswith("Paper") for v, _, _ in pts]
    ax.annotate(f"all of ours: {min(ours):+.1f}% to {max(ours):+.1f}%", (0, len(rows) - 1.5), xytext=(-12, 0), textcoords="offset points",
                ha="right", va="center", fontsize=plt.rcParams["font.size"] * 0.85, color="#555555")
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", choices=["report", "poster"], default="report")
    ap.add_argument("--results", default="../results")
    ap.add_argument("--data", default=None)
    a = ap.parse_args()
    s = style(a.style)
    out = f"{a.results}/figures_{a.style}"
    os.makedirs(out, exist_ok=True)
    rep = a.style == "report"
    fig_paper_vs_ours(a.results, f"{out}/paper_vs_ours.png", s, (3.4, 1.7) if rep else (9.0, 3.3))
    fig_mae_horizon(a.results, f"{out}/mae_vs_horizon.png", s, (7.0, 2.4) if rep else (15.0, 4.7))
    fig_ci(a.results, f"{out}/cnn_vs_lstm_ci.png", s, (3.4, 2.3) if rep else (9.0, 4.6))
    if os.path.exists(f"{a.results}/extra/history"):
        fig_ruled_out(a.results, f"{out}/ruled_out.png", s, (3.5, 2.4) if rep else (9.0, 5.4))
    if a.data:
        fig_grid(a.data, f"{out}/input_grid.png", s, (3.0, 2.4) if rep else (7.2, 5.0))
    print("figures written to", out)
