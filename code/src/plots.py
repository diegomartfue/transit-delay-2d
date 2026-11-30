"""Figures from a results folder.
Usage: python -m src.plots RESULTS_DIR "Label for titles"
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else "results"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "SYNTHETIC data"
COLORS = {"Persistence": "#8a8a8a", "Linear": "#f2a600", "LSTM": "#257de0",
          "LSTM-stops": "#00b894", "CNN-2D": "#f47230", "FoldCNN": "#ee7fac"}
ORDER = [m for m in COLORS]

res = pd.read_csv(f"{R}/metrics.csv")
models = [m for m in ORDER if m in set(res.model)]
H = sorted(res.horizon.unique())

# 1) error vs horizon
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, metric in zip(axes, ["mae", "rmse"]):
    for name in models:
        g = res[(res.subset == "all") & (res.model == name)]
        ax.errorbar(g.horizon, g[f"{metric}_mean"], yerr=g[f"{metric}_std"], marker="o",
                    capsize=3, label=name, color=COLORS[name])
    ax.set_xlabel("Timepoints ahead")
    ax.set_ylabel(f"{metric.upper()} (seconds)")
    ax.set_xticks(H)
    ax.grid(alpha=0.3)
axes[0].legend()
fig.suptitle(f"Test error vs. prediction horizon ({LABEL})")
fig.tight_layout()
fig.savefig(f"{R}/error_vs_horizon.png", dpi=150)

# 2) peak vs off-peak
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, subset in zip(axes, ["peak", "off-peak"]):
    for name in models:
        g = res[(res.subset == subset) & (res.model == name)]
        ax.plot(g.horizon, g.mae_mean, marker="o", label=name, color=COLORS[name])
    ax.set_title(subset)
    ax.set_xlabel("Timepoints ahead")
    ax.set_xticks(H)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("MAE (seconds)")
axes[0].legend()
fig.suptitle(f"Peak vs. off-peak MAE ({LABEL})")
fig.tight_layout()
fig.savefig(f"{R}/peak_vs_offpeak.png", dpi=150)

# 3) significance: MAE differences with 95% CIs
sig = pd.read_csv(f"{R}/significance.csv")
comps = list(dict.fromkeys(sig.comparison))
fig, ax = plt.subplots(figsize=(8, 0.6 * len(comps) * 1.4 + 1))
offsets = np.linspace(-0.25, 0.25, len(H))
for k, h in enumerate(H):
    g = sig[sig.horizon == h].set_index("comparison").loc[comps]
    y = np.arange(len(comps)) + offsets[k]
    ax.errorbar(g.mae_diff, y, xerr=[g.mae_diff - g.ci_low, g.ci_high - g.mae_diff],
                fmt="o", capsize=3, label=f"{h} ahead")
ax.axvline(0, color="k", lw=1)
ax.set_yticks(range(len(comps)))
ax.set_yticklabels(comps)
ax.invert_yaxis()
ax.set_xlabel("MAE difference A - B (seconds); left of 0 = A better")
ax.set_title(f"95% CIs over test days ({LABEL})")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(f"{R}/significance.png", dpi=150)

# 4) one peak-hour example forecast
p = np.load(f"{R}/test_predictions.npz")
cand = np.where(p["peak"] & (np.abs(p["true"][:, -1] - p["cur"]) > 60))[0]
idx = int(cand[0]) if len(cand) else 0
x = np.arange(0, p["true"].shape[1] + 1)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x, np.r_[p["cur"][idx], p["true"][idx]], "k-o", label="Actual")
for name in models:
    ax.plot(x, np.r_[p["cur"][idx], p[name.replace("-", "_")][idx]], "--o", color=COLORS[name], label=name)
ax.set_xlabel("Timepoints ahead (0 = current)")
ax.set_ylabel("Delay (seconds)")
ax.set_title(f"Example peak-hour forecast ({LABEL})")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{R}/example_forecast.png", dpi=150)
print("saved figures to", R)
