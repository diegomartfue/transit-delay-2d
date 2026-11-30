"""End-to-end experiment: data -> windows -> train -> evaluate -> significance check.

Models compared (all get the same inputs):
  Persistence  "delay stays what it is now" (no training)
  Linear       ridge regression on the flattened grid (is a neural net even needed?)
  LSTM         grid flattened to one 1D sequence
  LSTM-stops   ablation: LSTM over stops, P trips as features (2D info, no convolution)
  CNN-2D       grid kept as a 2D image (trips x stops)

Usage:
  python -m src.run_experiment --data data/mbta_111_inbound.csv --drop-last-stop --out results_111
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.dataset import load_days, make_windows, chronological_split
from src.models import LSTMModel, LSTMStopsModel, CNNModel, FoldCNN, fit_linear, n_params, cnn_channels_for

torch.set_num_threads(os.cpu_count() or 1)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NEURAL = {"LSTM": LSTMModel, "LSTM-stops": LSTMStopsModel, "CNN-2D": CNNModel, "FoldCNN": FoldCNN}
ALL_MODELS = ["Persistence", "Linear", "LSTM", "LSTM-stops", "CNN-2D", "FoldCNN"]
COMPARISONS = [("LSTM", "CNN-2D"), ("LSTM-stops", "CNN-2D"), ("LSTM", "LSTM-stops"),
               ("LSTM", "FoldCNN"), ("FoldCNN", "CNN-2D"),
               ("LSTM", "Linear"), ("CNN-2D", "Linear"), ("Linear", "Persistence")]


def to_tensors(w, g_scale, y_scale):
    return tuple(torch.tensor(a).to(DEVICE) for a in (w["grid"] / g_scale, w["extra"], w["y"] / y_scale))


def train_model(model, tr, va, epochs=30, patience=5, bs=256, lr=1e-3, seed=0):
    """Adam + MSE; keeps the weights with the best validation loss (early stopping)."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best, best_state, bad = float("inf"), None, 0
    n = len(tr[0])
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)  # shuffling *within* the training period is fine
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(tr[0][idx], tr[1][idx]), tr[2][idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(va[0], va[1]), va[2]).item()
        if v < best - 1e-5:
            best, best_state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, ep + 1, best


def day_bootstrap(abs_err, day, n_boot=2000, seed=0):
    """Resample whole test DAYS with replacement (windows from the same day are correlated,
    so resampling single windows would overstate confidence).
    abs_err: (seeds, N, H) absolute errors. Returns (n_boot, H) MAE, averaged over seeds."""
    rng = np.random.default_rng(seed)
    days = np.unique(day)
    sums = np.stack([abs_err[:, day == d].sum(1) for d in days], 1)   # (seeds, n_days, H)
    cnts = np.array([(day == d).sum() for d in days])                   # (n_days,)
    idx = rng.integers(0, len(days), size=(n_boot, len(days)))
    s = sums[:, idx].sum(2)                                             # (seeds, n_boot, H)
    c = cnts[idx].sum(1)[None, :, None]
    return (s / c).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic_route.csv")
    ap.add_argument("--P", type=int, default=8, help="past trips (grid rows)")
    ap.add_argument("--K", type=int, default=4, help="past timepoints (grid columns)")
    ap.add_argument("--H", type=int, default=4, help="timepoints ahead to predict")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--drop-last-stop", action="store_true", help="exclude the terminal timepoint")
    ap.add_argument("--split", choices=["date", "random"], default="date",
                    help="date: train on earlier days, test on later days (default). random: windows "
                         "assigned to train/val/test at random, as in ArrivalNet")
    ap.add_argument("--models", nargs="+", default=["Persistence", "Linear", "LSTM", "LSTM-stops", "CNN-2D"],
                    choices=ALL_MODELS)
    ap.add_argument("--cnn-params", type=int, default=0,
                    help="size the CNN to about this many parameters (0 = fixed 24 channels)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if not os.path.exists(a.data):
        from src.simulate import simulate
        print("No data file found; generating SYNTHETIC data ->", a.data)
        simulate().to_csv(a.data, index=False)

    days = load_days(a.data, drop_last_stop=a.drop_last_stop)
    if a.split == "date":
        tr_d, va_d, te_d = chronological_split(days)
        print(f"days: train {len(tr_d)} ({tr_d[0]['date'].date()}..{tr_d[-1]['date'].date()}), "
              f"val {len(va_d)}, test {len(te_d)} ({te_d[0]['date'].date()}..{te_d[-1]['date'].date()}) | "
              f"timepoints used: {days[0]['D'].shape[1]}")
        W = {k: make_windows(d, a.P, a.K, a.H) for k, d in [("train", tr_d), ("val", va_d), ("test", te_d)]}
    else:
        # random split of windows (ArrivalNet style): the same days appear in train and test
        allw = make_windows(days, a.P, a.K, a.H)
        n = len(allw["y"])
        perm = np.random.default_rng(0).permutation(n)
        cut1, cut2 = int(0.70 * n), int(0.85 * n)
        parts = {"train": perm[:cut1], "val": perm[cut1:cut2], "test": perm[cut2:]}
        W = {k: {f: (v[idx] if isinstance(v, np.ndarray) else v) for f, v in allw.items()}
             for k, idx in parts.items()}
        print(f"RANDOM split over {len(days)} days ({days[0]['date'].date()}..{days[-1]['date'].date()}) | "
              f"timepoints used: {days[0]['D'].shape[1]}")
    print({k: len(v["y"]) for k, v in W.items()}, "samples | device:", DEVICE,
          f"| hidden (not-yet-known) grid cells: {W['train']['masked_share']:.1%}")

    # normalization stats from TRAIN ONLY (no peeking at val/test)
    g_scale = float(W["train"]["grid"].std())
    y_scale = float(W["train"]["y"].std())
    T = {k: to_tensors(v, g_scale, y_scale) for k, v in W.items()}

    te = W["test"]
    true = te["cur"][:, None] + te["y"]                     # actual future delays (s)
    preds = {"Persistence": [np.repeat(te["cur"][:, None], a.H, axis=1)]}
    info = {}

    if "Linear" in a.models:
        lin, alpha, vmse = fit_linear(W["train"]["grid"] / g_scale, W["train"]["extra"], W["train"]["y"] / y_scale,
                                      W["val"]["grid"] / g_scale, W["val"]["extra"], W["val"]["y"] / y_scale)
        preds["Linear"] = [te["cur"][:, None] + lin(te["grid"] / g_scale, te["extra"]) * y_scale]
        info["Linear"] = {"params": (a.P * a.K + 4) * a.H, "alpha": alpha, "val_mse": round(vmse, 4)}
        print(f"Linear: ridge alpha {alpha}, val MSE {vmse:.4f}")

    for name in [m for m in a.models if m in NEURAL]:
        cls = NEURAL[name]
        preds[name] = []
        for seed in range(a.seeds):
            torch.manual_seed(seed)
            if name == "CNN-2D" and a.cnn_params:
                m = cls(a.P, a.K, a.H, ch=cnn_channels_for(a.cnn_params, a.P, a.K, a.H)).to(DEVICE)
            else:
                m = cls(a.P, a.K, a.H).to(DEVICE)
            t0 = time.time()
            m, ep, vloss = train_model(m, T["train"], T["val"], epochs=a.epochs, patience=a.patience,
                                       lr=a.lr, seed=seed)
            m.eval()
            with torch.no_grad():
                d = m(T["test"][0], T["test"][1]).cpu().numpy() * y_scale
            preds[name].append(te["cur"][:, None] + d)
            run = dict(seed=seed, epochs=ep, val_mse=round(vloss, 4), secs=round(time.time() - t0, 1))
            if name == "FoldCNN":
                run["fft_periods"] = m.last_periods        # cycle lengths found on the test set
            info.setdefault(name, {"params": n_params(m), "runs": []})["runs"].append(run)
            print(f"{name} seed {seed}: {ep} epochs, val MSE {vloss:.4f}, {time.time() - t0:.0f}s")

    # --- metrics per model / subset / horizon (mean ± std over seeds) ---
    rows = []
    for name, plist in preds.items():
        for subset, mask in [("all", None), ("peak", te["peak"]), ("off-peak", ~te["peak"])]:
            for h in range(a.H):
                maes, rmses = [], []
                for p in plist:
                    e = (p - true)[:, h] if mask is None else (p - true)[mask, h]
                    maes.append(np.abs(e).mean())
                    rmses.append(np.sqrt((e ** 2).mean()))
                rows.append(dict(model=name, subset=subset, horizon=h + 1,
                                 mae_mean=np.mean(maes), mae_std=np.std(maes),
                                 rmse_mean=np.mean(rmses), rmse_std=np.std(rmses)))
    res = pd.DataFrame(rows)
    res.to_csv(f"{a.out}/metrics.csv", index=False)

    # --- significance: day-level bootstrap of MAE differences ---
    boot = {n: day_bootstrap(np.abs(np.stack(p) - true[None]), te["day"]) for n, p in preds.items()}
    brows = []
    for A, B in [c for c in COMPARISONS if c[0] in preds and c[1] in preds]:
        diff = boot[A] - boot[B]                            # negative = A has lower error
        for h in range(a.H):
            lo, hi = np.percentile(diff[:, h], [2.5, 97.5])
            brows.append(dict(comparison=f"{A} - {B}", horizon=h + 1, mae_diff=diff[:, h].mean(),
                              ci_low=lo, ci_high=hi, significant=bool(hi < 0 or lo > 0)))
    bres = pd.DataFrame(brows)
    bres.to_csv(f"{a.out}/significance.csv", index=False)

    json.dump(dict(args=vars(a), g_scale=g_scale, y_scale=y_scale, models=info,
                   n_samples={k: len(v["y"]) for k, v in W.items()},
                   n_test_days=int(len(np.unique(te["day"]))),
                   test_peak_share=float(te["peak"].mean()),
                   masked_share=W["train"]["masked_share"]),
              open(f"{a.out}/run_info.json", "w"), indent=2)
    np.savez(f"{a.out}/test_predictions.npz", true=true, cur=te["cur"], peak=te["peak"],
             **{k.replace("-", "_"): np.mean(v, axis=0) for k, v in preds.items()})

    order = [m for m in ALL_MODELS if m in preds]
    print("\nTest MAE (seconds), rows = timepoints ahead:")
    print(res[res.subset == "all"].pivot(index="horizon", columns="model", values="mae_mean")[order].round(1))
    print("\nMAE difference A - B with 95% CI over test days (negative = A better; * = CI excludes 0):")
    bres["txt"] = bres.apply(lambda r: f"{r.mae_diff:+6.1f} [{r.ci_low:+.1f}, {r.ci_high:+.1f}]"
                             + ("*" if r.significant else " "), axis=1)
    print(bres.pivot(index="comparison", columns="horizon", values="txt")
          .loc[list(dict.fromkeys(bres.comparison))].to_string())


if __name__ == "__main__":
    main()
