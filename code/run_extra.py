"""Follow-up experiments (run from code/ after the main runs).

  E1 random_split  same setup as the main run, but windows split at random (as in ArrivalNet)
  E2 history       4, 8, 16, 32 previous trips; CNN resized to ~76k params; adds FoldCNN (FFT folding)
  E3 fair_cnn      CNN matched to the LSTM (~76k params), all networks: lr 5e-4, patience 8, up to 60 epochs
  E4 more_routes   routes 66, 22, 23 with the main settings
  (E5, FFT period folding, is the FoldCNN model inside E2)

Usage:
  python run_extra.py --data-dir ../data --out ../results/extra            # everything
  python run_extra.py --only history --seeds 1                             # one experiment, quick
"""
import argparse, os, subprocess, sys, time

MAIN = ["Persistence", "Linear", "LSTM", "LSTM-stops", "CNN-2D"]


def run(args, out, log):
    if os.path.exists(f"{out}/metrics.csv") and not log["force"]:
        print(f"  skip (already done): {out}")
        return
    cmd = [sys.executable, "-m", "src.run_experiment", *args, "--out", out]
    print("  $", " ".join(cmd[2:]))
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-3000:])
        raise SystemExit(f"failed: {out}")
    print(f"  done in {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--out", default="../results/extra")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--main-routes", nargs="+", default=["111", "28"])
    ap.add_argument("--more-routes", nargs="+", default=["66", "22", "23"])
    ap.add_argument("--history", nargs="+", type=int, default=[4, 8, 16, 32])
    ap.add_argument("--only", nargs="+", default=["random_split", "history", "fair_cnn", "more_routes"])
    ap.add_argument("--force", action="store_true", help="re-run experiments that already have results")
    a = ap.parse_args()
    log = {"force": a.force}
    data = lambda r: f"{a.data_dir}/mbta_{r}_inbound.csv"
    base = ["--drop-last-stop", "--seeds", str(a.seeds)]

    if "random_split" in a.only:
        print("\nE1: random split (ArrivalNet-style)")
        for r in a.main_routes:
            run(["--data", data(r), *base, "--split", "random", "--models", *MAIN],
                f"{a.out}/random_split/route_{r}", log)

    if "history" in a.only:
        print("\nE2 + E5: history length sweep, with FFT period folding (FoldCNN)")
        for r in a.main_routes:
            for P in a.history:
                run(["--data", data(r), *base, "--P", str(P), "--cnn-params", "76000",
                     "--models", "Persistence", "Linear", "LSTM", "CNN-2D", "FoldCNN"],
                    f"{a.out}/history/route_{r}_P{P}", log)

    if "fair_cnn" in a.only:
        print("\nE3: size-matched CNN with gentler training for every network")
        for r in a.main_routes:
            run(["--data", data(r), *base, "--cnn-params", "76000", "--lr", "5e-4", "--patience", "8",
                 "--epochs", "60", "--models", *MAIN], f"{a.out}/fair_cnn/route_{r}", log)

    if "more_routes" in a.only:
        print("\nE4: more routes")
        for r in a.more_routes:
            if not os.path.exists(data(r)):
                print(f"  missing {data(r)}: extract it with src.mbta first")
                continue
            run(["--data", data(r), *base, "--models", *MAIN], f"{a.out}/more_routes/route_{r}", log)
    print("\nAll requested experiments finished. Next: python summarize_extra.py")


if __name__ == "__main__":
    main()
