"""Turn a long-format arrivals CSV into model-ready windows.

Expected CSV columns (real or synthetic):
service_date, route_id, direction_id, trip_id, stop_sequence, scheduled_time, actual_time

Each sample is anchored at "trip j has just reached stop s":
- grid  : P x K delays. Rows = the last P trips (oldest first, current trip last),
          columns = the last K stops up to and including s. Only past observations.
- extra : time of day (sin, cos) and position along the route.
- y     : change in delay for trip j at stops s+1..s+H, relative to its delay at s.
          Predicting the *change* means persistence ("delay stays the same") = 0.
"""
import numpy as np
import pandas as pd


def load_days(csv_path, drop_last_stop=False):
    """drop_last_stop: remove the final timepoint (the terminal). Schedules have extra slack
    built in there, so delays collapse to ~0 at the end of the route; predicting that is a
    schedule quirk rather than a temporal pattern."""
    df = pd.read_csv(csv_path)
    for c in ["scheduled_time", "actual_time"]:
        df[c] = pd.to_datetime(df[c], format="ISO8601")
    df["delay_s"] = (df["actual_time"] - df["scheduled_time"]).dt.total_seconds()
    days = []
    for (date, _route, _dir), g in df.groupby(["service_date", "route_id", "direction_id"], sort=True):
        m = g.pivot_table(index="trip_id", columns="stop_sequence", values="delay_s")
        start = g.groupby("trip_id")["scheduled_time"].min().loc[m.index].sort_values()
        m = m.loc[start.index]
        # actual time in seconds; computed this way so it works for any pandas datetime unit
        g = g.assign(t=(g["actual_time"] - pd.Timestamp("1970-01-01")).dt.total_seconds())
        A = g.pivot_table(index="trip_id", columns="stop_sequence", values="t").loc[start.index]
        tod = ((start - start.dt.normalize()).dt.total_seconds() / 3600).to_numpy()
        date = pd.Timestamp(date)
        Dm, Am = m.to_numpy(float), A.to_numpy(float)
        if drop_last_stop:
            Dm, Am = Dm[:, :-1], Am[:, :-1]
        days.append(dict(date=date, D=Dm, A=Am, tod=tod,
                         weekday=date.dayofweek < 5))
    days.sort(key=lambda d: d["date"])
    return days


def is_peak(hour, weekday):
    return weekday and (7 <= hour < 9.5 or 16 <= hour < 19)


def mask_unknown(grid, times, now):
    """Hide cells not yet observed at prediction time `now`.

    A previous trip's delay at a stop is only known if that bus already got there
    (buses can pass each other) and the record exists. Unknown cells are filled with the
    same stop's value from the next-older trip, or the current trip's value if none.
    """
    grid = grid.copy()
    unknown = np.isnan(grid) | np.isnan(times) | (times > now)
    unknown[-1] = False  # current trip row is always known up to stop s
    for r in range(grid.shape[0] - 1):
        for c in np.where(unknown[r])[0]:
            grid[r, c] = grid[r - 1, c] if r > 0 else grid[-1, c]
    return grid, int(unknown.sum())


def make_windows(days, P=8, K=6, H=5):
    G, X, Y, CUR, PEAK, DAY = [], [], [], [], [], []
    n_masked = n_cells = 0
    for di, day in enumerate(days):
        D, tod = day["D"], day["tod"]
        A = day.get("A")
        T, S = D.shape
        for j in range(P - 1, T):
            for s in range(K - 1, S - H):
                grid = D[j - P + 1:j + 1, s - K + 1:s + 1]
                fut = D[j, s + 1:s + H + 1]
                cur_row = D[j, s - K + 1:s + 1]
                if np.isnan(cur_row).any() or np.isnan(fut).any():
                    continue  # current trip must be complete up to s, and targets must exist
                if A is not None:
                    grid, k = mask_unknown(grid, A[j - P + 1:j + 1, s - K + 1:s + 1], A[j, s])
                    n_masked += k
                    n_cells += grid.size
                elif np.isnan(grid).any():
                    continue
                cur = D[j, s]
                ang = 2 * np.pi * tod[j] / 24
                G.append(grid)
                X.append([np.sin(ang), np.cos(ang), s / (S - 1)])
                Y.append(fut - cur)
                CUR.append(cur)
                PEAK.append(is_peak(tod[j], day["weekday"]))
                DAY.append(di)
    return dict(grid=np.array(G, np.float32), extra=np.array(X, np.float32),
                y=np.array(Y, np.float32), cur=np.array(CUR, np.float32), peak=np.array(PEAK), day=np.array(DAY),
                masked_share=n_masked / max(n_cells, 1))


def chronological_split(days, train=0.70, val=0.15):
    n = len(days)
    a, b = int(n * train), int(n * (train + val))
    return days[:a], days[a:b], days[b:]
