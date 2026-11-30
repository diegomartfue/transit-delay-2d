"""Synthetic bus-route delay simulator (clearly labeled SYNTHETIC data).

Produces the same long-format CSV a real dataset would be converted into:
service_date, route_id, direction_id, trip_id, stop_sequence, scheduled_time, actual_time

Built-in patterns the models can learn:
- Delay carries forward along the route (a late bus stays late).
- Rush-hour congestion (weekday peaks around 8:00 and 17:30), stronger at some stops.
- A random "day factor" (weather, events) that makes a whole day busier or calmer.
- Bunching: a trip is affected by how late the previous trip was at the same stop.
- Schedule slack that lets buses recover a little time, plus random noise and rare incidents.
"""
import argparse
import numpy as np
import pandas as pd


def simulate(n_days=60, n_stops=20, headway_min=10, start_h=6, end_h=22, seed=0):
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2026-01-05")  # a Monday
    travel = rng.uniform(90, 180, size=n_stops - 1)   # scheduled seconds between stops
    stop_sens = rng.uniform(0.4, 1.6, size=n_stops)   # how congestion-prone each stop is
    rows = []
    for d in range(n_days):
        date = base + pd.Timedelta(days=d)
        weekday = date.dayofweek < 5
        day_factor = rng.lognormal(0, 0.35)
        prev = None
        for j, dep_min in enumerate(range(start_h * 60, end_h * 60, headway_min)):
            sched = dep_min * 60 + np.concatenate([[0], np.cumsum(travel)])
            delay = np.zeros(n_stops)
            for s in range(n_stops):
                hour = sched[s] / 3600
                peak = np.exp(-((hour - 8) ** 2) / 0.8) + np.exp(-((hour - 17.5) ** 2) / 1.2)
                peak *= 1.0 if weekday else 0.3
                congestion = 22 * peak * stop_sens[s] * day_factor
                prev_s = prev[s] if prev is not None else 0.0
                incident = rng.exponential(120) if rng.random() < 0.003 else 0.0
                if s == 0:
                    delay[s] = rng.normal(5, 15) + 0.3 * prev_s + incident
                else:
                    delay[s] = (0.93 * delay[s - 1] + congestion + 0.08 * prev_s
                                - 6 + rng.normal(0, 12) + incident)
                delay[s] = max(delay[s], -60)  # buses rarely run more than 1 min early
            for s in range(n_stops):
                st = date + pd.Timedelta(seconds=float(sched[s]))
                rows.append((date.date().isoformat(), "SIM1", 0, f"{date.date()}_{j:03d}", s + 1,
                             st.isoformat(), (st + pd.Timedelta(seconds=float(delay[s]))).isoformat()))
            prev = delay
    return pd.DataFrame(rows, columns=["service_date", "route_id", "direction_id", "trip_id",
                                       "stop_sequence", "scheduled_time", "actual_time"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic_route.csv")
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    df = simulate(n_days=a.days, seed=a.seed)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} rows to {a.out}")
