"""Convert raw MBTA 'Bus Arrival Departure Times' monthly CSVs into the pipeline's long format.

Raw columns used: service_date, route_id, direction_id, half_trip_id, time_point_id,
time_point_order, scheduled, actual. Times are stored as 1900-01-01T<clock>Z (local clock,
'1900-01-02' means after midnight), so we add them to service_date.

Keeps only trips that follow each route's most common timepoint pattern, so every trip has
the same stops in the same order (short-turn or detour variants are dropped).

Reads each raw file once, even when extracting several routes.

Usage:
  python -m src.mbta RAW1.csv RAW2.csv ... --routes 111 28 --direction Inbound --outdir data
  -> data/mbta_111_inbound.csv, data/mbta_28_inbound.csv
"""
import argparse
import os
import pandas as pd

BASE = pd.Timestamp("1900-01-01")
COLS = ["service_date", "route_id", "direction_id", "half_trip_id", "time_point_id",
        "time_point_order", "scheduled", "actual"]


def read_raw(paths, routes, direction):
    parts = []
    for p in paths:
        for chunk in pd.read_csv(p, dtype=str, usecols=COLS, chunksize=1_000_000):
            parts.append(chunk[chunk.route_id.isin(routes) & (chunk.direction_id == direction)])
        print(f"read {os.path.basename(p)}")
    return pd.concat(parts, ignore_index=True)


def convert_route(df):
    df = df.copy()
    df["time_point_order"] = df["time_point_order"].astype(int)
    df = df.sort_values(["service_date", "half_trip_id", "time_point_order"])

    seq = df.groupby(["service_date", "half_trip_id"])["time_point_id"].apply(tuple)
    pattern = seq.value_counts().index[0]
    keep = seq[seq == pattern].index
    df = df.set_index(["service_date", "half_trip_id"]).loc[keep].reset_index()

    date = pd.to_datetime(df["service_date"])
    for c in ["scheduled", "actual"]:
        clock = pd.to_datetime(df[c], format="ISO8601").dt.tz_localize(None) - BASE
        df[c + "_time"] = date + clock

    out = pd.DataFrame({
        "service_date": df["service_date"],
        "route_id": df["route_id"],
        "direction_id": df["direction_id"],
        "trip_id": df["service_date"] + "_" + df["half_trip_id"],
        "stop_sequence": df["time_point_order"],
        "scheduled_time": df["scheduled_time"].dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "actual_time": df["actual_time"].dt.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    return out, pattern


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="+")
    ap.add_argument("--routes", nargs="+", default=["111"])
    ap.add_argument("--direction", default="Inbound")
    ap.add_argument("--outdir", default="data")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    raw = read_raw(sorted(a.raw), a.routes, a.direction)
    for r in a.routes:
        out, pattern = convert_route(raw[raw.route_id == r])
        path = f"{a.outdir}/mbta_{r}_{a.direction.lower()}.csv"
        out.to_csv(path, index=False)
        print(f"route {r} {a.direction}: {out.trip_id.nunique():,} trips, {out.service_date.nunique()} days, "
              f"{len(pattern)} timepoints {pattern}, missing actual {out.actual_time.isna().mean():.1%} -> {path}")
