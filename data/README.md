# Data

Raw data is not committed (about 400 MB per year).

1. Download **MBTA Bus Arrival Departure Times 2025** from the MBTA Open Data Portal
   (mbta-massdot.opendata.arcgis.com, search "bus arrival departure times"). It is one zip of monthly CSVs.
2. Unzip January–June and convert the routes (run from `code/`):
   ```bash
   python -m src.mbta /path/to/MBTA-Bus-Arrival-Departure-Times_2025-0{1..6}.csv --routes 111 28 66 22 23 --direction Inbound --outdir ../data
   ```
   This writes `mbta_111_inbound.csv` and `mbta_28_inbound.csv` here (one row per trip per timepoint:
   service_date, route_id, direction_id, trip_id, stop_sequence, scheduled_time, actual_time).

Raw columns used: service_date, route_id, direction_id, half_trip_id, time_point_id, time_point_order, scheduled, actual.
MBTA notes the data is not guaranteed complete for every stop or date.
