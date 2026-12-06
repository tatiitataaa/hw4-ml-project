"""Clean raw trip files and aggregate them to hourly pickups/drop-offs per MIT-area station.

Usage:  python src/build_dataset.py
Output: data/processed/hourly_station_counts.csv.gz
        data/processed/cleaning_report.json   (how many rows each cleaning rule removed)
"""
import json
import sys

import pandas as pd

from config import FIRST_MONTH, LAST_MONTH, MIT_AREA_STATIONS, PROCESSED_DIR, RAW_DIR

USECOLS = ["ride_id", "started_at", "ended_at", "start_station_id", "start_station_name",
           "end_station_id", "end_station_name"]
STATION_IDS = set(MIT_AREA_STATIONS)


def clean_month(path, report, names_seen):
    try:
        df = pd.read_csv(path, usecols=USECOLS, dtype=str)
    except ValueError as e:  # missing columns -> schema changed
        raise RuntimeError(f"{path.name}: unexpected schema ({e})") from e
    report["rows_total"] += len(df)

    df["started_at"] = pd.to_datetime(df["started_at"], errors="coerce", format="mixed")
    df["ended_at"] = pd.to_datetime(df["ended_at"], errors="coerce", format="mixed")
    bad_time = df["started_at"].isna() | df["ended_at"].isna()
    report["dropped_unparseable_time"] += int(bad_time.sum())
    df = df[~bad_time]

    dur_min = (df["ended_at"] - df["started_at"]).dt.total_seconds() / 60
    too_short = dur_min < 1          # false starts / re-docks
    too_long = dur_min > 24 * 60     # lost, stolen or broken bikes
    report["dropped_under_1min"] += int(too_short.sum())
    report["dropped_over_24h"] += int(too_long.sum())
    df = df[~too_short & ~too_long]

    # Strip whitespace and keep only our stations.
    for c in ["start_station_id", "end_station_id"]:
        df[c] = df[c].str.strip()
    starts = df[df["start_station_id"].isin(STATION_IDS)]
    ends = df[df["end_station_id"].isin(STATION_IDS)]
    report["mit_area_pickups_kept"] += len(starts)

    for sid, name in starts.groupby("start_station_id")["start_station_name"].agg(
            lambda s: s.mode().iat[0]).items():
        names_seen.setdefault(sid, set()).add(name)

    pick = (starts.assign(hour=starts["started_at"].dt.floor("h"))
            .groupby(["start_station_id", "hour"]).size().rename("pickups"))
    drop = (ends.assign(hour=ends["ended_at"].dt.floor("h"))
            .groupby(["end_station_id", "hour"]).size().rename("dropoffs"))
    pick.index.names = drop.index.names = ["station_id", "hour"]
    return pd.concat([pick, drop], axis=1).fillna(0)


def to_grid(parts, first_month, last_month):
    """Combine monthly aggregates into a full station x hour grid with a station_open flag."""
    counts = pd.concat(parts).groupby(level=[0, 1]).sum()  # trips crossing month borders
    # Full grid: every station x every hour, with 0 where no trips happened.
    hours = pd.date_range(pd.Period(first_month).start_time, pd.Period(last_month).end_time.floor("h"),
                          freq="h")
    grid = pd.MultiIndex.from_product([sorted(STATION_IDS), hours], names=["station_id", "hour"])
    counts = counts.reindex(grid, fill_value=0).astype(int).reset_index()

    # A station with no pickups AND no drop-offs for a whole day was most likely closed
    # (winter removal, construction, not yet installed). Flag those days so they are not
    # treated as "zero demand" during training and evaluation.
    counts["date"] = counts["hour"].dt.date
    daily = counts.groupby(["station_id", "date"])[["pickups", "dropoffs"]].transform("sum").sum(axis=1)
    counts["station_open"] = (daily > 0).astype(int)
    counts = counts.drop(columns="date")
    counts["station_name"] = counts["station_id"].map(MIT_AREA_STATIONS)
    return counts


def main():
    report = dict.fromkeys(["rows_total", "dropped_unparseable_time", "dropped_under_1min",
                            "dropped_over_24h", "mit_area_pickups_kept"], 0)
    names_seen = {}
    parts = []
    for m in pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M"):
        path = RAW_DIR / f"{m.strftime('%Y%m')}-bluebikes-tripdata.csv"
        if not path.exists():
            print(f"  ! missing {path.name} - run download_data.py first", file=sys.stderr)
            continue
        print(f"  cleaning {path.name}")
        parts.append(clean_month(path, report, names_seen))
    if not parts:
        sys.exit("No raw data found.")

    counts = to_grid(parts, FIRST_MONTH, LAST_MONTH)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    counts.to_csv(PROCESSED_DIR / "hourly_station_counts.csv.gz", index=False)
    report["station_names_seen_per_id"] = {k: sorted(v) for k, v in names_seen.items()}
    report["station_days_flagged_closed"] = int((1 - counts["station_open"]).sum() // 24)
    (PROCESSED_DIR / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "station_names_seen_per_id"}, indent=2))


if __name__ == "__main__":
    main()
