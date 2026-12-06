"""Append newly published Bluebikes months to the processed hourly table (run before src/forecast.py).

Usage:  python src/update_data.py
Bluebikes publishes each month's trips a few weeks after it ends. This script checks for months
after the last one in data/processed/hourly_station_counts.csv.gz, cleans any that are now
published, appends them, and extends the observed weather file. It does nothing if no new month
is available. The model is not retrained here; see src/train_evaluate.py.
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

from build_dataset import clean_month, to_grid
from config import PROCESSED_DIR
from download_data import download_month, download_weather, list_bucket_keys

TABLE = PROCESSED_DIR / "hourly_station_counts.csv.gz"


def main():
    counts = pd.read_csv(TABLE, parse_dates=["hour"])
    last = counts["hour"].max().to_period("M")
    this_month = pd.Timestamp.now(tz="America/New_York").tz_localize(None).to_period("M")
    candidates = pd.period_range(last + 1, this_month - 1, freq="M")
    if len(candidates) == 0:
        print(f"Data is complete through {last}; nothing to do.")
        return 0

    keys = list_bucket_keys()
    report = dict.fromkeys(["rows_total", "dropped_unparseable_time", "dropped_under_1min",
                            "dropped_over_24h", "mit_area_pickups_kept"], 0)
    new_parts, added = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for m in candidates:
            path = download_month(m.strftime("%Y%m"), keys, raw_dir=Path(tmp))
            if path is None:
                print(f"  {m} not published yet")
                break  # months are published in order
            new_parts.append(clean_month(path, report, {}))
            added.append(m)
            path.unlink()

    if not added:
        print(f"No new month published after {last}.")
        return 0

    new = to_grid(new_parts, str(added[0]), str(added[-1]))
    combined = pd.concat([counts, new], ignore_index=True)
    if combined.duplicated(["station_id", "hour"]).any():
        sys.exit("Refusing to write: duplicated station-hours after update.")
    combined.to_csv(TABLE, index=False)
    download_weather(end=added[-1].end_time.date())
    print(f"Added {[str(m) for m in added]}: {report['mit_area_pickups_kept']:,} MIT-area pickups "
          f"from {report['rows_total']:,} trips.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
