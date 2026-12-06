"""Export compact JSON for the interactive webpage (docs/data/site.json).

Usage:  python src/export_web_data.py   (after train_evaluate.py)
"""
import json

import pandas as pd

from config import FOCUS_STATIONS, PROCESSED_DIR, RESULTS_DIR, ROOT


def main():
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text())
    report = json.loads((PROCESSED_DIR / "cleaning_report.json").read_text())
    preds = pd.read_csv(RESULTS_DIR / "test_predictions.csv", parse_dates=["hour"])
    counts = pd.read_csv(PROCESSED_DIR / "hourly_station_counts.csv.gz", parse_dates=["hour"])
    weather = pd.read_csv(PROCESSED_DIR / "weather_hourly.csv", parse_dates=["hour"]).groupby("hour").mean()

    start = preds["hour"].min()
    hours = pd.date_range(start, preds["hour"].max(), freq="h")
    stations = {}
    for sid, name in FOCUS_STATIONS.items():
        p = preds[preds["station_id"] == sid].set_index("hour").reindex(hours)  # gaps = closed

        def col(c):
            return [None if pd.isna(v) else round(float(v), 1) for v in p[c]]

        # Typical day: mean pickups by hour, weekday vs weekend (open days, whole dataset)
        c = counts[(counts["station_id"] == sid) & (counts["station_open"] == 1)]
        wk = c["hour"].dt.day_of_week >= 5
        profile = {
            "weekday": c[~wk].groupby(c["hour"].dt.hour)["pickups"].mean().round(2).tolist(),
            "weekend": c[wk].groupby(c["hour"].dt.hour)["pickups"].mean().round(2).tolist(),
        }
        stations[sid] = {"name": name, "actual": col("pickups"), "gbm": col("Gradient boosting"),
                         "avg": col("Weekday-hour average"), "plan": col("Gradient boosting (7-day planning)"),
                         "profile": profile,
                         "total_pickups": int(c["pickups"].sum())}

    site = {
        "start": start.strftime("%Y-%m-%dT%H:%M"), "n_hours": len(hours),
        "precip": [round(float(v), 1) for v in weather["precipitation"].reindex(hours).fillna(0)],
        "stations": stations,
        "metrics": {k: v for k, v in metrics.items() if k != "gbm_grid"},
        "grid": metrics["gbm_grid"],
        "cleaning": {k: v for k, v in report.items() if k != "station_names_seen_per_id"},
    }
    out = ROOT / "docs" / "data"
    out.mkdir(parents=True, exist_ok=True)
    (out / "site.json").write_text(json.dumps(site, separators=(",", ":")))
    print(f"wrote {out / 'site.json'} ({(out / 'site.json').stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
