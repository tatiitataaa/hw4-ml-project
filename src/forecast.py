"""Forecast hourly pickups for today and the next 7 days at the focus stations.

Usage:  python src/forecast.py
Output: docs/data/forecast.json, read by the webpage.

Uses the 7-day planning model (models/gbm_plan.pkl) with the Open-Meteo weather *forecast*.
If the weather forecast cannot be downloaded, it falls back to historical averages for that
month and hour and says so in the output.
"""
import json
import pickle
import sys
import warnings
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import (CAPACITY, DAY_START_HOUR, FOCUS_STATIONS, LAT, LON, PROCESSED_DIR, RISK_HIGH,
                    RISK_MEDIUM, ROOT)
from download_data import fetch
from features import WEATHER_COLS, add_calendar, plan_features_for_hours

TZ = ZoneInfo("America/New_York")
DAYS = 8  # today + 7
BUSY_FLOOR, VERY_BUSY_FLOOR = 3, 6  # pickups per hour


def weather_forecast(hours, history):
    url = ("https://api.open-meteo.com/v1/forecast"
           f"?latitude={LAT}&longitude={LON}&forecast_days={DAYS}"
           "&hourly=" + ",".join(WEATHER_COLS) + "&timezone=America%2FNew_York")
    try:
        with fetch(url, timeout=60) as r:
            data = json.load(r)
        w = pd.DataFrame(data["hourly"]).rename(columns={"time": "hour"})
        w["hour"] = pd.to_datetime(w["hour"])
        w = w.groupby("hour").mean().reindex(hours)
        if w[WEATHER_COLS].isna().mean().max() > 0.1:
            raise ValueError("weather forecast has too many missing hours")
        return w[WEATHER_COLS].interpolate(limit_direction="both"), "Open-Meteo forecast"
    except Exception as e:  # network error, API change, bad data
        warnings.warn(f"Weather forecast unavailable ({e}); using historical averages.")
        clim = history.groupby([history.index.month, history.index.hour])[WEATHER_COLS].mean()
        return clim.reindex(list(zip(hours.month, hours.hour))).set_index(hours), \
            "historical average (forecast unavailable)"


def cumulative_net(pickups, dropoffs, hours):
    """Bikes taken minus bikes returned since DAY_START_HOUR of the same day (0 before that hour).
    Positive = the station is losing bikes (risk: no bike); negative = filling up (risk: no free dock)."""
    net = pd.Series(np.asarray(pickups) - np.asarray(dropoffs), index=hours)
    net[hours.hour < DAY_START_HOUR] = 0.0
    return net.groupby(hours.date).cumsum().to_numpy()


def main():
    with open(ROOT / "models" / "gbm_plan.pkl", "rb") as f:
        bundle = pickle.load(f)
    with open(ROOT / "models" / "gbm_plan_drop.pkl", "rb") as f:
        drop_bundle = pickle.load(f)
    counts = pd.read_csv(PROCESSED_DIR / "hourly_station_counts.csv.gz", parse_dates=["hour"])
    history_wx = pd.read_csv(PROCESSED_DIR / "weather_hourly.csv", parse_dates=["hour"]).groupby("hour").mean()

    now = datetime.now(TZ)
    today = pd.Timestamp(now.date())
    hours = pd.date_range(today, periods=24 * DAYS, freq="h")
    data_through = counts["hour"].max()
    if hours[-1] - pd.Timedelta(weeks=7) > data_through:  # newest history the model uses
        warnings.warn(f"Trip data ends {data_through.date()}; part of the 7-14-week history is "
                      "missing, so the forecast leans more on calendar, weather and last year.")

    wx, wx_source = weather_forecast(hours, history_wx)
    base = add_calendar(pd.DataFrame({"hour": hours}))
    base[WEATHER_COLS] = wx.to_numpy()

    out_stations = {}
    for sid, name in FOCUS_STATIONS.items():
        c = counts[counts["station_id"] == sid].set_index("hour")
        observed = c["pickups"].where(c["station_open"] == 1)
        X = base.copy()
        X[["profile_w7_14", "lag_52w"]] = plan_features_for_hours(observed, hours).to_numpy()
        observed_d = c["dropoffs"].where(c["station_open"] == 1)
        X[["d_profile_w7_14", "d_lag_52w"]] = plan_features_for_hours(observed_d, hours).to_numpy()
        X["station_code"] = bundle["station_codes"][sid]
        pred = np.clip(bundle["model"].predict(X[bundle["features"]]), 0, None)
        drop = np.clip(drop_bundle["model"].predict(X[drop_bundle["features"]]), 0, None)
        cum = cumulative_net(pred, drop, hours)

        # "How busy" thresholds: compare with this station's typical day over its last year
        # (average per weekday and hour, 6:00-23:00). Absolute floors stop a station with
        # 1 pickup per hour from ever being called busy.
        recent = c[(c.index > data_through - pd.Timedelta(days=365)) & (c["station_open"] == 1)
                   & (c.index.hour >= 6)]
        typical = recent.groupby([recent.index.day_of_week, recent.index.hour])["pickups"].mean()
        out_stations[sid] = {"name": name, "pred": [round(float(v), 1) for v in pred],
                             "drop": [round(float(v), 1) for v in drop],
                             "cum": [round(float(v), 1) for v in cum], "capacity": CAPACITY[sid],
                             "busy": round(max(BUSY_FLOOR, float(typical.quantile(0.6))), 1),
                             "very_busy": round(max(VERY_BUSY_FLOOR, float(typical.quantile(0.9))), 1)}

    result = {
        "generated_at": now.strftime("%Y-%m-%d %H:%M %Z"),
        "start": today.strftime("%Y-%m-%dT00:00"), "n_hours": len(hours),
        "trip_data_through": str(data_through.date()),
        "model_trained_through": bundle.get("trained_through", "")[:10],
        "weather_source": wx_source,
        "temp": [round(float(v), 1) for v in wx["temperature_2m"]],
        "precip": [round(float(v), 1) for v in wx["precipitation"]],
        "snow": [round(float(v), 2) for v in wx["snowfall"]],
        "stations": out_stations,
        "risk": {"medium": RISK_MEDIUM, "high": RISK_HIGH, "day_start": DAY_START_HOUR},
        "wind": [round(float(v), 1) for v in wx["wind_speed_10m"]],
    }
    path = ROOT / "docs" / "data" / "forecast.json"
    path.write_text(json.dumps(result, separators=(",", ":")))
    print(f"Wrote {path} for {today.date()} + {DAYS - 1} days (weather: {wx_source}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
