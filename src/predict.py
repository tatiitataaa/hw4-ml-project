"""Forecast hourly pickups for one MIT-area station on one day, with input validation.

Usage examples:
    python src/predict.py --station M32042 --date 2026-10-15
    python src/predict.py --station "MIT Vassar St" --date 2026-11-01 --temp 8 --precip 0.5

Requires models/gbm.pkl (created by src/train_evaluate.py).
"""
import argparse
import pickle
import sys
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd

from config import MIT_AREA_STATIONS, PROCESSED_DIR, ROOT
from features import WEATHER_COLS, add_calendar

WEATHER_LIMITS = {  # physically plausible ranges for Cambridge, MA
    "temperature_2m": (-35, 45), "precipitation": (0, 100), "snowfall": (0, 30),
    "wind_speed_10m": (0, 150), "relative_humidity_2m": (0, 100),
}


class PredictionError(ValueError):
    """Raised for invalid user input; the message explains how to fix it."""


@lru_cache(maxsize=1)
def _load():
    model_path = ROOT / "models" / "gbm.pkl"
    if not model_path.exists():
        raise PredictionError("Model file models/gbm.pkl not found - run src/train_evaluate.py first.")
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    counts = pd.read_csv(PROCESSED_DIR / "hourly_station_counts.csv.gz", parse_dates=["hour"])
    weather = pd.read_csv(PROCESSED_DIR / "weather_hourly.csv", parse_dates=["hour"])
    weather = weather.groupby("hour").mean()
    return bundle, counts, weather


def resolve_station(station):
    """Accept a station ID (M32042) or an exact/partial, case-insensitive name."""
    if not isinstance(station, str) or not station.strip():
        raise PredictionError("Station must be a non-empty string.")
    s = station.strip()
    if s.upper() in MIT_AREA_STATIONS:
        return s.upper()
    matches = [sid for sid, name in MIT_AREA_STATIONS.items() if s.lower() in name.lower()]
    if len(matches) == 1:
        return matches[0]
    options = ", ".join(f"{k} ({v})" for k, v in MIT_AREA_STATIONS.items())
    if len(matches) > 1:
        raise PredictionError(f"'{station}' matches several stations: {matches}. Use the ID.")
    raise PredictionError(f"Unknown station '{station}'. Valid stations: {options}")


def parse_date(date):
    try:
        d = pd.Timestamp(date)
    except (ValueError, TypeError):
        raise PredictionError(f"Could not read date '{date}'. Use YYYY-MM-DD.") from None
    if pd.isna(d):
        raise PredictionError("Date is missing.")
    return d.normalize()


def validate_weather(w):
    for col, value in w.items():
        if col not in WEATHER_LIMITS:
            raise PredictionError(f"Unknown weather field '{col}'.")
        lo, hi = WEATHER_LIMITS[col]
        if value is None or not np.isfinite(value) or not lo <= value <= hi:
            raise PredictionError(f"{col}={value} is outside the plausible range [{lo}, {hi}].")


def predict_day(station, date, weather_override=None):
    """Return a DataFrame with 24 hourly pickup forecasts for `station` on `date`.

    Day-ahead setting: needs observed pickups up to the day before `date`.
    Weather: observed values if available, else `weather_override`, else the historical
    average for that month and hour (with a warning).
    """
    bundle, counts, weather = _load()
    sid = resolve_station(station)
    day = parse_date(date)
    weather_override = weather_override or {}
    validate_weather(weather_override)

    hist = counts[counts["station_id"] == sid].set_index("hour")
    first, last = hist.index.min(), hist.index.max()
    if day > last.normalize() + pd.Timedelta(days=1):
        raise PredictionError(
            f"Data ends {last.date()}; a day-ahead forecast is possible up to "
            f"{(last.normalize() + pd.Timedelta(days=1)).date()}. Update the data to go further.")
    if day < first + pd.Timedelta(days=28):
        raise PredictionError(f"Need 4 weeks of history; earliest date is {(first + pd.Timedelta(days=28)).date()}.")

    hours = pd.date_range(day, periods=24, freq="h")
    rows = add_calendar(pd.DataFrame({"hour": hours}))
    observed = hist["pickups"].where(hist["station_open"] == 1)  # closed days -> NaN

    def lag(h):
        return observed.get(h, np.nan)

    rows["lag_24h"] = [lag(h - pd.Timedelta(hours=24)) for h in hours]
    rows["lag_168h"] = [lag(h - pd.Timedelta(hours=168)) for h in hours]
    rows["mean_same_hour_4w"] = [np.nanmean([lag(h - pd.Timedelta(hours=168 * k)) for k in range(1, 5)])
                                 if any(pd.notna(lag(h - pd.Timedelta(hours=168 * k))) for k in range(1, 5))
                                 else np.nan for h in hours]
    if rows[["lag_24h", "lag_168h"]].isna().all(axis=None):
        warnings.warn(f"Station {sid} was closed during the history window; forecast is unreliable.")

    # Weather: observed > user override > climatology
    wx = weather.reindex(hours)[WEATHER_COLS]
    for col, value in weather_override.items():
        wx[col] = value
    if wx.isna().any(axis=None):
        clim = weather.groupby([weather.index.month, weather.index.hour])[WEATHER_COLS].mean()
        fill = clim.reindex(list(zip(hours.month, hours.hour))).set_index(hours)
        wx = wx.fillna(fill)
        warnings.warn("No weather data for this day: using historical averages for that month/hour. "
                      "Pass --temp/--precip for a better forecast.")
    rows[WEATHER_COLS] = wx.to_numpy()

    rows["station_code"] = bundle["station_codes"][sid]
    pred = np.clip(bundle["model"].predict(rows[bundle["features"]]), 0, None)
    out = pd.DataFrame({"hour": hours, "station_id": sid, "station_name": MIT_AREA_STATIONS[sid],
                        "predicted_pickups": pred.round(2)})
    if day <= last:  # past day: show actual pickups for comparison
        out["actual_pickups"] = hist["pickups"].reindex(hours).to_numpy()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--station", required=True, help="Station ID (e.g. M32042) or name")
    ap.add_argument("--date", required=True, help="Day to forecast, YYYY-MM-DD")
    ap.add_argument("--temp", type=float, help="Override temperature (deg C) for all hours")
    ap.add_argument("--precip", type=float, help="Override precipitation (mm/h) for all hours")
    args = ap.parse_args(argv)
    override = {k: v for k, v in {"temperature_2m": args.temp, "precipitation": args.precip}.items()
                if v is not None}
    try:
        out = predict_day(args.station, args.date, override)
    except PredictionError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    print(out.to_string(index=False))
    print(f"\nTotal predicted pickups: {out['predicted_pickups'].sum():.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
