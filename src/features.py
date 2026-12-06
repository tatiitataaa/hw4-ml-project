"""Feature engineering shared by training, evaluation and prediction."""
import holidays
import numpy as np
import pandas as pd

from config import PROCESSED_DIR

# Approximate MIT term dates (first day of classes -> last day of finals).
# Source: MIT Registrar academic calendars; verify at https://registrar.mit.edu/calendar
MIT_TERMS = [
    ("2023-02-06", "2023-05-24"), ("2023-09-06", "2023-12-20"),
    ("2024-02-05", "2024-05-22"), ("2024-09-04", "2024-12-20"),
    ("2025-02-03", "2025-05-21"), ("2025-09-03", "2025-12-19"),
    ("2026-02-02", "2026-05-20"), ("2026-09-02", "2026-12-18"),
]

WEATHER_COLS = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m",
                "relative_humidity_2m"]
CALENDAR_COLS = ["hour_of_day", "day_of_week", "month", "is_weekend", "is_holiday", "mit_term"]
LAG_COLS = ["lag_24h", "lag_168h", "mean_same_hour_4w"]
FEATURES = ["station_code"] + CALENDAR_COLS + WEATHER_COLS + LAG_COLS


def add_calendar(df):
    h = df["hour"]
    df["hour_of_day"] = h.dt.hour
    df["day_of_week"] = h.dt.day_of_week
    df["month"] = h.dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    ma_holidays = holidays.country_holidays("US", subdiv="MA", years=range(2023, 2028))
    df["is_holiday"] = h.dt.date.map(lambda d: d in ma_holidays).astype(int)
    term = np.zeros(len(df), dtype=int)
    for start, end in MIT_TERMS:
        term |= ((h >= start) & (h < pd.Timestamp(end) + pd.Timedelta(days=1))).to_numpy()
    df["mit_term"] = term
    return df


def add_lags(df):
    """Lags of >= 24h only, so every feature is known one day ahead (day-ahead forecast)."""
    df = df.sort_values(["station_id", "hour"])
    # Closed-station hours are not real zeros: hide them from the lag features.
    obs = df["pickups"].where(df["station_open"] == 1)
    g = obs.groupby(df["station_id"])
    df["lag_24h"] = g.shift(24)
    df["lag_168h"] = g.shift(168)
    df["mean_same_hour_4w"] = pd.concat([g.shift(168 * k) for k in range(1, 5)], axis=1).mean(axis=1)
    return df


def load_model_table():
    counts = pd.read_csv(PROCESSED_DIR / "hourly_station_counts.csv.gz", parse_dates=["hour"])
    weather = pd.read_csv(PROCESSED_DIR / "weather_hourly.csv", parse_dates=["hour"])
    # Daylight-saving "fall back" creates a duplicated local hour in the weather data.
    weather = weather.groupby("hour", as_index=False).mean()
    df = counts.merge(weather, on="hour", how="left")
    df[WEATHER_COLS] = df[WEATHER_COLS].interpolate(limit_direction="both")
    df["station_code"] = df["station_id"].astype("category").cat.codes
    df = add_calendar(df)
    df = add_lags(df)
    return df
