"""Tests for input validation and error handling.  Run:  python -m pytest tests/"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import pandas as pd  # noqa: E402

from predict import PredictionError, _load, predict_day, resolve_station  # noqa: E402


def day_after_data(days=1):
    """A date relative to the end of the data, so tests keep working when new months are added."""
    last = _load()[1]["hour"].max().normalize()
    return str((last + pd.Timedelta(days=days)).date())


def test_station_by_id_and_name():
    assert resolve_station("m32042") == "M32042"
    assert resolve_station("Sidney Research") == "M32047"


@pytest.mark.parametrize("bad", ["", "   ", "Harvard Square", None, 123])
def test_unknown_station_rejected(bad):
    with pytest.raises(PredictionError):
        resolve_station(bad)


def test_ambiguous_station_name_rejected():
    with pytest.raises(PredictionError, match="several"):
        resolve_station("MIT")


def test_valid_forecast_has_24_nonnegative_hours():
    out = predict_day("M32042", "2026-10-15")
    assert len(out) == 24
    assert (out["predicted_pickups"] >= 0).all()
    assert "actual_pickups" in out  # past day -> actuals included


@pytest.mark.parametrize("date", ["not-a-date", "2026-13-45", ""])
def test_bad_date_rejected(date):
    with pytest.raises(PredictionError):
        predict_day("M32042", date)


def test_too_far_in_future_rejected():
    with pytest.raises(PredictionError, match="day-ahead"):
        predict_day("M32042", day_after_data(30))


def test_too_early_rejected():
    with pytest.raises(PredictionError, match="history"):
        predict_day("M32042", "2023-04-03")


@pytest.mark.parametrize("override", [{"precipitation": -1}, {"temperature_2m": 80},
                                      {"temperature_2m": float("nan")}, {"humidity": 50}])
def test_bad_weather_rejected(override):
    with pytest.raises(PredictionError):
        predict_day("M32042", "2026-10-15", override)


def test_missing_weather_falls_back_with_warning():
    # One day after the data ends: no observed weather yet.
    with pytest.warns(UserWarning, match="historical averages"):
        out = predict_day("M32006", day_after_data())
    assert len(out) == 24 and out["predicted_pickups"].notna().all()


def test_rain_lowers_forecast():
    day = day_after_data()
    dry = predict_day("M32006", day, {"precipitation": 0, "temperature_2m": 12})
    wet = predict_day("M32006", day, {"precipitation": 8, "temperature_2m": 12})
    assert wet["predicted_pickups"].sum() < dry["predicted_pickups"].sum()
