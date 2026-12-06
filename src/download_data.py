"""Download monthly Bluebikes trip files and hourly weather.

Usage:  python src/download_data.py
Trips:   https://s3.amazonaws.com/hubway-data  (Bluebikes System Data, https://bluebikes.com/system-data)
Weather: Open-Meteo historical archive API     (https://open-meteo.com/en/docs/historical-weather-api)
"""
import json
import re
import ssl
import sys
import urllib.request
import zipfile
from io import BytesIO

import certifi
import pandas as pd

from config import BUCKET_URL, FIRST_MONTH, LAST_MONTH, LAT, LON, PROCESSED_DIR, RAW_DIR

# Use certifi's CA bundle: python.org installs on macOS ship without system certificates.
SSL_CTX = ssl.create_default_context(cafile=certifi.where())


def fetch(url, timeout):
    return urllib.request.urlopen(url, timeout=timeout, context=SSL_CTX)


def list_bucket_keys():
    with fetch(f"{BUCKET_URL}?list-type=2", timeout=60) as r:
        xml = r.read().decode()
    return re.findall(r"<Key>([^<]+)</Key>", xml)


def download_month(tag, keys, raw_dir=RAW_DIR):
    """Download one month (tag 'YYYYMM') to raw_dir; return the CSV path or None if unpublished."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / f"{tag}-bluebikes-tripdata.csv"
    if out.exists():
        return out
    # File naming is inconsistent (.zip, .csv.zip, plain .csv), so match by prefix.
    candidates = [k for k in keys if k.startswith(f"{tag}-bluebikes-tripdata")]
    if not candidates:
        return None
    key = candidates[0]
    print(f"  downloading {key}")
    with fetch(f"{BUCKET_URL}/{key}", timeout=300) as r:
        payload = r.read()
    if key.endswith(".zip"):
        with zipfile.ZipFile(BytesIO(payload)) as z:
            # Ignore macOS metadata entries such as __MACOSX/._file.csv
            csvs = [n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n]
            if len(csvs) != 1:
                raise RuntimeError(f"{key}: expected 1 CSV inside zip, found {csvs}")
            out.write_bytes(z.read(csvs[0]))
    else:
        out.write_bytes(payload)
    return out


def download_trips():
    keys = list_bucket_keys()
    missing = [m.strftime("%Y%m") for m in pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M")
               if download_month(m.strftime("%Y%m"), keys) is None]
    if missing:
        print(f"Missing months: {missing}", file=sys.stderr)


def download_weather(end=None):
    """Hourly observed weather from FIRST_MONTH to `end` (default: end of LAST_MONTH)."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    start = pd.Period(FIRST_MONTH).start_time.date()
    end = end or pd.Period(LAST_MONTH).end_time.date()
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={LAT}&longitude={LON}&start_date={start}&end_date={end}"
        "&hourly=temperature_2m,precipitation,snowfall,wind_speed_10m,relative_humidity_2m"
        "&timezone=America%2FNew_York"
    )
    print("  downloading weather from Open-Meteo")
    with fetch(url, timeout=120) as r:
        data = json.load(r)
    w = pd.DataFrame(data["hourly"]).rename(columns={"time": "hour"})
    w["hour"] = pd.to_datetime(w["hour"])
    w.to_csv(PROCESSED_DIR / "weather_hourly.csv", index=False)
    print(f"  saved {len(w)} hourly weather rows")


if __name__ == "__main__":
    print("Trips:")
    download_trips()
    print("Weather:")
    download_weather()
