"""Shared settings for the Bluebikes MIT-area demand forecasting project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"            # monthly trip CSVs (not committed, ~1.5 GB)
PROCESSED_DIR = ROOT / "data" / "processed"  # small cleaned tables (committed)
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "docs" / "figures"

BUCKET_URL = "https://s3.amazonaws.com/hubway-data"
FIRST_MONTH = "2023-04"   # Jan-Mar 2023 use an older schema with incompatible numeric station IDs
LAST_MONTH = "2026-10"    # latest month published at project time

# MIT / Kendall-area stations (IDs from the Bluebikes trip data).
FOCUS_STATIONS = {
    "M32042": "MIT Vassar St",
    "M32047": "Sidney Research Campus / Erie St at Waverly",
    "M32006": "MIT at Mass Ave / Amherst St",
}
MIT_AREA_STATIONS = {
    **FOCUS_STATIONS,
    "M32041": "MIT Pacific St at Purrington St",
    "M32061": "Mass Ave at Albany St",
    "M32005": "MIT Stata Center at Vassar St / Main St",
    "M32070": "MIT Carleton St at Amherst St",
    "M32071": "MIT Hayward St at Amherst St",
    "M32080": "Main Street/Albany Street/Technology Square",
    "M32072": "Galileo Galilei Way at Main Street",
    "M32037": "Ames St at Main St",
    "M32059": "Ames St at Broadway",
    "M32004": "Kendall T",
    "M32003": "One Broadway / Kendall Sq at Main St / 3rd St",
    "M32002": "One Kendall Square at Hampshire St / Portland St",
    "M32032": "Kendall Street",
    "M32011": "Central Square at Mass Ave / Essex St",
    "M32012": "Central Sq Post Office / Cambridge City Hall",
    "M32085": "Mass Ave/Lafayette Square",
    "M32009": "Lafayette Square at Mass Ave / Main St / Columbia St",
}

# Location used for weather (MIT campus).
LAT, LON = 42.3601, -71.0942

# Dock capacity of the focus stations, from the Bluebikes GBFS feed
# https://gbfs.lyft.com/gbfs/1.1/bos/en/station_information.json (retrieved 2026-12-06).
CAPACITY = {"M32042": 53, "M32047": 19, "M32006": 31}

# Empty/full risk: cumulative net flow since DAY_START_HOUR as a share of the docks.
# Net outflow (more pickups than drop-offs) -> risk of no bike; net inflow -> risk of no free dock.
DAY_START_HOUR = 5
RISK_MEDIUM, RISK_HIGH = 0.4, 0.7
