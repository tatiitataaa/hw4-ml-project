# Will there be a bike at Vassar Street tomorrow?

Day-ahead forecasting of hourly Bluebikes pickups at 20 stations around MIT, with a focus on
three stations near Graduate Junction: **MIT Vassar St (M32042)**, **Sidney Research Campus / Erie St
at Waverly (M32047)** and **MIT at Mass Ave / Amherst St (M32006)**.

**Webpage:** https://tatiitataaa.github.io/hw4-ml-project/ (published from `docs/` with GitHub Pages)

## Result (held-out test data, Jan to Oct 2026)

| Method | MAE (pickups per station-hour) | RMSE |
|---|---|---|
| Same hour last week (non-AI) | 2.08 | 3.63 |
| Weekday-hour average (non-AI) | 1.94 | 3.25 |
| Ridge regression | 1.70 | 2.76 |
| Gradient boosting, no weather inputs | 1.61 | 2.68 |
| **Gradient boosting** | **1.53** | **2.52** |

All numbers are produced by `src/train_evaluate.py` and saved in `results/metrics.json`.

## Data sources

| Data | Source | Used for |
|---|---|---|
| Trip records, Apr 2023 to Oct 2026 (16.7M trips) | [Bluebikes System Data](https://bluebikes.com/system-data), files from `https://s3.amazonaws.com/hubway-data` | pickup counts (labels) and lag features |
| Hourly weather for MIT | [Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api) | temperature, precipitation, snowfall, wind, humidity |
| Massachusetts holidays | Python `holidays` package | holiday flag |
| MIT term dates (approximate) | [MIT Registrar calendar](https://registrar.mit.edu/calendar) | term/break flag in `src/features.py` |

January to March 2023 use an older file format with incompatible station IDs and are not used.
The raw trip files (~3.7 GB) are not committed; `src/download_data.py` downloads them. The cleaned
hourly table (`data/processed/hourly_station_counts.csv.gz`) and the weather file **are** committed, so
steps 3 to 5 below run without downloading the raw data.

## Repository layout

```
src/config.py            stations, paths, date range
src/download_data.py     downloads trip files + weather
src/build_dataset.py     cleans trips, aggregates to hourly pickups per station
src/features.py          calendar, weather and lag features (all known one day ahead)
src/train_evaluate.py    baselines, ridge, gradient boosting; tuning on validation; test metrics + figures
src/predict.py           command-line forecast for one station and day, with input validation
src/export_web_data.py   writes docs/data/site.json for the webpage
tests/test_predict.py    tests for error handling and unexpected inputs
data/processed/          cleaned hourly table, weather, cleaning report
results/                 metrics.json, test_predictions.csv
docs/                    webpage (index.html, figures/, data/)
```

## Reproducing the results

Tested with Python 3.13 on macOS.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/download_data.py     # 1. ~3.7 GB of trip CSVs into data/raw/ + weather (optional if you
python src/build_dataset.py     # 2.  only want to retrain: the processed files are in the repo)
python src/train_evaluate.py    # 3. ~4 min: tuning, training, test metrics, figures in docs/figures/
python src/export_web_data.py   # 4. data for the webpage
python -m pytest tests/         # 5. 19 tests for input validation
```

Split: train Apr 2023 to Jun 2025, validation Jul to Dec 2025 (hyperparameter tuning only),
test Jan to Oct 2026 (used once). The random seed is fixed (`SEED = 0`).

To view the webpage locally: `cd docs && python -m http.server`, then open http://localhost:8000.

### Example forecast

```bash
python src/predict.py --station M32042 --date 2026-10-15
python src/predict.py --station "Sidney Research" --date 2026-11-01 --temp 8 --precip 0.5
```

Invalid input (unknown station, bad date, date too far ahead, impossible weather) prints an error
message and exits with code 2.

## Notes

- No API keys are needed. `.gitignore` excludes `.env` files anyway.
- The trained model (`models/gbm.pkl`) is not committed; step 3 recreates it.
- Independent student project, not affiliated with Bluebikes, Lyft or the City of Boston.
