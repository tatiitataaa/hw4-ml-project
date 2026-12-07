# Will there be a bike at Vassar Street tomorrow?

Day-ahead forecasting of hourly Bluebikes pickups at 20 stations around MIT, with a focus on
three stations near Graduate Junction: **MIT Vassar St (M32042)**, **Sidney Research Campus / Erie St
at Waverly (M32047)** and **MIT at Mass Ave / Amherst St (M32006)**.

**Webpage:** https://tatiitataaa.github.io/hw4-ml-project/ (published from `docs/` with GitHub Pages)

**Who it is for:** MIT students living around Vassar Street (Graduate Junction). For each hour of the
next 8 days the webpage says whether biking to campus (Vassar St / Sidney -> Mass Ave / Amherst) and
back looks reliable, or whether to walk or take the bus because the home station may be out of bikes,
the campus station out of free docks, or the weather is bad. This is an estimate from forecast pickups
and returns (running balance since 5:00 vs. dock count), not live dock data.

## Result (held-out test data, Jan to Oct 2026)

| Method | Setting | MAE (pickups per station-hour) | RMSE |
|---|---|---|---|
| Same hour last week (non-AI) | day-ahead | 2.08 | 3.63 |
| Weekday-hour average (non-AI) | any | 1.94 | 3.25 |
| Same hour 7-14 weeks ago (non-AI) | planning | 1.97 | 3.44 |
| Ridge regression | day-ahead | 1.70 | 2.76 |
| Ridge regression | 7-day planning | 1.87 | 2.95 |
| Gradient boosting, no weather inputs | day-ahead | 1.61 | 2.68 |
| Gradient boosting | day-ahead | 1.53 | 2.52 |
| **Gradient boosting (used on the webpage)** | **7-day planning** | **1.56** | **2.56** |

Returns (drop-offs) planning model: MAE 1.52 vs 1.92 for the weekday-hour rule. Empty/full risk at the
three stations (test 2026): risk level matches the level computed from real trips in 66% of hours
(rule 61%); 44% of truly high-risk hours are flagged high (rule 12%); 87% get at least a warning (rule 86%).

*Day-ahead* assumes yesterday's rides are known. *Planning* only uses history at least 7 weeks old,
because Bluebikes publishes trip data monthly with up to ~6 weeks of delay; this is the setting of the
live forecast.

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
src/export_web_data.py   writes docs/data/site.json (evaluation results) for the webpage
src/update_data.py       appends newly published months to the processed table
src/forecast.py          7-day forecast with the Open-Meteo weather forecast -> docs/data/forecast.json
models/gbm_plan.pkl      deployed planning model for pickups (committed so forecast.py runs without retraining)
models/gbm_plan_drop.pkl deployed planning model for returns
tests/                   tests for error handling, unexpected inputs and train/live feature equality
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
python src/export_web_data.py   # 4. evaluation data for the webpage
python src/forecast.py          # 5. live 7-day forecast (uses today's weather forecast, so it changes daily)
python -m pytest tests/         # 6. 23 tests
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
- The day-ahead model (`models/gbm.pkl`) is not committed; step 3 recreates it. The planning model
  `models/gbm_plan.pkl` is committed and refit on all data up to Oct 2026 after evaluation.
- The forecast on the webpage was made once (6 Dec 2026). For a fresh one run `python src/update_data.py`
  (optional) and `python src/forecast.py`, then reload the page.
- Independent student project, not affiliated with Bluebikes, Lyft or the City of Boston.
