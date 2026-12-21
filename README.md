# Pace-Predictor
A Streamlit-based app for analyzing Garmin running data and predicting race pace using personalized models.

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Configuration](#configuration)
- [How to use](#how-to-use)
- [Examples](#examples)
- [License](#license)

## Overview

### How it works
1. Extracts Garmin activity data via Garmin Connect.
2. Processes and stores the data locally for easy analysis.
3. Runs exploratory analysis and visualizations through Streamlit.
4. Trains regression models to predict pace for various distances and intensities.

Project Status: 🚧 In development — working prototype with functioning data pipeline and visualization modules.

### Key Objectives
- Act as a database for my Garmin activity data, so I can easily access the data for analysis, visualization and modelling.
- Try to create a more accurate and granular Pace Predictor compared to the the Garmin Pace Predictor
- Provide pace predictions for any distance from 800m up to the Marathon
- Implement more advanced features in the future (fx route-specific predictions, factoring in features like elevation and terrain)
---

## Setup

The project uses [uv](https://docs.astral.sh/uv/) for the Python version and dependencies (`pyproject.toml`, `uv.lock`, `.python-version`).

**GitHub Codespaces:** open the repository in a Codespace. The environment is built automatically from `.devcontainer/devcontainer.json`: uv is installed, dependencies are synced and the pre-commit hooks are installed.

**Locally:** [install uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
git clone https://github.com/FrederikVK/Pace-Predictor
cd Pace-Predictor
uv sync                       # creates .venv with the pinned Python and dependencies
uv run pre-commit install     # ruff, lockfile check and fast tests on every commit
```

### Development

```bash
uv run ruff check --fix .     # lint
uv run ruff format .          # format
uv run pytest                 # all tests
uv run pytest -m "not slow"   # fast tests only (what pre-commit runs)
uv add <package>              # add a dependency (uv add --dev for dev tools)
```

## Configuration (Optional)
If you want to extract your own personal running data, you can pass credentials with:

Setup an .env file with:
```
GARMIN_EMAIL=your_mail_here
GARMIN_PASSWORD=your_pwd_here
```

## How to use
Spin up the Streamlit app:

```bash
uv run streamlit run app.py
```

Run the data pipeline from the command line:

```bash
uv run python -m data.main                 # fetch new activities + wellness, stage, elevation tiles, curate
uv run python -m data.main --skip-fetch    # rebuild from what is on disk (works offline)
uv run python -m data.main --only dem      # download missing elevation tiles only
uv run python -m data.main --only curate   # rebuild the curated tables only (seconds)
uv run python -m data.main --max-weather 200     # limit weather requests (one per run without weather)
uv run python -m data.main --backfill 2023-12-01 --max-downloads 100   # re-download, in chunks
```

### Data layout
All data lives in `data/local_db/` and is processed with Polars (lazy where it pays off):

| Layer | Contents | In git |
|---|---|---|
| `raw/` | Garmin downloads as received: one folder per activity (FIT + metadata, weather for runs), `wellness/<endpoint>/<date>.json` | no (private) |
| `staging/` | one Parquet file of records per activity (incl. GPS), plus `activities.parquet` | no (rebuilt from `raw/`) |
| `curated/` | analysis tables, rebuilt in full on every run: `runs`, `streams` (original resolution), `streams_1s`, `run_metrics`, `daily_load`, `best_efforts`, `steady_segments`, `race_results`, `daily_wellness`, `garmin_predictions` | yes, except `streams_1s` (large), `streams_dem` (terrain heights could reveal routes) and `daily_wellness` (health data) |
| `manual/` | hand-edited CSVs: `race_results.csv` (race labels), `threshold.csv`, `garmin_predictions.csv`, `session_log.csv` | yes |
| `dem/` | elevation-model GeoTIFFs for the areas you run in, downloaded by the pipeline | no |

Altitude and grade come from a terrain model looked up at each GPS position, because the watch's barometer drifts by several metres. The tiles are from [Mapterhorn](https://mapterhorn.com/attribution); in Denmark they are based on Danmarks Højdemodel – Terræn (Klimadatastyrelsen, CC BY 4.0). Only the numbers of the map tiles (about 1.4 km blocks) are sent; GPS tracks stay on your machine. The terrain heights (`streams_dem`) are kept out of git too, so curating in a clone without `staging/` gives load figures without grade adjustment.

Training load (CTL, ATL, FORM) is computed once in the pipeline and stored per run as known on the morning of that run, so the models no longer compute it.

## Examples

### Run data pipeline and see summary statistics of the data
![Alt text](png/data_pipeline_runner.png)

### Interactive visualization of different variables
![Alt text](png/data_visualization.png)

### Visualize training load metrics
![Alt text](png/training_load.png)

### Train simple Linear Regression models
![Alt text](png/models_train_runner.png)

### Inspect the trained models
![Alt text](png/model_inspection.png)

### Predict pace for given intensity (heart rate) and distance using one of the trained models
![Alt text](png/pace_predictor.png)

### Compare the trained models with Garmin Pace Predictor
![Alt text](png/pace_predictor_vs_garmin.png)

## License
Distributed under the MIT License.
See LICENSE for more information.
