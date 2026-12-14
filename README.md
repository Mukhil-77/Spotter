# Freight Rate Prediction

Predicts `posted_rate` (total $ per load) for the 12,000 loads in `data/validation.csv` (Nov–Dec 2025)
from 48,000 labelled loads (Jan–Oct 2025).

## Run it on Google Colab

This solution was also run end to end on Google Colab:
**[Open the Colab notebook](https://colab.research.google.com/drive/1-Bo6avhNq_MfTIYDL3P40ZoezPpjSppx?usp=sharing)**

To reproduce it on Colab yourself: upload `data/` and the `src/` folder plus the scripts, then run
`!pip install -r requirements.txt` followed by the four steps in the table below
(`validate.py`, `make_figures.py`, `predict.py`, `score.py`).

## Run it locally

```bash
python -m pip install -r requirements.txt
./run_all.sh            # or run the four steps below by hand
```

| Step | Command | Produces |
|---|---|---|
| 1. Validate | `python validate.py` | `outputs/cv_summary.csv`, `cv_by_fold.csv`, `cv_unseen_city.csv` |
| 2. Figures | `python make_figures.py` | `outputs/fig_*.png` (used in the report) |
| 3. Predict | `python predict.py` | `validation_predictions.csv` (`load_id,predicted_rate`) and the filled `data/december_chart_inputs.csv` |
| 4. Score | `python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv` | `scorer_results/candidate_december.png` |

Python 3.10+. Seeds are fixed, so results reproduce exactly.

**Google Colab:** upload `freight_rate_colab.ipynb` to Colab and choose *Runtime → Run all* (self-contained; asks for the four CSV files; reproduces every output of this repo byte-for-byte).

## Approach in one paragraph

Model `log(rate per mile)` and multiply back by distance. A **robust linear stage** (OLS refit on
MAD-trimmed inliers) carries the smooth, extrapolatable structure: log-distance, equipment, weight,
market_index, a linear time trend and the day-in-quarter ramp. A **LightGBM stage** (5-seed bag)
then learns the remaining non-linear structure on the residuals: regional lane effects (via
lat/lon, so unseen cities still work), weight saturation, quote_signal tails, quarter-ramp shape.
Validation is **forward-chaining by date** because the task is to forecast the two months *after* the
training window.

## Repository layout

```
freight-rate-prediction/
├── README.md                      <- this file
├── requirements.txt               <- dependencies
├── run_all.sh                     <- one-command reproduction
├── freight_rate_colab.ipynb       <- self-contained Google Colab version
├── validation_predictions.csv     <- SUBMISSION FILE (load_id,predicted_rate; 12,000 rows)
├── score.py                       <- provided scorer (unchanged)
├── validate.py                    <- step 1: chronological CV, unseen-city test
├── make_figures.py                <- step 2: report figures
├── predict.py                     <- step 3: final fit + predictions + December inputs
├── src/
│   ├── features.py                <- cleaning + feature engineering
│   ├── modeling.py                <- RobustLinear + Hybrid (linear + LightGBM)
│   ├── cv.py                      <- metrics + forward-chaining fold definitions
│   └── pipeline.py                <- shared loading/preparation
├── data/                          <- input CSVs (december_chart_inputs.csv is filled in)
├── outputs/                       <- CV tables and report figures
├── scorer_results/
│   └── candidate_december.png     <- fixed December chart produced by score.py
└── report/
    ├── Freight_Rate_Report.docx   <- SUBMISSION REPORT
    └── Freight_Rate_Report.pdf
```

## Data-quality handling (details in the report)

| Issue | Rows (train / val) | Treatment |
|---|---|---|
| `weight` negative (sign flip; rate/mile unaffected) | 292 / 145 | `abs()` |
| `weight` missing | 300 / 165 | NaN + missing flag for GBM; median-fill for linear stage |
| `weight` hard-capped at 47,500 | 1,204 / 301 | kept (a real cap, not noise) |
| `market_index` missing | 374 / 249 | same-date median of other loads (index is date-level; within-day sd 0.025) |
| `posted_rate` spikes (x~3.5) / collapses (x~0.29) | ~345 / ~338 (1.4%) | flagged by robust residual; **excluded from fitting**, reported separately in metrics |
| `distance` floored at 70 mi | 48 / 21 | kept |
| 8 cities in validation never seen in training (12% of rows) | – | no city-ID features; location enters as lat/lon; tested by hold-out-city CV |
| City coordinates are a consistent but distorted per-city point (e.g. "Los Angeles" at 28.6N) | – | used only as a regional descriptor; `distance` is used for length |

## December chart

Loads are fixed (Lexington→Fort Wayne, 360 mi, Dry Van, 32,000 lb); only the date varies. The model also
needs the day's market state, so `market_index` and `quote_signal` are set to each December date's median
across `validation.csv` (both are date-level quantities supplied for every December day).
