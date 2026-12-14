#!/usr/bin/env bash
set -euo pipefail
python -m pip install -r requirements.txt
python validate.py
python make_figures.py
python predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
