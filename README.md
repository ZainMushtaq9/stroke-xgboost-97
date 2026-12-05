# Stroke Prediction from Healthcare Records

Predict stroke from 10 healthcare-record fields (5,110 patients, only 249 strokes) — ranked by average precision, with missing BMI kept as signal and probabilities calibrated.

## Results

| Model | Test accuracy | Precision | Recall (stroke) | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7681 | 0.1524 | 0.8200 | 0.2571 | 0.8473 | 0.2507 |
| XGBoost | 0.8200 | 0.1716 | 0.7000 | 0.2756 | 0.8407 | 0.2461 |
| LightGBM | 0.9325 | 0.2683 | 0.2200 | 0.2418 | 0.8161 | 0.1877 |
| Random Forest | 0.9491 | 0.0000 | 0.0000 | 0.0000 | 0.8076 | 0.1681 |
| kNN (k=5) | 0.9442 | 0.0000 | 0.0000 | 0.0000 | 0.6471 | 0.0839 |
| Logistic Regression (tuned thr 0.85) | 0.9247 | 0.2857 | 0.3600 | 0.3186 | 0.8473 | 0.2507 |
| XGBoost (tuned thr 0.60) | 0.8777 | 0.2302 | 0.6400 | 0.3386 | 0.8407 | 0.2461 |

- Test set: **1,022 held-out patients** (50 strokes).
- Ranked by accuracy, Random Forest (0.9491) would "win" while catching zero strokes. Ranked by average precision, logistic regression leads (CV 0.2439, test 0.2507).
- Best test F1: **XGBoost at tuned threshold 0.60 (0.3386)**.
- Calibration: Brier score **0.1586 → 0.0411** after Platt scaling; reliability bins track the diagonal.
- Train–test gap for logistic regression: **−0.0100** (no overfitting); LightGBM and Random Forest memorised the training strokes (train recall 1.0000 vs test 0.22 / 0.00).
- Final live demo in the notebook: **2/3 CORRECT** — test row #33, a real stroke patient at P(stroke)=0.830, is missed because the tuned threshold is 0.85. The miss is reported exactly.

## Data

Healthcare stroke file `healthcare-dataset-stroke-data.csv`: 5,110 patients, 249 strokes (4.87%), 0 exact duplicates. BMI missing in 201 rows — and those patients have a 0.199 stroke rate vs 0.043 for the rest, so missingness is kept as a flag (`bmi_was_missing`) and BMI is filled inside the pipeline, never before the split. Engineered features: vascular risk count (stroke rate 0.013 at count 0 → 0.259 at count 4), glucose × BMI, ordered age band.

![Calibration plot (test set)](figures/calibration-plot-titled.png)

![Confusion matrices for all five models](figures/confusion-matrices.png)

![XGBoost feature importance (top 10)](figures/feature-importance-xgb.png)

## Files

- `11-stroke-healthcare-github.ipynb` — the full analysis, 34 code cells, executed with stored outputs (0 errors). Loads the local CSV, engineers the risk features, ranks five models by average precision, tunes thresholds out-of-fold, calibrates the best model, and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: calibration plot, confusion matrices, and feature importance for Random Forest, XGBoost and LightGBM.

## Rerunning

Python 3.12.3 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost and LightGBM. Place `healthcare-dataset-stroke-data.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
