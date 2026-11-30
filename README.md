# Stroke Prediction — XGBoost %97

Repo 11 of the GitHub 200-notebooks project.

A reproduction and extension of a Kaggle notebook, with a full 30-cell EDA,
model training and honest validation of the 97% claim on a small,
strongly imbalanced test set.

Training and results follow the source baseline (same 80/20 split, seed 0,
same BMI mean-fill, same LabelEncoder + one-hot pipeline, SMOTE on the
training set only, same 9 models and GridSearchCV tuning). Only the
variable names were renamed consistently throughout the notebook, 30 EDA
cells (EDA 1–30) were added, and a dummy/majority baseline, a learning
curve, a feature-importance table and a fairness check by age and sex were
added. No new models were added and nothing in the training pipeline was
changed, except removing a `matplotlib.use("Agg")` override so the
figure-only cells embed their charts in the notebook outputs (see
`REPORT.md` §1).

- **Source notebook:** https://www.kaggle.com/code/ahmtcnbs/stroke-prediction-xgboost-97
- **Source author:** AHMET BAŞ (`ahmtcnbs`) — published 2021-05-13 — License: Apache 2.0
- **Dataset:** Healthcare Dataset Stroke Data (Kaggle `stroke-prediction-dataset`) — 5,110 rows, 12 columns, target `stroke` (no stroke 4,861 / stroke 249, 4.87%)
- **Notebook:** `stroke-xgboost-97.ipynb` (55 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`

## Results (reproduced, test set n=1,022, 54 stroke cases, seed 0)

The downloaded source file has no stored outputs, so the "97%" is the Kaggle
page title only — there is no claimed number in the file to compare against.
These numbers were produced by re-running the code. The closest number to
97% in this run is the XGBoost 10-fold CV mean accuracy, **0.9697** — but
that CV is measured on the SMOTE-balanced training set, not on real patients.

| Model | Test accuracy | 10-fold CV mean | ROC-AUC | Precision (stroke) | Recall (stroke) | F1 (stroke) |
|---|---|---|---|---|---|---|
| XGBoost | **0.9452** | 0.9697 | 0.5339 | 0.4000 | 0.0741 | 0.1250 |
| Random Forest | 0.9442 | 0.9716 | 0.5159 | 0.2857 | 0.0370 | 0.0656 |
| AdaBoost | 0.9012 | 0.9418 | 0.5544 | 0.1385 | 0.1667 | 0.1513 |
| Decision Tree | 0.8973 | 0.9493 | 0.5786 | 0.1600 | 0.2222 | 0.1860 |
| Bernoulli NB | 0.8444 | 0.8709 | 0.6468 | 0.1523 | 0.4259 | 0.2244 |
| k-NN | 0.8180 | 0.8912 | 0.6766 | 0.1489 | 0.5185 | 0.2314 |
| Logistic Regression | 0.7769 | 0.7863 | 0.7511 | 0.1548 | 0.7222 | 0.2549 |
| SVM | 0.7211 | 0.7850 | 0.7391 | 0.1310 | 0.7593 | 0.2234 |
| Gaussian NB | 0.3317 | 0.6450 | 0.6297 | 0.0709 | 0.9630 | 0.1321 |

The ROC-AUC column is the source's own computation on hard class
predictions (see `REPORT.md` §6.3) — only the tuned XGBoost's 0.7946 is
probability-based.

**Tuned XGBoost** (`learning_rate=0.1`, `eval_metric="error"`): test accuracy
**0.9452**, stroke precision 0.4000, stroke recall 0.0741, stroke F1 0.1250,
ROC-AUC **0.7946**. Confusion matrix (rows = true, columns = predicted):
[[962, 6], [50, 4]] — it finds 4 of the 54 stroke cases and misses 50.

**Read the 97% with care — and read the accuracy with care.** The
do-nothing dummy baseline (predict "no stroke" for everyone) scores
**0.9472 accuracy on the same test set, higher than every model**, with
0.0000 recall. Accuracy is the wrong headline when 95% of patients had no
stroke. The honest headline is stroke recall: XGBoost finds 4/54, the
Decision Tree 12/54, Logistic Regression 39/54. No model here is a usable
stroke detector. Strongest signals: age (stroke rate 0.13% at 0–30 →
20.65% at 76+), glucose above 181 (13.55%), hypertension + heart disease
together (20.31%).

![Target balance](outputs/figures/eda05_target_balance.png)

![Stroke rate by age band](outputs/figures/eda20_age_bands.png)

![Confusion matrices, all 9 models](outputs/figures/confusion_matrices.png)

![ROC curves, all 9 models](outputs/figures/roc_curves.png)

![Tuned XGBoost confusion matrix](outputs/figures/xgb_confusion_matrix.png)

## What's inside

- `stroke-xgboost-97.ipynb` — clean notebook: 55 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
  source preprocessing (BMI mean-fill, LabelEncoder, one-hot, SMOTE on train only), 9 models + GridSearchCV tuning, tuned XGBoost,
  validation (CV, confusion matrices, ROC, classification report, feature importance, learning curve, fairness check)
- `data/healthcare-dataset-stroke-data.csv` — dataset (5,110 rows)
- `outputs/figures/` — 30 PNG charts
- `outputs/tables/` — 23 CSV tables (model comparison, CV, tuning results, classification report, dummy baseline, fairness, …)
- `REPORT.md` — complete report (claimed vs reproduced, validation, limitations)

## How to run

```bash
cd 11-stroke-xgboost-97
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  stroke-xgboost-97.ipynb \
  --output stroke-xgboost-97.ipynb \
  --ExecutePreprocessor.timeout=7200
```

Runs in about 10 minutes on a quiet machine and up to about 40 minutes
depending on machine load (GridSearchCV on 4 models is the slow part;
keep the per-cell timeout at 7200 seconds — a run under heavy load hit a
3,600-second per-cell timeout in the GridSearchCV cell) and regenerates
`outputs/figures/` and `outputs/tables/`.

## License / attribution

Source notebook by AHMET BAŞ, Apache 2.0:
https://www.kaggle.com/code/ahmtcnbs/stroke-prediction-xgboost-97

Dataset: Healthcare Dataset Stroke Data, Kaggle `stroke-prediction-dataset`
(fedesoriano).

This reproduction is released under the same Apache 2.0 terms. Please credit
the original author when reusing it. This is a learning notebook, not a medical
diagnosis tool.
