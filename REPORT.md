# Stroke Prediction from Healthcare Records: Ranking by Average Precision and Calibrated Probabilities

## 1. Title

Stroke Prediction from Healthcare Records: Ranking by Average Precision, Tuning Thresholds Out-of-Fold, and Calibrating the Probabilities

## 2. Abstract

This project predicts stroke from 10 healthcare-record fields — 5,110 patients, only 249 strokes (4.87%). The class balance dominates the analysis: Random Forest scores 0.9491 accuracy while catching zero strokes, and kNN scores 0.9442 with the same zero recall. Five models are therefore ranked by average precision, not accuracy, and validated with 5-fold cross-validation.

The best model by average precision is class-weighted logistic regression: test accuracy **0.7681**, stroke recall **0.82**, ROC-AUC 0.8473, average precision **0.2507**. Its tuned threshold (0.85, chosen on training out-of-fold predictions) trades recall for precision: accuracy 0.9247, recall 0.36, F1 0.3186. The tuned XGBoost reaches the best test F1, 0.3386. A Platt-calibrated version of the logistic model cuts the Brier score from 0.1586 to **0.0411**, and its reliability table shows predicted probabilities tracking observed stroke rates closely. The final live demo is **2/3 correct** — test row #33, a real stroke patient with predicted probability 0.830, is called "no stroke" because the tuned threshold is 0.85 — and that miss is reported exactly, not smoothed over.

## 3. Gap

Two habits make most stroke notebooks on this file misleading. First, ranking by accuracy: Random Forest (0.9491) and kNN (0.9442) would "win" while catching no strokes at all. The accuracy ranking and the average-precision ranking disagree, and the accuracy ranking is the wrong one. Second, missing BMI is usually dropped or filled before the split — but the 201 patients without a BMI value have a stroke rate of 0.199, against 0.043 for patients with one. Deleting those rows deletes the highest-risk group in the data; filling BMI with the global mean before the split leaks.

What was missing was a notebook that ranks by average precision, treats missing BMI as information (a flag, filled inside the pipeline), and calibrates the probabilities — because a screening score whose "20%" means 20% is more useful than a sharper-looking uncalibrated one.

## 4. Innovation

- **Two rankings, printed side by side.** The same five models are ranked by average precision (logistic regression first, 0.2439 CV) and by accuracy (Random Forest first, 0.9511 CV) — with the explicit note that if the two rankings disagree, accuracy was ranking the majority class.
- **Missing BMI as a feature.** `bmi_was_missing` is added as a flag, and BMI itself is filled by the median imputer *inside* the pipeline, fitted on training rows only — the test set never shapes the fill value.
- **Out-of-fold threshold tuning.** Thresholds are chosen on 5-fold training out-of-fold predictions only (logistic regression 0.85, XGBoost 0.60) and scored once on the test set.
- **Calibration with a reliability table.** Platt (sigmoid) calibration of the best model cuts the Brier score from 0.1586 to 0.0411, and the reliability table shows mean predicted vs observed rates per bin (for example 0.138 predicted vs 0.198 observed in the 0.1–0.2 bin).
- **A rejected tuning.** XGBoost `scale_pos_weight` 5/10/19 was tried; the best (5, CV AP 0.2262) did not clearly beat logistic regression's 0.2439, so it was not adopted.
- **Engineered features.** `bmi_was_missing`, `vascular_risk_count` (stroke rate 0.013 at count 0 → 0.259 at count 4), `glucose_x_bmi` and an ordered `age_band`.

## 5. Methodology

1. **Load** the local file `healthcare-dataset-stroke-data.csv` (5,110 rows × 12 columns).
2. **Target:** `stroke` becomes `target`; the `id` column is dropped. Target: 249 strokes (4.87%), 4,861 no stroke.
3. **Explore:** descriptive statistics, exact duplicates (0), missing values (BMI missing in 201 rows), and the stroke rate for patients with vs without a BMI value (0.199 vs 0.043).
4. **Engineer** four features: `bmi_was_missing`, `vascular_risk_count`, `glucose_x_bmi`, `age_band`. Total features: 14.
5. **Split** stratified 80/20 with `random_state=42`: train 4,088 rows, test 1,022 rows (50 strokes, 31 test rows with missing BMI).
6. **Preprocess** inside each pipeline: median imputation + standard scaling for numeric columns, most-frequent imputation + one-hot encoding for categorical columns.
7. **Train** five models: class-weighted logistic regression, kNN (k=5), class-weighted Random Forest, XGBoost (scale_pos_weight set from the training balance) and class-weighted LightGBM.
8. **Validate** with 5-fold stratified cross-validation on the training data only, scoring accuracy, ROC-AUC, average precision and recall.
9. **Tune thresholds** for logistic regression and XGBoost on training out-of-fold predictions, then score the chosen thresholds once on the test set.
10. **Try** XGBoost `scale_pos_weight` 5/10/19 under the rule that it must clearly beat the best CV average precision (0.2439); reject if it does not.
11. **Calibrate** the best model with Platt scaling (3-fold), report Brier scores before/after and a reliability table.
12. **Evaluate** on the test set: accuracy, precision, recall, F1, ROC-AUC, average precision, classification report, calibration plot, confusion matrices and feature importance. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are the healthcare stroke file `healthcare-dataset-stroke-data.csv` — 5,110 patients, 10 record fields plus the stroke target — factual provenance only; no external notebook or author is referenced here.

| Item | Value |
|---|---|
| Rows | 5,110 |
| Columns loaded | 12 (`id` + 10 fields + `stroke`) |
| Target | stroke 249 (4.87%), no stroke 4,861 (95.13%) |
| Exact duplicate rows | 0 |
| Missing values | BMI missing in 201 rows (all other columns complete) |
| Stroke rate, BMI present | 0.043 (4,909 patients) |
| Stroke rate, BMI missing | 0.199 (201 patients) |
| Engineered features | 4 (bmi_was_missing, vascular_risk_count, glucose_x_bmi, age_band) |
| Total features modelled | 14 |
| Train rows | 4,088 |
| Test rows | 1,022 (50 strokes; 31 rows with missing BMI) |

Stroke rates by group: hypertension 0.133 vs 0.040; heart disease 0.170 vs 0.042; married 0.066 vs unmarried 0.017; self-employed 0.079 vs children 0.003; age 0–30: 0.001, 30–45: 0.010, 45–60: 0.050, 60–75: 0.097, 75–100: 0.206.

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Cross-validation (5-fold, training data only)

Ranked by average precision (the honest ranking for 5% positives):

| Model | CV accuracy | CV ROC-AUC | CV avg precision | CV recall (stroke) |
|---|---|---|---|---|
| Logistic Regression | 0.7595 | 0.8531 | 0.2439 | 0.7992 |
| XGBoost | 0.8209 | 0.8306 | 0.2206 | 0.5877 |
| LightGBM | 0.9229 | 0.8155 | 0.2026 | 0.1805 |
| Random Forest | 0.9511 | 0.8234 | 0.1932 | 0.0251 |
| kNN (k=5) | 0.9477 | 0.6485 | 0.1173 | 0.0705 |

Ranked by accuracy (the ranking most notebooks use): Random Forest 0.9511, kNN 0.9477, LightGBM 0.9229, XGBoost 0.8209, Logistic Regression 0.7595. The two rankings disagree — accuracy was ranking the majority class.

### Test set (n = 1,022; 50 strokes)

| Model | Accuracy | Precision | Recall (stroke) | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7681 | 0.1524 | 0.8200 | 0.2571 | 0.8473 | 0.2507 |
| XGBoost | 0.8200 | 0.1716 | 0.7000 | 0.2756 | 0.8407 | 0.2461 |
| LightGBM | 0.9325 | 0.2683 | 0.2200 | 0.2418 | 0.8161 | 0.1877 |
| Random Forest | 0.9491 | 0.0000 | 0.0000 | 0.0000 | 0.8076 | 0.1681 |
| kNN (k=5) | 0.9442 | 0.0000 | 0.0000 | 0.0000 | 0.6471 | 0.0839 |
| Logistic Regression (tuned threshold 0.85) | 0.9247 | 0.2857 | 0.3600 | 0.3186 | 0.8473 | 0.2507 |
| XGBoost (tuned threshold 0.60) | 0.8777 | 0.2302 | 0.6400 | 0.3386 | 0.8407 | 0.2461 |

Best model on average precision: **Logistic Regression**. Best test F1: **XGBoost at tuned threshold 0.60 (0.3386)**.

### Classification report — Logistic Regression, test set (n = 1,022)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 (no stroke) | 0.9880 | 0.7654 | 0.8626 | 972 |
| 1 (stroke) | 0.1524 | 0.8200 | 0.2571 | 50 |
| **Accuracy** | | | **0.7681** | **1,022** |
| Macro avg | 0.5702 | 0.7927 | 0.5598 | 1,022 |
| Weighted avg | 0.9472 | 0.7681 | 0.8330 | 1,022 |

### Threshold tuning (chosen on training out-of-fold predictions only)

| Model | OOF best threshold | OOF F1 | OOF avg precision | Test at 0.50 | Test at tuned |
|---|---|---|---|---|---|
| Logistic Regression | 0.85 | 0.2823 | 0.2290 | acc 0.7681, prec 0.1524, recall 0.8200, F1 0.2571 | acc 0.9247, prec 0.2857, recall 0.3600, F1 0.3186 |
| XGBoost | 0.60 | 0.2497 | 0.1943 | acc 0.8200, prec 0.1716, recall 0.7000, F1 0.2756 | acc 0.8777, prec 0.2302, recall 0.6400, F1 0.3386 |

### scale_pos_weight tuning — not adopted

| scale_pos_weight | CV avg precision | CV ROC-AUC |
|---|---|---|
| 5 | 0.2262 | 0.8362 |
| 10 | 0.2234 | 0.8341 |
| 19 | 0.2222 | 0.8290 |

Best value (5, CV AP 0.2262) did not clearly beat logistic regression's 0.2439, so the current scale_pos_weight stays.

### Calibration (best model: Logistic Regression)

| Version | Brier score |
|---|---|
| Uncalibrated | 0.1586 |
| Calibrated (Platt, 3-fold) | 0.0411 |

Reliability check — predicted probability vs observed stroke rate (calibrated, test set):

| Bin | Mean predicted | Observed rate | n |
|---|---|---|---|
| (0.0, 0.1] | 0.025 | 0.020 | 868 |
| (0.1, 0.2] | 0.138 | 0.198 | 106 |
| (0.2, 0.3] | 0.239 | 0.220 | 41 |
| (0.3, 0.5] | 0.382 | 0.429 | 7 |

![Calibration plot (test set)](figures/calibration-plot.png)

![Calibration plot (test set, titled)](figures/calibration-plot-titled.png)

![Confusion matrices for all five models](figures/confusion-matrices.png)

### Feature importance (top 10)

Random Forest: age 0.227, age_band 0.122, avg_glucose_level 0.118, bmi 0.108, glucose_x_bmi 0.106, vascular_risk_count 0.085, bmi_was_missing 0.021, hypertension 0.019, smoking_status never smoked 0.018, work_type Private 0.015.

XGBoost: age_band 0.225, age 0.133, vascular_risk_count 0.095, bmi_was_missing 0.056, work_type Self-employed 0.037, hypertension 0.033, gender Male 0.032, glucose_x_bmi 0.032, heart_disease 0.031, Residence_type Urban 0.029.

LightGBM (split counts): bmi 1961, avg_glucose_level 1958, glucose_x_bmi 1559, age 1466, vascular_risk_count 209, smoking_status never smoked 182, hypertension 178, bmi_was_missing 144, smoking_status smokes 135, work_type Private 133.

![Random Forest feature importance (top 10)](figures/feature-importance-rf.png)

![XGBoost feature importance (top 10)](figures/feature-importance-xgb.png)

![LightGBM feature importance (top 10)](figures/feature-importance-lgbm.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 4,088 training rows. Logistic regression leads on CV average precision (0.2439) and CV ROC-AUC (0.8531); its test average precision (0.2507) agrees within 0.007, so the ranking holds on unseen data.
- **Train/test gap:** logistic regression train accuracy 0.7581 vs test 0.7681 (gap −0.0100); XGBoost +0.0144; LightGBM +0.0599 (train 0.9924 vs test 0.9325, with train stroke recall 1.0000 vs test 0.2200 — LightGBM memorised the training strokes); Random Forest +0.0509 (train 1.0000 vs test 0.9491, train recall 1.0000 vs test 0.0000).
- **Overfit / underfit verdict:** the tree models overfit the training data (train accuracy 0.9924–1.0000, train stroke recall 1.0000) while the linear model does not (train 0.7581, test 0.7681, gap −0.0100). That is part of why the linear model is the honest best: it generalises as trained, while the trees' test scores are what remains after memorisation. Overall the task is **ceiling-limited** — the best average precision is 0.2507 against a 0.0487 base rate, and only 50 strokes sit in the test set.
- **Calibration:** Platt calibration cuts the Brier score from 0.1586 to 0.0411, and the reliability bins track the diagonal (0.138 predicted vs 0.198 observed in the 0.1–0.2 bin is the largest miss, on 106 patients).
- **Data quality:** 0 exact duplicate rows; BMI missing in 201 rows, handled by the in-pipeline median imputer plus the `bmi_was_missing` flag — no rows deleted.

## 9. Final prediction demo

The last notebook cell runs the best model (Logistic Regression, threshold 0.85) live on three held-out test rows — the first stroke patient and the first two no-stroke patients in test order:

| Test row | Predicted | P(stroke) | True | Verdict |
|---|---|---|---|---|
| #33 | no stroke (0) | 0.830 | stroke (1) | **WRONG** |
| #0 | no stroke (0) | 0.359 | no stroke (0) | CORRECT |
| #1 | no stroke (0) | 0.158 | no stroke (0) | CORRECT |

**Correct: 2 / 3.** Row #33 is a real stroke patient whose predicted probability (0.830) sits just below the tuned threshold (0.85) — the threshold that buys precision (0.2857) costs exactly this patient. The miss is the point of the demo: a tuned threshold is a trade, and the trade has a name and a number attached.

## 10. Future plan

1. **More strokes:** 249 positives is the binding limit — a larger cohort would shrink the noise in every minority-class metric and in the calibration bins.
2. **Threshold by use case:** publish screening (high recall, threshold ~0.5) and referral (high precision, threshold 0.85) operating points side by side, with the expected misses named.
3. **Calibration on more data:** re-check the reliability bins on a larger test set; the 0.1–0.2 bin (106 patients) is the thinnest evidence in the table.
4. **Missing-BMI study:** test whether the 201-patient no-BMI group needs its own model, given its 0.199 stroke rate.
5. **Better features:** add interactions (age × hypertension, glucose × BMI) and test whether average precision moves above 0.25.
6. **Fairness:** check recall by sex and age band before any screening use.

## 11. References

- Healthcare stroke file `healthcare-dataset-stroke-data.csv` (5,110 patients, 10 record fields, target `stroke`). (Data provenance; the file used here is shipped as a local CSV alongside the notebook.)
- Scikit-learn — LogisticRegression, KNeighborsClassifier, RandomForestClassifier, CalibratedClassifierCV, StratifiedKFold, Brier score, reliability analysis.
- XGBoost — gradient-boosted trees (XGBClassifier).
- LightGBM — gradient-boosted trees (LGBMClassifier).
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `11-stroke-healthcare-github.ipynb` — 34 code cells, all executed with stored outputs (execution counts 1–34, 0 errors). Run top to bottom; it regenerates `results_summary.csv`.
- **Files needed in the same folder:** `healthcare-dataset-stroke-data.csv` (5,110 rows). The notebook loads local files only — no download step and no external data path.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost, LightGBM. Random seeds are fixed (`random_state=42`) for the split, CV folds and the models, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 80/20 split, `random_state=42`, before any preprocessing. Train 4,088 rows, test 1,022 rows (50 strokes).
- **Expected outputs:** logistic regression test accuracy 0.7681, stroke recall 0.82, ROC-AUC 0.8473, average precision 0.2507; tuned threshold 0.85 gives accuracy 0.9247, F1 0.3186; XGBoost tuned threshold 0.60 gives F1 0.3386; Brier 0.1586 uncalibrated → 0.0411 calibrated; final demo 2/3 CORRECT (row #33 WRONG).
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
