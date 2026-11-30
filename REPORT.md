# Stroke Prediction — XGBoost %97

## Complete Report — Repo 11 of the GitHub 200-Notebooks Project

**Notebook:** `stroke-xgboost-97.ipynb` (55 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 30 November 2026
**Seed used everywhere:** 0 (`RANDOM_SEED = 0`; SMOTE `random_state=2`; GridSearchCV 10-fold)

**What changed in this rebuild (29–30 November 2026):**
training and results are identical to the checked baseline — same split
(80/20, seed 0, **not** stratified, as in the source), same preprocessing
(BMI filled with the mean, LabelEncoder on the 5 categorical columns,
ColumnTransformer one-hot on columns [0, 5, 9]), same SMOTE on the training
set only (`random_state=2`), same 9 models, same GridSearchCV tuning on
4 models, same tuned XGBoost. Only the variable names were renamed
consistently throughout the notebook, 30 EDA cells (EDA 1–30) were added,
and a dummy/majority baseline, a learning curve, a feature-importance
table and a fairness check by age and sex were added. No new models were
added and nothing in the training pipeline was changed.

**No-markdown rebuild (29 November 2026, user rule):** the notebook is
55 code cells only (0 markdown cells), each EDA code cell starting with a
short `print("EDA N")` line.

**Environment/output fix (not a pipeline change):** the rebuilt notebook
as first written set `matplotlib.use("Agg")`, which makes `plt.show()`
produce no embedded figure, so the 5 figure-only cells (model comparison,
confusion matrices, ROC curves, tuned XGBoost confusion matrix and ROC
curve) executed with **no stored output** even though the PNG files were
saved. The Agg override was removed so the inline backend embeds the
figures, and a one-line `print("saved ...")` was added to each of those
5 cells so every code cell has a visible output. No figure, model, split
or number changed — the PNGs are byte-identical to the first run's.

---

## 1. Source

| Item | Detail |
|---|---|
| Source notebook | https://www.kaggle.com/code/ahmtcnbs/stroke-prediction-xgboost-97 |
| Source file (audit only, not in this folder) | Kept in `../_source-archive/11-stroke-xgboost-97/stroke-prediction-xgboost-97.ipynb` (16,938 bytes, as downloaded via the Kaggle CLI) |
| Author | AHMET BAŞ (Kaggle username `ahmtcnbs`) |
| Published | 2021-05-13 (from the Kaggle page) |
| License | Apache 2.0 (Kaggle default for notebooks) |
| Dataset used by the source | Healthcare Dataset Stroke Data (`healthcare-dataset-stroke-data.csv`, Kaggle dataset `stroke-prediction-dataset`) |
| Models in the source | XGBoost, Logistic Regression, SVM, k-NN, Gaussian NB, Bernoulli NB, Decision Tree, Random Forest, AdaBoost; GridSearchCV tuning on XGBoost, k-NN, Decision Tree and Random Forest; tuned XGBoost |

**Attribution:** This repo is a reproduction and extension of the Kaggle
notebook above. The original work is by AHMET BAŞ. The new notebook,
the 30-cell EDA, the dummy baseline, the learning curve, the
feature-importance table, the fairness check and this report are new work
built on it. The source notebook is kept unchanged in
`_source-archive/11-stroke-xgboost-97/` for audit only; it is not part of
this repo folder.

**Important note on the source file:** The downloaded source `.ipynb`
contains **38 code cells, 21 markdown cells and 0 stored outputs** (all
execution counts are empty). That means **no accuracy, precision, recall
or other result can be read from the file itself** — there is no claimed
number written in the file to copy. The "97%" exists only in the
notebook's **title** ("Stroke Prediction - XGBoost %97"), with no number
in the code or its (empty) outputs to support it. Section 5 therefore
lists the source claim as "title only, not recorded in the file" and
compares it with the numbers produced by re-running the code. Nothing in
this report is copied from a claim that does not exist in the file.

What the source code does (by cell number in the downloaded file):

- **Cells 2–12:** imports, load the CSV, `info()`, missing-value counts,
  a missingness chart, fill BMI missing values with the mean, `describe()`.
- **Cells 15–35:** correlation heatmap, count plots (gender, married,
  work type, residence, smoking, stroke), distribution plots, scatter
  plots, violin plot, pair plot.
- **Cells 37–48:** `head()`, LabelEncoder on the categorical columns,
  `x = df.iloc[:, 1:-1]`, `y = df.iloc[:, -1]`, ColumnTransformer
  one-hot on columns [0, 5, 9], 80/20 train/test split (seed 0), SMOTE
  on the training set (`random_state=2`).
- **Cells 50–53:** 9 models, each scored with accuracy, 10-fold CV mean
  accuracy, standard deviation, ROC-AUC, precision, recall and F1;
  model-comparison bar chart.
- **Cells 55–57:** GridSearchCV (10-fold, accuracy) on XGBoost, k-NN,
  Decision Tree and Random Forest; tuned XGBoost
  (`eval_metric="error", learning_rate=0.1`) refit and evaluated.

---

## 2. Dataset

| Item | Detail |
|---|---|
| Dataset | Healthcare Dataset Stroke Data |
| Kaggle dataset | `stroke-prediction-dataset` (fedesoriano) |
| Local copy in this repo | `data/healthcare-dataset-stroke-data.csv` (5,110 rows) |
| Rows | **5,110** |
| Columns | **12** — id, gender, age, hypertension, heart_disease, ever_married, work_type, Residence_type, avg_glucose_level, bmi, smoking_status, stroke (target) |
| Target | `stroke`: 0 = no stroke, 1 = stroke. **No stroke: 4,861 (95.13%)**; **stroke: 249 (4.87%)**. The data is strongly imbalanced — fewer than 1 in 20 patients had a stroke. |
| Duplicated rows | **0** exact duplicates; id is unique for all 5,110 rows |
| Literal missing values (NaN) | **bmi: 201 (3.93%)** — the only column with missing values. Missingness is not random: bmi is missing for **40 of 249 stroke patients (16.06%)** but only 161 of 4,861 non-stroke patients (3.31%). Filling it with the mean (as the source does) erases a signal that is itself predictive — see Section 8. |

Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):

| Column | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| age | 43.23 | 22.61 | 0.08 | 25.0 | 45.0 | 61.0 | 82.0 |
| hypertension | 0.097 | 0.297 | 0 | 0 | 0 | 0 | 1 |
| heart_disease | 0.054 | 0.226 | 0 | 0 | 0 | 0 | 1 |
| avg_glucose_level | 106.15 | 45.28 | 55.12 | 77.25 | 91.88 | 114.09 | 271.74 |
| bmi (n=4,909) | 28.89 | 7.85 | 10.3 | 23.5 | 28.1 | 33.1 | 97.6 |

Categorical levels: gender Female 2,994 / Male 2,115 / Other 1;
ever_married Yes 3,353 / No 1,757; work_type Private 2,925 /
Self-employed 819 / Govt_job 657 / children 687 / Never_worked 22;
Residence_type Urban 2,596 / Rural 2,514; smoking_status never smoked
1,892 / Unknown 1,544 / formerly smoked 885 / smokes 789.

### Encoding

LabelEncoder (alphabetical order) on the 5 categorical columns, exactly
as in the source — gender Female = 0, Male = 1, Other = 2; ever_married
No = 0, Yes = 1; work_type Govt_job = 0, Never_worked = 1, Private = 2,
Self-employed = 3, children = 4; Residence_type Rural = 0, Urban = 1;
smoking_status Unknown = 0, formerly smoked = 1, never smoked = 2,
smokes = 3. The ColumnTransformer then one-hot encodes columns [0, 5, 9]
(gender, work_type, smoking_status) and passes the other 7 columns
through, giving 19 features. The feature-importance names in Section 6.4
are the pipeline names (`remainder__x1` = age, `encoder__x9_1.0` =
formerly smoked, and so on) — decoded in the table there.

### Split (source)

80/20, seed 0, **not stratified**: train 4,088 (195 stroke / 3,893 no
stroke), test **1,022 (54 stroke / 968 no stroke)**. SMOTE
(`random_state=2`) is applied to the training set only, giving a balanced
training set of 7,786 rows (3,893 stroke / 3,893 no stroke). The test set
is never resampled, so its 54 stroke cases are real, untouched patients —
but 54 is a small number, and one more (or fewer) detected stroke moves
stroke recall by ~1.9 percentage points.

---

## 3. EDA summary — 30 cells

The notebook contains **exactly 30 EDA code cells**, each as a code cell
only (no markdown heading — the notebook has 0 markdown cells). Each EDA
code cell starts with a short `print("EDA N")` line so the numbering is
visible from the code alone. Every cell produces a real output (table or
chart). All EDA cells work on a copy of the data (`eda_df`), so they
cannot change the training data or the results. Cell 1 loads the data;
EDA 1–30 are notebook cells 2–31.

| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape and columns | Shape, columns | 5,110 rows × 12 columns |
| 2 | First 10 rows | `head(10)` | Real patient records; id 67–72,940 |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe(include="all")` | age mean 43.23; glucose mean 106.15; bmi mean 28.89 (n=4,909) |
| 5 | Target balance | Counts and % | No stroke 4,861 (95.13%) vs stroke 249 (4.87%) — strongly imbalanced |
| 6 | Missing values | NaNs per column | Only bmi missing: 201 (3.93%) |
| 7 | Duplicates and unique values | Duplicates, unique counts | 0 duplicated rows; id unique 5,110/5,110; gender 3 levels, work_type 5, smoking_status 4 |
| 8 | Histograms of numeric features | 5 histograms | age spans 0.08–82 (mean 43.23, median 45); glucose right-skewed (median 91.88 vs mean 106.15, max 271.74); bmi roughly bell-shaped around 28–29 |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + boxplots | age 0 outliers; avg_glucose_level 627; bmi 110 — the glucose "outliers" are real high readings, kept |
| 10 | Correlation matrix (numbers) | 6×6 correlation table | Strongest with stroke: age 0.245; all other correlations below 0.14 |
| 11 | Correlation heatmap | Heatmap of the same matrix | No dark off-diagonal pair — no multicollinearity problem |
| 12 | Age by stroke | Describe + histograms by stroke | Stroke patients are far older: mean age 67.73 vs 41.97 |
| 13 | Glucose by stroke | Describe + histograms by stroke | Mean glucose 132.54 (stroke) vs 104.80 (no stroke) |
| 14 | BMI by stroke | Describe + histograms by stroke | Mean bmi 30.47 (stroke) vs 28.82 (no stroke) — small gap, large overlap |
| 15 | Age vs BMI by gender | Scatter, coloured by gender | Children cluster at low age and low bmi; no clean dividing line |
| 16 | Age vs glucose by gender | Scatter, coloured by gender | Glucose rises slightly with age; stroke cases sit at high age |
| 17 | Count plots | Count plots of the 5 categorical columns | Private workers dominate; "Unknown" is the second-largest smoking group |
| 18 | Stroke rate by gender | Rate per gender | Female 0.0471 (141/2,994); Male 0.0511 (108/2,115); Other 0/1 |
| 19 | Stroke rate by risk factors | Rate by hypertension × heart_disease | Neither 0.0339; hypertension only 0.1221; heart disease only 0.1604; both 0.2031 |
| 20 | Stroke rate by age band | Rate per age band + chart | 0–30: 0.0013 (2/1,570); 31–45: 0.0105; 46–60: 0.0497; 61–75: 0.0965; 76+: 0.2065 (96/465) |
| 21 | Stroke rate by BMI category | Rate per BMI band | Underweight 0.0029; normal 0.0294; overweight 0.0532; obese 0.0507 |
| 22 | Stroke rate by glucose band | Rate per glucose band | ≤100: 0.0358; 101–140: 0.0380; 141–180: 0.0588; 181+: 0.1355 (79/583) |
| 23 | Stroke rate by work type | Rate per work type | Self-employed 0.0794 (65/819) highest; children 0.0029 (2/687); Never_worked 0/22 |
| 24 | Stroke rate by smoking status | Rate per smoking status | Formerly smoked 0.0791 (70/885) highest; Unknown 0.0304 lowest |
| 25 | Stroke rate by married / residence | Rates + charts | Married 0.0656 (220/3,353) vs unmarried 0.0165 — confounded by age (married patients are older) |
| 26 | Violin plots | Violin plots of stroke vs 6 categorical features (gender, hypertension, heart disease, ever married, work type, residence) | Stroke cases shift older and higher-glucose; the categorical splits mirror the rate tables |
| 27 | Pair relationships | Pair plot of the 6 numeric columns | Age separates the groups most; no feature pair separates them cleanly |
| 28 | Group means by stroke | Mean per numeric feature, both groups | Biggest gaps: age +25.76 years, glucose +27.74, hypertension +0.18, heart_disease +0.14, bmi +1.65 |
| 29 | Correlation of every feature with stroke, ranked | Ranked table + bar chart | age 0.245, heart_disease 0.135, avg_glucose_level 0.132, hypertension 0.128, bmi 0.042 |
| 30 | Missing BMI by stroke | Missing counts and % by target | bmi missing in 16.06% of stroke patients vs 3.31% of non-stroke patients — missingness itself carries signal |

**Main EDA conclusions:** age dominates (stroke rate 0.13% at 0–30 →
20.65% at 76+; mean age 67.7 for stroke vs 42.0 without). Glucose above
181 and the combination of hypertension + heart disease also mark high
risk. BMI matters little on its own. The target is 95.13% "no stroke",
so accuracy alone is a misleading metric here (see Section 5) — and bmi
missingness is 5× more common among stroke patients, so the source's
mean-fill hides real information.

---

## 4. Models

### 4.1 Preprocessing (source)

1. Fill the 201 missing bmi values with the bmi mean (**28.8932**).
2. LabelEncoder on the 5 categorical columns (Section 2).
3. Feature matrix `x = df.iloc[:, 1:-1]` (10 columns: everything except
   id and stroke), target `y = df.iloc[:, -1]`.
4. ColumnTransformer: OneHotEncoder on columns [0, 5, 9] (gender,
   work_type, smoking_status), remainder passthrough — 19 features.
5. Train/test split 80/20, seed 0, not stratified (Section 2).
6. SMOTE (`random_state=2`) on the training set only → 7,786 balanced
   rows. The test set is untouched.

### 4.2 Models (source, all trained on the SMOTE-balanced training set)

| Model | Settings |
|---|---|
| XGBoost | `XGBClassifier(learning_rate=0.1, objective="binary:logistic", random_state=0, eval_metric="mlogloss")` |
| Logistic Regression | `LogisticRegression(random_state=0)`, defaults |
| SVM | `SVC(random_state=0)`, defaults (RBF) |
| k-NN | `KNeighborsClassifier()`, defaults (k=5) |
| Gaussian NB | `GaussianNB()`, defaults |
| Bernoulli NB | `BernoulliNB()`, defaults |
| Decision Tree | `DecisionTreeClassifier(random_state=0)`, defaults |
| Random Forest | `RandomForestClassifier(random_state=0)`, defaults (100 trees) |
| AdaBoost | `AdaBoostClassifier()`, defaults |

Each model is scored on the test set (n=1,022) and with 10-fold
cross-validation on the balanced training set.

### 4.3 Tuning (source)

GridSearchCV (10-fold, scoring = accuracy) on the balanced training set:

| Model | Best CV accuracy | Best parameters |
|---|---|---|
| XGBoost | 0.9697 | `{'eval_metric': 'error', 'learning_rate': 0.1}` |
| k-NN | 0.9071 | `{'metric': 'manhattan', 'n_neighbors': 5}` |
| Decision Tree | 0.9520 | `{'criterion': 'entropy', 'random_state': 0}` |
| Random Forest | **0.9723** | `{'criterion': 'entropy', 'n_estimators': 100, 'random_state': 0}` |

Note the tuned Random Forest's CV score (0.9723) is actually higher than
the tuned XGBoost's (0.9697) — but the source only refits XGBoost as the
"tuned" model, so this report follows the source and evaluates the tuned
XGBoost on the test set.

### 4.4 Dummy / majority baseline (addition — not in the source)

`DummyClassifier(strategy="most_frequent")` on the test split (n=1,022).
This is the number every accuracy in Section 5 must be judged against.

| Baseline | Accuracy | Precision (stroke) | Recall (stroke) | F1 (stroke) | Test n |
|---|---|---|---|---|---|
| Dummy (most_frequent — predict "no stroke" for everyone) | **0.9472** | 0.0000 | 0.0000 | 0.0000 | 1,022 |

Read this before Section 5: on this test set, doing nothing scores
0.9472 accuracy with 0.0000 recall. **Every model in Section 5 scores
below the dummy on accuracy.** The models are only worth anything if
they find stroke cases the dummy misses — and Section 5 shows how few
they find.

---

## 5. Results — claimed vs reproduced accuracy

**Read this table carefully.** The source file has no stored outputs, so
there is **no source-claimed accuracy in the file** to compare against.
The "97%" is the notebook's title only. The "Claimed" column below is
therefore honestly marked "title only — not recorded in the file", and
the "Reproduced" column is what this project actually measured by
re-running the code (seed 0, test n=1,022, 54 stroke cases).

| Model | Claimed accuracy (source file) | Reproduced test accuracy | 10-fold CV mean accuracy | ROC-AUC | Precision (stroke) | Recall (stroke) | F1 (stroke) |
|---|---|---|---|---|---|---|---|
| XGBoost | — title only, not recorded in the file | **0.9452** | 0.9697 | 0.5339 | 0.4000 | 0.0741 | 0.1250 |
| Random Forest | — title only, not recorded in the file | 0.9442 | 0.9716 | 0.5159 | 0.2857 | 0.0370 | 0.0656 |
| AdaBoost | — title only, not recorded in the file | 0.9012 | 0.9418 | 0.5544 | 0.1385 | 0.1667 | 0.1513 |
| Decision Tree | — title only, not recorded in the file | 0.8973 | 0.9493 | 0.5786 | 0.1600 | 0.2222 | 0.1860 |
| Bernoulli NB | — title only, not recorded in the file | 0.8444 | 0.8709 | 0.6468 | 0.1523 | 0.4259 | 0.2244 |
| k-NN | — title only, not recorded in the file | 0.8180 | 0.8912 | 0.6766 | 0.1489 | 0.5185 | 0.2314 |
| Logistic Regression | — title only, not recorded in the file | 0.7769 | 0.7863 | 0.7511 | 0.1548 | 0.7222 | 0.2549 |
| SVM | — title only, not recorded in the file | 0.7211 | 0.7850 | 0.7391 | 0.1310 | 0.7593 | 0.2234 |
| Gaussian NB | — title only, not recorded in the file | 0.3317 | 0.6450 | 0.6297 | 0.0709 | 0.9630 | 0.1321 |

Full table: `outputs/tables/model_comparison.csv`.
CV table (10 folds per model): `outputs/tables/cv_table.csv`.
Tuning table: `outputs/tables/tuning_results.csv`.

**Tuned XGBoost** (`eval_metric="error", learning_rate=0.1`, refit on the
balanced training set): test accuracy **0.9452**, stroke precision
**0.4000**, stroke recall **0.0741**, stroke F1 **0.1250**, ROC-AUC
**0.7946**. Confusion matrix (rows = true, columns = predicted):
[[962, 6], [50, 4]] — it finds 4 of the 54 stroke cases and misses 50.
Full classification report: `outputs/tables/classification_report.csv`.

**What this means:** the "97%" is **not** reproduced as a test accuracy.
The closest number to 97% in this run is the XGBoost 10-fold CV mean
accuracy, **0.9697** — but that CV is measured on the SMOTE-balanced
training set, where half the rows are synthetic stroke cases, not on real
patients. On the real, untouched test set the best model (XGBoost)
scores **0.9452**, and the do-nothing dummy scores **0.9472 — higher
than every model**. Accuracy is the wrong headline here: the test set is
95% no-stroke, so a model can be "94% accurate" while finding almost no
strokes. The honest headline is the stroke recall: XGBoost finds 4/54
(0.0741); the best stroke recall among the accurate models is the
Decision Tree's 12/54 (0.2222), and Logistic Regression finds 39/54
(0.7222) but at the cost of 0.7769 accuracy. Gaussian NB finds 52/54
(0.9630) and is wrong most of the time (accuracy 0.3317). No model in
this notebook is a usable stroke detector — the notebook's own SUMMARY
cell says the same thing: "97% in the source title is NOT reproduced as
a test accuracy here".

---

## 6. Model validation

### 6.1 10-fold cross-validation — and why its mean is inflated

`cross_val_score` with `cv=10` uses plain `KFold` with **no shuffling**,
exactly as in the source, on the SMOTE-balanced training set (n=7,786).
Full per-fold table: `outputs/tables/cv_table.csv`.

| Model | CV accuracy mean ± std | CV fold accuracies |
|---|---|---|
| XGBoost | 0.9697 ± 0.0725 | 0.7522, 0.9923, 0.9961, 0.9961, 0.9897, 0.9974, 0.9936, 0.9949, 0.9910, 0.9936 |
| Random Forest | 0.9716 ± 0.0676 | 0.7689, 0.9923, 0.9974, 0.9949, 0.9949, 0.9949, 0.9923, 0.9961, 0.9871, 0.9974 |
| AdaBoost | 0.9418 ± 0.0648 | 0.7484, 0.9653, 0.9628, 0.9487, 0.9666, 0.9718, 0.9614, 0.9692, 0.9576, 0.9666 |
| Decision Tree | 0.9493 ± 0.0582 | 0.7754, 0.9718, 0.9743, 0.9692, 0.9666, 0.9705, 0.9627, 0.9781, 0.9589, 0.9653 |
| Bernoulli NB | 0.8709 ± 0.0388 | 0.7599, 0.8755, 0.8716, 0.8960, 0.8909, 0.8806, 0.8638, 0.8766, 0.8895, 0.9049 |
| k-NN | 0.8912 ± 0.0099 | 0.8870, 0.8960, 0.8870, 0.9037, 0.8999, 0.8922, 0.8702, 0.8869, 0.8843, 0.9049 |
| Logistic Regression | 0.7863 ± 0.0167 | 0.7754, 0.8164, 0.7882, 0.7856, 0.7908, 0.7933, 0.7481, 0.7956, 0.7763, 0.7931 |
| SVM | 0.7850 ± 0.0188 | 0.7702, 0.8216, 0.7908, 0.7831, 0.7689, 0.7869, 0.7571, 0.7943, 0.7686, 0.8085 |
| Gaussian NB | 0.6450 ± 0.0179 | 0.6354, 0.6341, 0.6508, 0.6560, 0.6662, 0.6329, 0.6272, 0.6375, 0.6260, 0.6838 |

**Reading — why the CV mean is inflated:** `SMOTE.fit_resample` returns
the data ordered — the 4,088 original training rows first, then the 3,698
synthetic minority rows appended. An unshuffled 10-fold split then puts
fold 1 inside the original, imbalanced block (XGBoost 0.7522, Random
Forest 0.7689) while folds 2–10 are dominated by synthetic minority rows
the model has effectively already seen, scoring 0.99+. The mean (≈0.97)
is therefore not an honest estimate of anything, and its standard
deviation (0.0725 for XGBoost) is the giveaway. The 97% in the source
title is, as far as the file allows us to tell, this CV mean — a
training-set number on resampled data, not a test result. The linear
models (Logistic Regression, SVM, Gaussian NB) show flat folds (std ≈
0.02) because they are less able to memorise the synthetic rows. The
honest estimate is the held-out test accuracy in Section 5.

### 6.2 Confusion matrices

Tuned XGBoost, test n=1,022 (rows = true, columns = predicted):

| | Predicted no stroke | Predicted stroke |
|---|---|---|
| True no stroke (968) | 962 | 6 |
| True stroke (54) | 50 | 4 |

Chart: `outputs/figures/xgb_confusion_matrix.png`. All 9 models:
`outputs/figures/confusion_matrices.png`. The pattern is the same for
every model: the "no stroke" column is nearly perfect and the "stroke"
row is mostly missed, because stroke is only 5% of the test set and the
models were trained on synthetic balanced data.

### 6.3 ROC-AUC

Two different ROC-AUCs appear in this notebook — do not mix them up.
The ROC-AUC column in the Section 5 comparison table is the source's
own computation, `roc_auc_score(y_test, y_pred)` on **hard class
predictions**, not probabilities — effectively (sensitivity +
specificity) / 2: Logistic Regression 0.7511, SVM 0.7391, k-NN 0.6766,
Bernoulli NB 0.6468, Gaussian NB 0.6297, Decision Tree 0.5786, AdaBoost
0.5544, XGBoost 0.5339, Random Forest 0.5159. The source's own printout
even formats the number with a stray "%" sign ("ROC AUC Score: 0.53 %").
The only **probability-based** ROC-AUC in the source pipeline is the
tuned XGBoost's **0.7946** (`roc_auc_score(y_test, y_prob)`). The
`roc_curves.png` chart (added cell, not in the source) plots
probability-based curves for all 9 models — SVC uses rescaled decision
scores, since it has no `predict_proba`. Note the inversion in the
hard-prediction column: the two highest-accuracy models (XGBoost,
Random Forest) have the *lowest* values, while Logistic Regression —
second-worst on accuracy — has the highest. Accuracy and ranking ability
disagree here because the test set is so imbalanced. Chart:
`outputs/figures/roc_curves.png` (9 models) and
`outputs/figures/xgb_roc_curve.png` (tuned XGBoost, AUC 0.795).

### 6.4 Classification reports (test set)

Tuned XGBoost (n=1,022): no-stroke precision 0.9506 / recall 0.9938 /
F1 0.9717 (support 968); stroke precision 0.4000 / recall 0.0741 / F1
0.1250 (support 54); macro-average F1 0.5484; weighted-average F1 0.9270.
Full table: `outputs/tables/classification_report.csv`.

### 6.5 Feature importance (tuned XGBoost)

Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
Names are the pipeline names; the decoded feature is in brackets.

| Pipeline name | Decoded feature | Importance |
|---|---|---|
| `remainder__x1` | age | 0.1196 |
| `encoder__x9_1.0` | smoking_status = formerly smoked | 0.1196 |
| `encoder__x5_2.0` | work_type = Private | 0.1096 |
| `remainder__x6` | Residence_type | 0.0770 |
| `remainder__x3` | heart_disease | 0.0763 |
| `encoder__x9_0.0` | smoking_status = Unknown | 0.0751 |
| `encoder__x9_2.0` | smoking_status = never smoked | 0.0699 |
| `encoder__x5_0.0` | work_type = Govt_job | 0.0660 |
| `encoder__x0_0.0` | gender = Female | 0.0607 |
| `encoder__x0_1.0` | gender = Male | 0.0597 |
| `remainder__x2` | hypertension | 0.0543 |
| `encoder__x5_3.0` | work_type = Self-employed | 0.0364 |
| `remainder__x4` | ever_married | 0.0307 |
| `encoder__x9_3.0` | smoking_status = smokes | 0.0280 |
| `remainder__x7` | avg_glucose_level | 0.0093 |
| `remainder__x8` | bmi | 0.0077 |
| `encoder__x0_2.0` | gender = Other | 0.0000 |
| `encoder__x5_4.0` | work_type = children | 0.0000 |
| `encoder__x5_1.0` | work_type = Never_worked | 0.0000 |

Age and smoking history dominate; bmi — the only imputed feature — is
near the bottom (0.0077), which is consistent with mean-filling having
erased its signal (Section 2).

### 6.6 Learning curve (tuned XGBoost, 5-fold, F1)

Chart: `outputs/figures/learning_curve_xgb.png`. On the SMOTE-balanced
training data, mean training F1 rises from 0.8348 (3,425 examples) to
0.9853 (6,228 examples) and mean validation F1 from 0.9106 to 0.9660.
The two smallest training sizes (622 and 2,024 examples) produce NaN F1
— the model predicts no stroke cases at all there. These are balanced-data
scores; on the real test set the same model's stroke F1 is 0.1250, so the
curve flatters the model and must not be quoted as test performance.

### 6.7 Fairness check by age and sex (addition — tuned XGBoost predictions)

Full table: `outputs/tables/fairness_age_gender.csv`. Uses the tuned
XGBoost predictions on the untouched test set, so the groups are real
patients, not resampled rows.

| Group | n | Stroke cases | Accuracy | Stroke recall | Stroke precision |
|---|---|---|---|---|---|
| Age < 65 | 829 | 24 | 0.9710 | 0.0417 | 0.5000 |
| Age ≥ 65 | 193 | 30 | 0.8342 | 0.1000 | 0.3750 |
| Gender Female | 589 | 32 | 0.9440 | 0.0312 | 0.3333 |
| Gender Male | 433 | 22 | 0.9469 | 0.1364 | 0.4286 |

The model is *least* accurate on the group where stroke is most common
(age ≥ 65: 30 of 193 patients had a stroke, and the model finds 3 of
them). Its stroke recall is 0.0312 for women (1 of 32) and 0.1364 for men
(3 of 22). With only 54 stroke cases in the test set these subgroup
recalls are noisy — one more detected stroke moves a recall by 3–4
points — but the direction is consistent: the model misses strokes
almost everywhere, and most of all where they matter.

---

## 7. Graphs and tables

All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.

### Figures — `outputs/figures/` (30 files)

| File | Content |
|---|---|
| `eda05_target_balance.png` | Stroke bar chart (4,861 vs 249) |
| `eda06_missing_values.png` | Missing values per column (bmi only) |
| `eda08_histograms.png` | Histograms of the numeric features |
| `eda09_boxplots.png` | Boxplots of the numeric features |
| `eda11_correlation_heatmap.png` | Correlation heatmap (numeric features + stroke) |
| `eda12_age_by_stroke.png` | Age distribution by stroke |
| `eda13_glucose_by_stroke.png` | Glucose distribution by stroke |
| `eda14_bmi_by_stroke.png` | BMI distribution by stroke |
| `eda15_age_vs_bmi.png` | Age vs BMI scatter, by gender |
| `eda16_age_vs_glucose.png` | Age vs glucose scatter, by gender |
| `eda17_countplots.png` | Count plots of the 5 categorical columns |
| `eda18_stroke_rate_gender.png` | Stroke rate by gender |
| `eda19_stroke_rate_risk.png` | Stroke rate by hypertension × heart_disease |
| `eda20_age_bands.png` | Stroke rate by age band |
| `eda21_bmi_categories.png` | Stroke rate by BMI category |
| `eda22_glucose_bands.png` | Stroke rate by glucose band |
| `eda23_stroke_rate_work_type.png` | Stroke rate by work type |
| `eda24_stroke_rate_smoking.png` | Stroke rate by smoking status |
| `eda25_stroke_rate_married_residence.png` | Stroke rate by married / residence |
| `eda26_violin_plots.png` | Violin plots by stroke |
| `eda27_pairplot.png` | Pair plot of the numeric columns |
| `eda29_feature_stroke_corr.png` | Ranked correlation with stroke |
| `eda30_missing_by_stroke.png` | Missing BMI by stroke |
| `model_compare.png` | Model comparison bar chart |
| `confusion_matrices.png` | Confusion matrices, all 9 models |
| `roc_curves.png` | ROC curves, all 9 models |
| `xgb_confusion_matrix.png` | Tuned XGBoost confusion matrix |
| `xgb_roc_curve.png` | Tuned XGBoost ROC curve (AUC 0.795) |
| `feature_importance.png` | Tuned XGBoost feature importance |
| `learning_curve_xgb.png` | Tuned XGBoost learning curve (F1) |

### Tables — `outputs/tables/` (23 files)

| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe(include="all")`) |
| `target_distribution.csv` | Stroke counts and percentages |
| `missing_counts.csv` | Missing values per column |
| `outliers_iqr.csv` | IQR outlier counts per numeric feature |
| `correlation_matrix.csv` | Correlation matrix (numeric features + stroke) |
| `group_means_by_stroke.csv` | Mean per numeric feature, by stroke, with difference |
| `eda18_stroke_rate_gender.csv` | Stroke rate by gender |
| `eda19_stroke_rate_risk.csv` | Stroke rate by hypertension × heart_disease |
| `eda20_age_bands.csv` | Stroke rate by age band |
| `eda21_bmi_categories.csv` | Stroke rate by BMI category |
| `eda22_glucose_bands.csv` | Stroke rate by glucose band |
| `eda23_stroke_rate_work_type.csv` | Stroke rate by work type |
| `eda24_stroke_rate_smoking.csv` | Stroke rate by smoking status |
| `eda25_stroke_rate_married_residence.csv` | Stroke rate by married / residence |
| `eda29_feature_stroke_corr.csv` | Ranked correlation of each feature with stroke |
| `eda30_missing_by_stroke.csv` | Missing BMI by stroke |
| `dummy_baseline.csv` | Dummy / majority baseline on the test split |
| `model_comparison.csv` | All 9 models: test accuracy, CV mean, ROC-AUC, precision, recall, F1 |
| `cv_table.csv` | 10-fold CV accuracies per model |
| `tuning_results.csv` | GridSearchCV best CV accuracy and parameters (4 models) |
| `classification_report.csv` | Tuned XGBoost classification report (test set) |
| `feature_importance.csv` | Tuned XGBoost feature importance (pipeline names) |
| `fairness_age_gender.csv` | Accuracy, stroke recall, stroke precision by age and sex |

### Other files in this folder

| File | Content |
|---|---|
| `stroke-xgboost-97.ipynb` | **The new notebook** — 55 code cells, 0 markdown cells, executed, no errors |
| `stroke-prediction-xgboost-97.ipynb` | **Not in this folder** — the original Kaggle notebook was kept in `../_source-archive/11-stroke-xgboost-97/` for audit only |
| `data/healthcare-dataset-stroke-data.csv` | The dataset (5,110 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |

---

## 8. Limitations

1. **No source claim to verify against.** The downloaded source file has
   no stored outputs; "97%" is the title only. The reproduced numbers
   stand on their own; the closest match is the 10-fold CV mean on
   balanced training data (0.9697), not a test accuracy.
2. **Accuracy is the wrong headline metric here.** The data is 95.13%
   "no stroke", so a do-nothing classifier scores 0.9472 accuracy with
   0.0000 recall — higher accuracy than every model in this notebook
   (Section 4.4). Precision, recall and F1 for the stroke class are the
   numbers that matter, and they are reported alongside accuracy
   everywhere in this repo.
3. **The models barely detect strokes.** Tuned XGBoost finds 4 of 54
   test strokes (recall 0.0741). The best stroke recall among the
   high-accuracy models is 0.2222 (Decision Tree). Nothing here is a
   usable stroke detector.
4. **Tiny test set for the positive class.** Only 54 stroke cases in the
   test set, so every stroke recall moves ~1.9 points per patient, and
   the fairness subgroups (Section 6.7) rest on 22–32 cases each.
5. **The split is not stratified.** The 80/20 split (seed 0) is random
   without stratification, so the test set's stroke share (5.28%) differs
   slightly from the full data (4.87%). A different seed changes the
   numbers; no separate population was used to check the model.
6. **CV scores are measured on synthetic data.** The 10-fold CV means
   (0.97 for XGBoost) come from the SMOTE-balanced training set, where
   half the rows are synthetic. They are not comparable to test accuracy
   and must not be quoted as if they were.
7. **Mean-filling hides a signal.** BMI is missing for 16.06% of stroke
   patients vs 3.31% of others, yet the source fills all 201 missing
   values with the overall mean (28.8932). A missingness indicator, or
   a model that handles missing values, would keep that information.
   Kept unchanged for fidelity to the source.
8. **Alphabetical label encoding.** The 5 categorical columns are
   encoded as integers in alphabetical order (Section 2). That invents
   an ordering that tree models tolerate but linear models misread.
   Kept unchanged for fidelity to the source.
9. **No scaling, no threshold tuning, no calibration.** The 0.5 decision
   threshold was not tuned; with a lower threshold the tuned XGBoost
   would find more strokes at the cost of false alarms. The ROC-AUC of
   0.7946 says the ranking carries some signal that the 0.5 threshold
   wastes.
10. **Not a medical device.** This is a learning / portfolio notebook. It
    must not be used to diagnose stroke risk or to make treatment
    decisions.

---

## 9. How to run

```bash
# 1. Go to this folder
cd 11-stroke-xgboost-97

# 2. Use the project Python environment (sklearn, pandas, matplotlib, seaborn, xgboost, imbalanced-learn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  stroke-xgboost-97.ipynb \
  --output stroke-xgboost-97.ipynb \
  --ExecutePreprocessor.timeout=7200
```

The notebook reads `data/healthcare-dataset-stroke-data.csv`. Running it
regenerates all files under `outputs/figures/` and `outputs/tables/`.
Runtime is about 10 minutes on a quiet machine and up to about 40 minutes
on a loaded one — the 9-model × 10-fold CV loop and the GridSearchCV cell
(notably the Random Forest grid: 6 combinations × 10 folds × 100–200
trees) are the slow parts, so keep the per-cell timeout at 7200 seconds.
An earlier run under heavy load hit a 3,600-second per-cell timeout in
the GridSearchCV cell, and one run was killed by a VM restart; the final
run completed end-to-end in about 40 minutes with 0 errors.

---

## 10. License / attribution

- **Source notebook** (AHMET BAŞ / ahmtcnbs, Kaggle, published
  2021-05-13): Apache License 2.0 (Kaggle default for notebooks).
  Source: https://www.kaggle.com/code/ahmtcnbs/stroke-prediction-xgboost-97
- **Dataset:** Healthcare Dataset Stroke Data, Kaggle dataset
  `stroke-prediction-dataset` (fedesoriano).
- **This reproduction, EDA, validation and report:** new work for the
  GitHub 200-notebooks project, released under the same Apache 2.0 terms
  as the source. If you reuse this notebook, please credit the original
  Kaggle author (AHMET BAŞ) and link the source notebook above.
