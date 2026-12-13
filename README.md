# Predicting Heart Attacks from Survey Data (BRFSS 2015)

Binary classification of coronary heart disease / heart attack (MICHD) from 321
self-reported survey variables of 300,000 people. Course project for
*Machine Learning for Life Sciences* (Fall 2026), by Sina Abyar.

All models (naive Bayes, logistic regression, a small neural network) are
implemented from scratch with NumPy. pandas is used for data preparation only.

## Results

Metric: F1 of the positive class (8.8% of the people are positive), with the
decision threshold tuned on out-of-fold predictions.

| Model | Val. F1 | Val. ROC-AUC | CV F1 | CV ROC-AUC | CV PR-AUC |
|---|---|---|---|---|---|
| Gaussian naive Bayes | 0.335 | 0.807 | - | - | - |
| Logistic regression (L2, Adam) | 0.425 | 0.857 | 0.428 | 0.861 | 0.388 |
| Neural network (final) | 0.432 | 0.861 | **0.429** | **0.861** | **0.389** |

Validation = stratified 80/20 split. CV = 5-fold stratified cross-validation on
all 300,000 rows (out-of-fold predictions). Final threshold 0.204, precision
0.353, recall 0.547. Differences between the models are small compared with the
expected noise of F1 on a test set of 28k rows (about +/-0.007).

## Pipeline

```
x_train.csv (300000 x 321)
  1. audit: drop IDs, survey weights, one leaking question         -> 287 columns
  2. stratified 80/20 split (seed 42); all statistics fit on train only
  3. decode BRFSS special codes, unit conversions, skip patterns
  4. feature analysis and selection                                -> 97 columns
  5. encoding (ordinal / binary / one-hot), imputation, scaling    -> 240 columns
  6. feature engineering (22 new, then pruned)                     -> 228 columns
  7. model comparison on the validation split
  8. 5-fold CV, out-of-fold threshold, test prediction (mean of 5 fold models)
  -> predictions/submission.csv  (Id, Prediction in {-1, +1})
```

The notebook is split into one section per step and prints the main
intermediate results (shapes, selected features, metrics).

## Repository structure

```
.
├── Project1.ipynb        full pipeline, runs top to bottom
├── requirements.txt
├── data/
│   └── dataset.zip       x_train.csv, y_train.csv, x_test.csv (zipped)
└── predictions/
    └── submission.csv    written by the notebook
```

## Getting started

Requires Python 3.11 or newer and roughly 3 GB of free memory.

```bash
git clone https://github.com/<your-username>/brfss-coronary-heart-disease-prediction.git
cd brfss-coronary-heart-disease-prediction

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

unzip data/dataset.zip -d data/    # Windows: Expand-Archive data/dataset.zip -DestinationPath data/
jupyter nbconvert --to notebook --execute --inplace Project1.ipynb
```

Or open `Project1.ipynb` in Jupyter and use *Restart Kernel and Run All*. A full
run takes roughly 10 to 15 minutes on a laptop CPU.

## Reproducibility

- All random choices use fixed seeds (`SEED = 42`, fold seeds derived from it).
- Paths are relative to the repository root.
- Floating-point reductions can differ slightly between machines. We saw
  differences in the third or fourth decimal (for example CV F1 0.4291 vs
  0.4288) and a slightly different threshold, so exact digits may vary.

## Notes and limitations

- The threshold and the ensemble weight are tuned on the same out-of-fold
  predictions, so the cross-validated F1 is slightly optimistic.
- Preprocessing is fitted on the 80% training split and reused in
  cross-validation (a small leak).
- Optional survey modules with more than 60% missing values were dropped. One of
  them (daily aspirin use) is strongly associated with the label but is answered
  by about 4% of people and likely reflects existing heart disease.
- Tree-based models were not tried.

## Data and licence

The dataset comes from the course (a version of the 2015 BRFSS survey) and is
included as `data/dataset.zip`. After unzipping, `data/` must contain
`x_train.csv` (300,000 rows, 321 variables, first column `Id`), `y_train.csv`
(labels in {-1, +1}) and `x_test.csv` (28,135 rows). Variable definitions are in
the [BRFSS 2015 codebook](https://www.cdc.gov/brfss/annual_data/annual_2015.html).

Code is released under the MIT licence (see `LICENSE`); the licence does not
cover the data.

## Author

Sina Abyar

## Acknowledgements

Dataset: CDC Behavioral Risk Factor Surveillance System 2015, provided through
the course.
