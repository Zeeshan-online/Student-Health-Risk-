# Predicting Student Health Risk

A machine learning pipeline for the Kaggle competition **"Predicting Student Health Risk"** — a 3-class classification problem predicting student health status (`fit`, `at-risk`, `unhealthy`) from lifestyle and biometric data.

## Problem Overview

- **Task**: Multiclass classification (3 classes)
- **Rows**: 690,088 train / 295,753 test
- **Target distribution**: `at-risk` 85.9% | `unhealthy` 8.4% | `fit` 5.8% (heavily imbalanced)
- **Missingness**: Confirmed MCAR (Missing Completely At Random) — missing rate is consistent across target classes and between train/test, so no imputation is used; missing values are left as native `NaN` for the model to handle.
- **Outliers**: All numeric columns fall within physiologically plausible ranges — no capping or removal applied.

## Folder Structure

```
project/
├── data/
│   ├── raw/
│   │   ├── train.csv
│   │   └── test.csv
│   └── processed/              # generated automatically, not committed to git
│       ├── train_processed.parquet
│       ├── test_processed.parquet
│       ├── train_featured.parquet
│       └── test_featured.parquet
│
├── notebooks/
│   ├── config.py                     # shared settings used by every notebook
│   ├── 01_eda.ipynb                  # look at the data (shape, target balance, missingness, ranges)
│   ├── 02_preprocessing.ipynb         # clean + encode data, saves to data/processed/
│   ├── 03_feature_engineering.ipynb  # builds new columns, saves again
│   └── 04_train_model.ipynb          # trains LightGBM, saves submission.csv
│
├── kaggle_full_pipeline.ipynb   # single merged notebook version for uploading to Kaggle directly
│
└── outputs/
    └── submission.csv          # final prediction file
```

## How to Run Locally

1. Place `train.csv` and `test.csv` inside `data/raw/`.
2. Open notebooks in order and run each one fully (Restart Kernel + Run All):
   - `01_eda.ipynb`
   - `02_preprocessing.ipynb`
   - `03_feature_engineering.ipynb`
   - `04_train_model.ipynb`
3. Each notebook automatically loads what the previous one saved via `config.py` — no manual path editing required, as long as `config.py` stays inside `notebooks/`.
4. Final predictions are saved to `outputs/submission.csv`.

## How to Run on Kaggle

1. Upload `kaggle_full_pipeline.ipynb` via **File → Import Notebook** in a new Kaggle Notebook attached to the competition.
2. Attach the competition dataset (**Add Input**).
3. Confirm the input folder name with `os.listdir("/kaggle/input")` and update `TRAIN_PATH`/`TEST_PATH` at the top of the notebook if needed.
4. **Run All**, then **Save & Run All (Commit)**, then submit `submission.csv` from the Output tab.

## Feature Handling Summary

| Column type | Columns | Treatment |
|---|---|---|
| ID | `id` | Dropped — unique row index, no signal |
| Numeric | `sleep_duration`, `heart_rate`, `bmi`, `calorie_expenditure`, `step_count`, `exercise_duration`, `water_intake` | Left as float with native `NaN`, no scaling/imputation needed for tree models |
| Ordinal categorical | `stress_level`, `sleep_quality`, `physical_activity_level`, `smoking_alcohol` | Manually mapped to integers (0/1/2) to preserve natural order |
| Nominal categorical | `diet_type`, `gender` | Native `category` dtype for LightGBM |
| Target | `health_condition` | Mapped to fixed integers: `fit=0`, `at-risk=1`, `unhealthy=2` |

## Engineered Features

- `lifestyle_risk_score` — combined score from the 4 ordinal lifestyle columns
- `calories_per_step` — calorie efficiency per step
- `steps_per_exercise_min` — activity intensity
- `water_per_bmi` — hydration adjusted for body size

## Model

- **Algorithm**: LightGBM (`objective: multiclass`)
- **Validation**: Stratified 5-fold cross-validation (preserves class ratio in every fold)
- **Class imbalance handling**: `compute_class_weight(class_weight="balanced")` applied as per-sample weights
- **Metric tracked**: Macro F1 (treats all 3 classes equally, important given the imbalance)
- **Early stopping**: 50 rounds on validation log loss

## Results

| Fold | Macro F1 |
|---|---|
| Fill in from your `04_train_model.ipynb` output run |

Average CV Macro F1: _fill in after running on full dataset_

## Notes / Next Steps

- Feature importance not yet reviewed — worth checking whether engineered features actually help before adding more.
- CatBoost not yet added as a second model for ensembling.
- Consider trying `is_unbalance=True` as an alternative to manual class weights for comparison.