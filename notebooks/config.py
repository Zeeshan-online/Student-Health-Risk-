"""
config.py
This file has NO code that runs by itself.
It only stores values that OTHER files need to use.
Every notebook will do: import config
Then use things like: config.TARGET_COL
"""
from pathlib import Path

# find this file's own folder, no matter where Jupyter was opened from
NOTEBOOKS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = NOTEBOOKS_DIR.parent

# folder paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# make sure these folders exist (creates them if missing)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# file paths - raw data (input)
RAW_TRAIN_PATH = RAW_DIR / "train.csv"
RAW_TEST_PATH = RAW_DIR / "test.csv"

# file paths - after preprocessing (step 2 saves here, step 3 loads here)
PROCESSED_TRAIN_PATH = PROCESSED_DIR / "train_processed.parquet"
PROCESSED_TEST_PATH = PROCESSED_DIR / "test_processed.parquet"

# file paths - after feature engineering (step 3 saves here, step 4 loads here)
FEATURED_TRAIN_PATH = PROCESSED_DIR / "train_featured.parquet"
FEATURED_TEST_PATH = PROCESSED_DIR / "test_featured.parquet"

# file path - final answer file (step 4 saves here)
SUBMISSION_PATH = OUTPUTS_DIR / "submission.csv"

# column names
TARGET_COL = "health_condition"
ID_COL = "id"

# columns with a natural order: low < medium < high
ORDINAL_MAPS = {
    "stress_level": {"low": 0, "medium": 1, "high": 2},
    "sleep_quality": {"poor": 0, "average": 1, "good": 2},
    "physical_activity_level": {"sedentary": 0, "moderate": 1, "active": 2},
    "smoking_alcohol": {"no": 0, "occasional": 1, "yes": 2},
}

# columns with no order
NOMINAL_COLS = ["diet_type", "gender"]

# target labels -> numbers
TARGET_MAP = {"fit": 0, "at-risk": 1, "unhealthy": 2}
TARGET_MAP_INV = {0: "fit", 1: "at-risk", 2: "unhealthy"}

SEED = 42
N_FOLDS = 5