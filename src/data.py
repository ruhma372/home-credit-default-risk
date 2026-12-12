"""Data loading and the ONE leak-free split used by every notebook."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SEED = 42
EXPECTED_SHAPES = {"application_train": (307511, 122), "application_test": (48744, 121)}


def load_raw():
    """Load train/test CSVs and verify shapes against the project brief."""
    train = pd.read_csv(DATA_DIR / "application_train.csv")
    test = pd.read_csv(DATA_DIR / "application_test.csv")
    assert train.shape == EXPECTED_SHAPES["application_train"], train.shape
    assert test.shape == EXPECTED_SHAPES["application_test"], test.shape
    return train, test


def make_splits(df, seed=SEED):
    """Stratified 60/20/20 train/val/test split. Call this BEFORE any imputer,
    scaler, encoder or resampler is fitted. Same seed => same split everywhere."""
    X = df.drop(columns="TARGET").set_index("SK_ID_CURR")
    y = df.set_index("SK_ID_CURR")["TARGET"]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)  # 0.25*0.8 = 0.20
    return X_train, X_val, X_test, y_train, y_val, y_test
