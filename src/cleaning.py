"""Cleaning helpers. Rules are DECIDED on X_train only; row-wise flags need no fitting."""
import numpy as np
import pandas as pd

DROP_THRESHOLD = 0.60                    # drop columns with > 60% missing (see notebook 02)
KEEP_DESPITE_MISSING = ("OWN_CAR_AGE",)  # structural null (no car), kept + flagged
HOUSING_SUFFIXES = ("_AVG", "_MODE", "_MEDI")
BUREAU_COLS_PREFIX = "AMT_REQ_CREDIT_BUREAU"


def housing_columns(df):
    return [c for c in df.columns if c.endswith(HOUSING_SUFFIXES)]


def add_missing_flags(df):
    """Row-wise binary flags (no fitting => no leakage). Call BEFORE dropping columns."""
    out = df.copy()
    out["HOUSING_INFO_MISSING"] = df[housing_columns(df)].isnull().all(axis=1).astype(int)
    bureau = [c for c in df.columns if c.startswith(BUREAU_COLS_PREFIX)]
    out["BUREAU_ENQ_MISSING"] = df[bureau].isnull().all(axis=1).astype(int)
    return out


def get_cols_to_drop(X_train, thresh=DROP_THRESHOLD):
    """Columns to drop, decided from TRAIN only:
    (a) > thresh missing, except KEEP_DESPITE_MISSING;
    (b) numeric *_MODE / *_MEDI columns (near-duplicates of *_AVG)."""
    miss = X_train.isnull().mean()
    too_missing = [c for c in miss[miss > thresh].index if c not in KEEP_DESPITE_MISSING]
    redundant = [c for c in X_train.columns
                 if c.endswith(("_MODE", "_MEDI")) and pd.api.types.is_numeric_dtype(X_train[c])]
    return sorted(set(too_missing) | set(redundant))


DAYS_RENAME = {
    "DAYS_BIRTH": "AGE_YEARS",
    "DAYS_EMPLOYED": "YEARS_EMPLOYED",
    "DAYS_ID_PUBLISH": "YEARS_ID_PUBLISH",
    "DAYS_REGISTRATION": "YEARS_REGISTRATION",
    "DAYS_LAST_PHONE_CHANGE": "YEARS_LAST_PHONE_CHANGE",
}
WINSOR_COLS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]
LOG_COLS = ["AMT_INCOME_TOTAL", "AMT_CREDIT"]


def fix_anomalies(df):
    """Row-wise fixes only (nothing is learned, so safe on train/val/test)."""
    df = df.copy()

    # 1) DAYS_EMPLOYED sentinel -> flag + NaN
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)

    # 2) negative days -> positive years (NaN stays NaN)
    for old, new in DAYS_RENAME.items():
        if old in df.columns:
            df[new] = -df[old] / 365.25
            df = df.drop(columns=old)

    # 3) placeholder categories -> NaN (pipeline baad mein 'Missing' bana dega)
    for col in ["CODE_GENDER", "ORGANIZATION_TYPE"]:
        if col in df.columns:
            df[col] = df[col].replace("XNA", np.nan)
    if "NAME_FAMILY_STATUS" in df.columns:
        df["NAME_FAMILY_STATUS"] = df["NAME_FAMILY_STATUS"].replace("Unknown", np.nan)
    return df


def fit_winsor_limits(X_train, cols=WINSOR_COLS, lower=0.01, upper=0.99):
    """Percentile limits, sirf X_train se."""
    return {c: (X_train[c].quantile(lower), X_train[c].quantile(upper))
            for c in cols if c in X_train.columns}


def apply_winsor(df, limits):
    df = df.copy()
    for c, (lo, hi) in limits.items():
        df[c] = df[c].clip(lo, hi)
    return df


def add_log_features(df, cols=LOG_COLS):
    df = df.copy()
    for c in cols:
        df[c + "_LOG"] = np.log1p(df[c])
    return df