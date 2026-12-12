"""Phase 3: domain features + the leak-free preprocessing ColumnTransformer.

* add_engineered_features() is ROW-WISE (no learned statistics) -> safe on train/val/test.
* build_preprocessor() returns an UNFITTED ColumnTransformer. It must be fitted on the
  training data only (inside a Pipeline / CV fold). Every learned quantity (clip limits,
  medians, scales, target encodings, one-hot categories) is learned there.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, OneToOneFeatureMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, TargetEncoder

REDUNDANT_COLS = ["FLAG_EMP_PHONE", "OBS_60_CNT_SOCIAL_CIRCLE"]   # exact duplicates (notebook 04)
HIGH_CARD_THRESHOLD = 15            # categoricals with more levels get target encoding
# structural NaNs already described by an existing flag -> no extra missing-indicator column
COVERED_BY_FLAG = ["YEARS_EMPLOYED", "EMPLOYED_TO_AGE_RATIO", "OWN_CAR_AGE"]


def _safe_div(a, b):
    out = a / b.where(b != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def add_engineered_features(df):
    """Create the domain features and drop exact-duplicate columns (row-wise, leak-safe)."""
    out = df.copy()
    ext = out[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    out["CREDIT_INCOME_RATIO"] = _safe_div(out["AMT_CREDIT"], out["AMT_INCOME_TOTAL"])
    out["ANNUITY_INCOME_RATIO"] = _safe_div(out["AMT_ANNUITY"], out["AMT_INCOME_TOTAL"])
    out["CREDIT_TERM"] = _safe_div(out["AMT_CREDIT"], out["AMT_ANNUITY"])
    out["CREDIT_GOODS_RATIO"] = _safe_div(out["AMT_CREDIT"], out["AMT_GOODS_PRICE"])
    out["INCOME_PER_PERSON"] = _safe_div(out["AMT_INCOME_TOTAL"], out["CNT_FAM_MEMBERS"])
    out["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    out["EXT_SOURCE_MIN"] = ext.min(axis=1)
    out["EXT_SOURCE_PROD"] = out["EXT_SOURCE_2"] * out["EXT_SOURCE_3"]   # the 3-way product is 64% missing
    out["EMPLOYED_TO_AGE_RATIO"] = _safe_div(out["YEARS_EMPLOYED"], out["AGE_YEARS"])
    docs = [c for c in out.columns if c.startswith("FLAG_DOCUMENT_")]
    out["DOCUMENT_COUNT"] = out[docs].sum(axis=1)
    return out.drop(columns=[c for c in REDUNDANT_COLS if c in out.columns])


class Winsorizer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Clip every column to [lower, upper] quantiles LEARNED ON THE TRAINING DATA."""
    def __init__(self, lower=0.001, upper=0.999):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        A = np.asarray(X, dtype=float)
        self.n_features_in_ = A.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.lo_ = np.nanquantile(A, self.lower, axis=0)
        self.hi_ = np.nanquantile(A, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def get_column_groups(X):
    """Split columns into groups using the TRAINING frame (names/dtypes/cardinality only)."""
    cat = X.select_dtypes(exclude="number").columns.tolist()
    num = X.select_dtypes(include="number").columns.tolist()
    binary = [c for c in num if X[c].nunique(dropna=True) <= 2]
    cont = [c for c in num if c not in binary]
    high = [c for c in cat if X[c].nunique() > HIGH_CARD_THRESHOLD]
    low = [c for c in cat if c not in high]
    no_ind = [c for c in cont if c.endswith("_AVG") or c.startswith("AMT_REQ_CREDIT_BUREAU")
              or c in COVERED_BY_FLAG]
    ind = [c for c in cont if c not in no_ind]
    return dict(binary=binary, num_indicator=ind, num_no_indicator=no_ind,
                cat_low=low, cat_high=high)


def build_preprocessor(X_train, random_state=42):
    """UNFITTED ColumnTransformer; call .fit(X_train, y_train) on training data only."""
    g = get_column_groups(X_train)
    num_ind = Pipeline([("clip", Winsorizer()),
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", RobustScaler())])
    num_noind = Pipeline([("clip", Winsorizer()),
                          ("impute", SimpleImputer(strategy="median")),
                          ("scale", RobustScaler())])
    cat_low = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                        ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200,
                                              drop="if_binary", sparse_output=False))])
    cat_high = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                         ("te", TargetEncoder(target_type="binary", smooth=20,
                                              cv=StratifiedKFold(5, shuffle=True, random_state=random_state))),  # in-fold (cross-fitted)
                         ("scale", RobustScaler())])
    pre = ColumnTransformer(
        [("num_ind", num_ind, g["num_indicator"]),
         ("num_noind", num_noind, g["num_no_indicator"]),
         ("binary", "passthrough", g["binary"]),
         ("cat_low", cat_low, g["cat_low"]),
         ("cat_high", cat_high, g["cat_high"])],
        remainder="drop", verbose_feature_names_out=False)
    pre.set_output(transform="pandas")
    return pre
