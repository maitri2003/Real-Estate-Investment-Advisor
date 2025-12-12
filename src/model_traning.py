#!/usr/bin/env python3
"""
model_training.py (final, leakage-aware)

What this does:
- Loads cleaned dataset from ../data/processed/cleaned_housing_data.csv
- Ensures targets Good_Investment and Future_Price_5Y exist (creates Future_Price_5Y if missing)
- Prepares feature matrices (one for classification, one for regression) while avoiding leakage
- One-hot encodes low-cardinality categorical features; drops very high-cardinality text-like features
- Trains classification models: LogisticRegression, RandomForestClassifier, XGBoostClassifier
- Trains regression models: LinearRegression, RandomForestRegressor, XGBoostRegressor
- Evaluates requested metrics (Accuracy, Precision, Recall, ROC AUC; RMSE, MAE, R2)
- Saves models, scalers, feature lists and results CSVs

Run:
    python model_training.py
"""

import os
import logging
import warnings
from typing import List

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.preprocessing import StandardScaler

# Classification models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
# XGBoost may print warnings, suppress if needed
try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:
    XGBClassifier = None
    XGBRegressor = None

# Regression models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------
# Paths & constants
# ---------------------------
INPUT_PATH = "../data/processed/cleaned_housing_data.csv"
CLASS_OUT = "../models/classification"
REG_OUT = "../models/regression"
ARTIFACTS_DIR = "../artifacts"
GROWTH_RATE = 0.08  # used to generate Future_Price_5Y if absent
MAX_OHE_CARDINALITY = 50  # max unique values to one-hot encode

# ensure output dirs exist
os.makedirs(CLASS_OUT, exist_ok=True)
os.makedirs(REG_OUT, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


# ---------------------------
# Utilities
# ---------------------------
def load_data(path: str = INPUT_PATH) -> pd.DataFrame:
    logger.info("Loading data from %s", path)
    df = pd.read_csv(path)
    logger.info("Loaded dataset with %d rows and %d columns", df.shape[0], df.shape[1])
    return df


def ensure_targets(df: pd.DataFrame, growth_rate: float = GROWTH_RATE) -> pd.DataFrame:
    """
    Ensure Good_Investment and Future_Price_5Y exist.
    Create Future_Price_5Y via compound growth on Price_per_Sqft if missing.
    """
    if "Good_Investment" not in df.columns:
        logger.warning("Good_Investment not found — creating column with zeros.")
        df["Good_Investment"] = 0

    if "Future_Price_5Y" not in df.columns:
        if "Price_per_Sqft" in df.columns:
            logger.info("Creating Future_Price_5Y from Price_per_Sqft using %.2f annual growth", growth_rate)
            df["Future_Price_5Y"] = df["Price_per_Sqft"].astype(float) * ((1 + growth_rate) ** 5)
        else:
            logger.warning("Price_per_Sqft missing — creating Future_Price_5Y as zeros.")
            df["Future_Price_5Y"] = 0.0

    # Quick sanity checks
    pos = int(df["Good_Investment"].sum())
    logger.info("Good_Investment positives: %d out of %d", pos, df.shape[0])
    return df


def drop_text_columns(df: pd.DataFrame, candidates: List[str] = None) -> pd.DataFrame:
    """
    Drop long-text or image columns that are not suitable for modeling.
    """
    if candidates is None:
        candidates = ["Description", "Amenities", "Image_URL", "Listing_URL", "Agent_Notes"]
    to_drop = [c for c in candidates if c in df.columns]
    if to_drop:
        logger.info("Dropping text/image-like columns: %s", to_drop)
        df = df.drop(columns=to_drop)
    return df


def prepare_feature_matrix(
    df: pd.DataFrame,
    exclude_cols: List[str],
    max_ohe_cardinality: int = MAX_OHE_CARDINALITY
):
    """
    Build a numeric feature matrix:
     - drop exclude_cols (targets and leakage fields)
     - drop IDs and long text fields
     - one-hot encode categorical cols with cardinality <= max_ohe_cardinality
     - drop high-cardinality categorical columns
     - fill NaNs with median/zero
    Returns X (DataFrame) and feature list.
    """
    df = df.copy()
    # Drop explicit exclude cols
    drop_existing = [c for c in exclude_cols if c in df.columns]
    if drop_existing:
        logger.info("Excluding columns from features: %s", drop_existing)
        df = df.drop(columns=drop_existing)

    # Drop common text fields / IDs
    df = drop_text_columns(df, candidates=["ID", "Listing_ID", "Amenities", "Description", "Image_URL", "Agent_Notes"])

    # Separate columns by dtype
    object_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # For each object column decide OHE vs drop
    ohe_cols = []
    drop_high = []
    for c in object_cols:
        nunique = df[c].nunique(dropna=True)
        if nunique <= max_ohe_cardinality:
            ohe_cols.append(c)
        else:
            drop_high.append(c)

    if drop_high:
        logger.info("Dropping high-cardinality categorical columns: %s", drop_high)
        df = df.drop(columns=drop_high)

    # One-hot encode selected columns
    if ohe_cols:
        logger.info("One-hot encoding columns: %s", ohe_cols)
        df = pd.get_dummies(df, columns=ohe_cols, drop_first=True)

    # Now select numeric columns (after OHE)
    X = df.select_dtypes(include=[np.number]).copy()

    # Fill NaNs: use median then zeros
    X = X.fillna(X.median()).fillna(0.0)

    features = X.columns.tolist()
    logger.info("Prepared feature matrix with %d features", len(features))
    return X, features


# ---------------------------
# Evaluation helpers
# ---------------------------
def evaluate_classification(y_true, y_pred, y_proba):
    """
    Return dict of metrics.
    roc_auc may be NaN if only one class present in y_true.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)) if len(np.unique(y_true)) > 1 else float("nan")
    }


def evaluate_regression(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


# ---------------------------
# Training routines
# ---------------------------
def train_classifiers(X, y, feature_list):
    os.makedirs(CLASS_OUT, exist_ok=True)
    # stratify if more than one class
    stratify_arg = y if len(np.unique(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify_arg)

    # Scaling for algorithms that benefit (we'll scale for all to be consistent)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, "classifier_scaler.joblib"))
    logger.info("Saved classifier scaler to artifacts")

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
    }
    if XGBClassifier is not None:
        models["XGBoostClassifier"] = XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6, use_label_encoder=False, eval_metric="logloss", verbosity=0)

    results = []
    for name, model in models.items():
        logger.info("Training classification model: %s", name)
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)

        # get probabilities (fallback to decision_function or preds)
        if hasattr(model, "predict_proba"):
            probas = model.predict_proba(X_test_scaled)[:, 1]
        elif hasattr(model, "decision_function"):
            probas = model.decision_function(X_test_scaled)
        else:
            probas = preds

        metrics = evaluate_classification(y_test, preds, probas)
        logger.info("%s metrics: %s", name, metrics)
        results.append([name, metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["roc_auc"]])

        # save model and metadata
        joblib.dump(model, os.path.join(CLASS_OUT, f"{name}.joblib"))
        joblib.dump({"features": feature_list}, os.path.join(CLASS_OUT, f"{name}_features.joblib"))
        logger.info("Saved %s and its feature list", name)

    res_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "ROC_AUC"])
    res_df.to_csv(os.path.join(CLASS_OUT, "classification_results.csv"), index=False)
    logger.info("Saved classification results to %s", CLASS_OUT)


def train_regressors(X, y, feature_list):
    os.makedirs(REG_OUT, exist_ok=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, "regressor_scaler.joblib"))
    logger.info("Saved regressor scaler to artifacts")

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42),
    }
    if XGBRegressor is not None:
        models["XGBoostRegressor"] = XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=6, verbosity=0)

    results = []
    for name, model in models.items():
        logger.info("Training regression model: %s", name)
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        metrics = evaluate_regression(y_test, preds)
        logger.info("%s metrics: %s", name, metrics)
        results.append([name, metrics["rmse"], metrics["mae"], metrics["r2"]])

        joblib.dump(model, os.path.join(REG_OUT, f"{name}.joblib"))
        joblib.dump({"features": feature_list}, os.path.join(REG_OUT, f"{name}_features.joblib"))
        logger.info("Saved %s and its feature list", name)

    res_df = pd.DataFrame(results, columns=["Model", "RMSE", "MAE", "R2"])
    res_df.to_csv(os.path.join(REG_OUT, "regression_results.csv"), index=False)
    logger.info("Saved regression results to %s", REG_OUT)


# ---------------------------
# Orchestration
# ---------------------------
def main():
    df = load_data()
    df = ensure_targets(df, growth_rate=GROWTH_RATE)

    # Build base feature dataframe excluding only initial candidates later
    # We'll use a common prepare step, then drop rule-derived columns separately for cls/reg
    base_exclude = []  # nothing excluded yet
    feature_df, features = prepare_feature_matrix(df, exclude_cols=base_exclude, max_ohe_cardinality=MAX_OHE_CARDINALITY)

    # Save overall feature list (before leakage drops)
    joblib.dump(features, os.path.join(ARTIFACTS_DIR, "model_feature_list_all.joblib"))
    logger.info("Saved overall feature list to artifacts")

    # ---------------------------
    # Prepare Classification dataset (avoid leakage)
    # ---------------------------
    # Drop columns that were used to compute Good_Investment, if present:
    cls_leak_cols = [
        "Appreciation_Rate", "Expected_5Y_PPSQFT", "Expected_5Y_PPSQFT", "Locality_encoded", "Future_Price_5Y"
    ]
    cls_drop = [c for c in cls_leak_cols if c in feature_df.columns]
    X_cls = feature_df.drop(columns=cls_drop, errors="ignore")
    y_cls = df["Good_Investment"].astype(int)
    cls_features = X_cls.columns.tolist()
    joblib.dump(cls_features, os.path.join(ARTIFACTS_DIR, "classifier_feature_list.joblib"))
    logger.info("Prepared classification features (%d cols)", len(cls_features))

    # ---------------------------
    # Prepare Regression dataset (avoid direct price leakage)
    # ---------------------------
    reg_leak_cols = ["Price_per_Sqft", "Expected_5Y_PPSQFT", "Future_Price_5Y"]
    reg_drop = [c for c in reg_leak_cols if c in feature_df.columns]
    X_reg = feature_df.drop(columns=reg_drop, errors="ignore")
    y_reg = df["Future_Price_5Y"].astype(float)
    reg_features = X_reg.columns.tolist()
    joblib.dump(reg_features, os.path.join(ARTIFACTS_DIR, "regressor_feature_list.joblib"))
    logger.info("Prepared regression features (%d cols)", len(reg_features))

    # Basic checks
    if X_cls.shape[1] == 0:
        logger.error("No features left for classification after dropping leakage columns. Aborting classification.")
    else:
        train_classifiers(X_cls, y_cls, cls_features)

    if X_reg.shape[1] == 0:
        logger.error("No features left for regression after dropping price leakage columns. Aborting regression.")
    else:
        train_regressors(X_reg, y_reg, reg_features)

    logger.info("Model training completed. Check %s and %s for artifacts and results.", CLASS_OUT, REG_OUT)


if __name__ == "__main__":
    main()
