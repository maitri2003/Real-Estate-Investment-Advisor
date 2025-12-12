#!/usr/bin/env python3
"""
mlflow_hyperparam_tune.py

Perform RandomizedSearchCV hyperparameter tuning for classification & regression,
log all trials and the best model to MLflow, and save artifacts locally.

Run:
    python mlflow_hyperparam_tune.py
"""

import os
import logging
import warnings
from typing import Dict, Any

import numpy as np
import pandas as pd
import joblib
import mlflow

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, KFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import make_scorer, roc_auc_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# optional XGBoost
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Paths (same conventions as earlier scripts)
CLEANED_DATA = "../data/processed/cleaned_housing_data.csv"
ARTIFACTS_DIR = "../artifacts"
CLASS_OUT = "../models/classification"
REG_OUT = "../models/regression"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(CLASS_OUT, exist_ok=True)
os.makedirs(REG_OUT, exist_ok=True)

# Tuning settings
N_ITER = 20            # number of random search trials (increase if you have time)
CV_SPLITS = 5
RANDOM_STATE = 42

# MLflow
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI")
if MLFLOW_TRACKING_URI:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
logger.info("MLflow tracking URI: %s", mlflow.get_tracking_uri())


def load_data(path=CLEANED_DATA):
    df = pd.read_csv(path)
    return df


def prepare_X_y_for_cls_reg(df):
    # Build a simple numeric matrix similar to prior scripts; drop obvious text
    drop_cols = ["ID", "Listing_ID", "Amenities", "Description", "Image_URL"]
    df = df.copy()
    for c in drop_cols:
        if c in df.columns:
            df = df.drop(columns=[c])

    # Ensure targets exist
    if "Good_Investment" not in df.columns:
        df["Good_Investment"] = 0
    if "Future_Price_5Y" not in df.columns and "Price_per_Sqft" in df.columns:
        df["Future_Price_5Y"] = df["Price_per_Sqft"].astype(float) * ((1 + 0.08) ** 5)
    elif "Future_Price_5Y" not in df.columns:
        df["Future_Price_5Y"] = 0.0

    # Minimal one-hot encoding for low-cardinality object cols
    obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for c in obj_cols:
        if df[c].nunique(dropna=True) <= 40:
            df = pd.get_dummies(df, columns=[c], prefix=[c], drop_first=True)
        else:
            df = df.drop(columns=[c])

    X_base = df.select_dtypes(include=[np.number]).drop(columns=["Good_Investment", "Future_Price_5Y"], errors="ignore")
    X_base = X_base.fillna(X_base.median()).fillna(0.0)

    y_cls = df["Good_Investment"].astype(int)
    y_reg = df["Future_Price_5Y"].astype(float)
    return X_base, y_cls, y_reg


def run_random_search_clf(X, y):
    """
    RandomizedSearchCV for classifier (RandomForest, optionally XGBoost)
    - Logs each fitted best_estimator_ to MLflow as a run.
    - Also saves trial CV results CSV locally.
    """
    mlflow.set_experiment("hyperparam_tuning_classification")
    skf = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    # Pipeline: scaler + classifier
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(random_state=RANDOM_STATE))])

    param_dist = {
        "clf__n_estimators": [100, 200, 400],
        "clf__max_depth": [None, 8, 16, 32],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", "log2", 0.5, 0.8]
    }

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_dist,
        n_iter=N_ITER,
        scoring="roc_auc",
        cv=skf,
        verbose=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        return_train_score=False
    )

    logger.info("Starting RandomizedSearchCV for classifier (n_iter=%d)", N_ITER)
    search.fit(X, y)

    # save CV results
    results_df = pd.DataFrame(search.cv_results_)
    results_csv = os.path.join(CLASS_OUT, "rf_random_search_cv_results.csv")
    results_df.to_csv(results_csv, index=False)

    # Log the best model to MLflow as a run
    best = search.best_estimator_
    best_params = search.best_params_
    best_score = search.best_score_
    logger.info("Best classifier score (roc_auc): %.6f", best_score)
    logger.info("Best params: %s", best_params)

    with mlflow.start_run(run_name="rf_random_search_best"):
        mlflow.log_params(best_params)
        mlflow.log_metric("best_cv_roc_auc", float(best_score))
        # log model artifact
        try:
            mlflow.sklearn.log_model(best, artifact_path="model")
        except Exception as e:
            logger.warning("mlflow.sklearn.log_model failed: %s", e)
        # log CV results CSV
        mlflow.log_artifact(results_csv, artifact_path="cv_results")
    # save local best model
    joblib.dump(best, os.path.join(CLASS_OUT, "rf_random_search_best.joblib"))
    logger.info("Saved best classifier locally to %s", os.path.join(CLASS_OUT, "rf_random_search_best.joblib"))
    return search


def run_random_search_reg(X, y):
    """
    RandomizedSearchCV for regressor (RandomForestRegressor).
    """
    mlflow.set_experiment("hyperparam_tuning_regression")
    kf = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    pipe = Pipeline([("scaler", StandardScaler()), ("reg", RandomForestRegressor(random_state=RANDOM_STATE))])

    param_dist = {
        "reg__n_estimators": [100, 200, 400],
        "reg__max_depth": [None, 8, 16, 32],
        "reg__min_samples_split": [2, 5, 10],
        "reg__min_samples_leaf": [1, 2, 4],
        "reg__max_features": ["sqrt", "log2", 0.5, 0.8]
    }

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_dist,
        n_iter=N_ITER,
        scoring="neg_root_mean_squared_error",  # sklearn >=1.0; if older, fallback below
        cv=kf,
        verbose=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        return_train_score=False
    )

    # compatibility: if scoring name not found for older sklearn, use 'neg_mean_squared_error' and take sqrt later
    try:
        search.fit(X, y)
    except Exception as e:
        logger.warning("Scoring neg_root_mean_squared_error failed — retrying with neg_mean_squared_error. Error: %s", e)
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=N_ITER,
            scoring="neg_mean_squared_error",
            cv=kf,
            verbose=1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            return_train_score=False
        )
        search.fit(X, y)

    # save CV results
    results_df = pd.DataFrame(search.cv_results_)
    results_csv = os.path.join(REG_OUT, "rf_random_search_cv_results.csv")
    results_df.to_csv(results_csv, index=False)

    best = search.best_estimator_
    best_params = search.best_params_
    best_score = search.best_score_
    logger.info("Best regressor score (scoring used): %s", best_score)
    logger.info("Best params: %s", best_params)

    with mlflow.start_run(run_name="rf_random_search_best_reg"):
        mlflow.log_params(best_params)
        mlflow.log_metric("best_cv_score", float(best_score))
        try:
            mlflow.sklearn.log_model(best, artifact_path="model")
        except Exception as e:
            logger.warning("mlflow.sklearn.log_model failed: %s", e)
        mlflow.log_artifact(results_csv, artifact_path="cv_results")

    joblib.dump(best, os.path.join(REG_OUT, "rf_random_search_best.joblib"))
    logger.info("Saved best regressor locally to %s", os.path.join(REG_OUT, "rf_random_search_best.joblib"))
    return search


def main():
    logger.info("Loading data...")
    df = load_data(CLEANED_DATA)
    X, y_cls, y_reg = prepare_X_y_for_cls_reg(df)

    # optional subsample for speed if needed (uncomment)
    # X, _, y_cls, _ = train_test_split(X, y_cls, test_size=0.2, random_state=RANDOM_STATE, stratify=y_cls)

    logger.info("Running RandomizedSearchCV for classifier...")
    clf_search = run_random_search_clf(X, y_cls)

    logger.info("Running RandomizedSearchCV for regressor...")
    reg_search = run_random_search_reg(X, y_reg)

    logger.info("Hyperparameter tuning complete. Best classifier params: %s", clf_search.best_params_)
    logger.info("Best regressor params: %s", reg_search.best_params_)


if __name__ == "__main__":
    main()
