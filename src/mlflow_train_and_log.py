#!/usr/bin/env python3
"""
mlflow_train_and_log.py (fixed - uses global mlflow inside functions)

Train classifiers and regressors, log runs/artifacts/metrics to MLflow, and attempt to register models.

Usage:
    python mlflow_train_and_log.py
"""

import os
import logging
import warnings
from typing import Dict, List, Any

import pandas as pd
import numpy as np
import joblib
import mlflow
from mlflow.tracking import MlflowClient

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# Optional XGBoost
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGBOOST = True
except Exception:
    XGBClassifier = None
    XGBRegressor = None
    HAS_XGBOOST = False

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ----------------------------
# Paths / settings
# ----------------------------
CLEANED_DATA_PATH = "../data/processed/cleaned_housing_data.csv"
ARTIFACTS_DIR = "../artifacts"
CLASS_OUT = "../models/classification"
REG_OUT = "../models/regression"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(CLASS_OUT, exist_ok=True)
os.makedirs(REG_OUT, exist_ok=True)

GROWTH_RATE = 0.08
MAX_OHE_CARDINALITY = 50

# configure mlflow tracking URI if provided in environment; otherwise use default
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI")
if MLFLOW_TRACKING_URI:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
logger.info("MLflow tracking URI: %s", mlflow.get_tracking_uri())


# ----------------------------
# Utilities
# ----------------------------
def load_cleaned_data(path: str = CLEANED_DATA_PATH) -> pd.DataFrame:
    logger.info("Loading cleaned dataset from: %s", path)
    df = pd.read_csv(path)
    logger.info("Loaded %d rows, %d columns", df.shape[0], df.shape[1])
    return df


def ensure_targets(df: pd.DataFrame, growth_rate: float = GROWTH_RATE) -> pd.DataFrame:
    # Ensure Good_Investment exists
    if "Good_Investment" not in df.columns:
        logger.warning("Good_Investment not present — creating zeros.")
        df["Good_Investment"] = 0

    # Ensure Future_Price_5Y exists: compute from Price_per_Sqft if available
    if "Future_Price_5Y" not in df.columns:
        if "Price_per_Sqft" in df.columns:
            df["Future_Price_5Y"] = df["Price_per_Sqft"].astype(float) * ((1 + growth_rate) ** 5)
            logger.info("Created Future_Price_5Y from Price_per_Sqft with growth rate %.2f", growth_rate)
        else:
            df["Future_Price_5Y"] = 0.0
            logger.warning("Price_per_Sqft missing — Future_Price_5Y set to 0.")
    return df


def prepare_features(df: pd.DataFrame, exclude_cols: List[str] = None, max_ohe_card: int = MAX_OHE_CARDINALITY):
    """
    Build numeric feature matrix:
     - Drop exclude_cols if present
     - Drop text-like columns (IDs, Amenities, Description)
     - One-hot encode low-cardinality categorical columns, drop high-cardinality ones
     - Fill NaNs with medians/zeros
    Returns (X_dataframe, feature_list)
    """
    df = df.copy()
    if exclude_cols:
        df = df.drop(columns=[c for c in exclude_cols if c in df.columns], errors="ignore")

    # Drop common long-text / ids
    drop_candidates = [c for c in ["ID", "Listing_ID", "Amenities", "Description", "Image_URL"] if c in df.columns]
    if drop_candidates:
        logger.info("Dropping text/ID columns: %s", drop_candidates)
        df = df.drop(columns=drop_candidates)

    # Decide OHE vs drop for object columns
    obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    ohe_cols = []
    drop_high = []
    for c in obj_cols:
        nunique = df[c].nunique(dropna=True)
        if nunique <= max_ohe_card:
            ohe_cols.append(c)
        else:
            drop_high.append(c)
    if drop_high:
        logger.info("Dropping high-cardinality categorical columns: %s", drop_high)
        df = df.drop(columns=drop_high)

    if ohe_cols:
        logger.info("One-hot encoding columns: %s", ohe_cols)
        df = pd.get_dummies(df, columns=ohe_cols, drop_first=True)

    # Numeric matrix
    X = df.select_dtypes(include=[np.number]).copy()
    # Fill NaNs with medians then zeros
    X = X.fillna(X.median()).fillna(0.0)
    feature_list = X.columns.tolist()
    logger.info("Prepared feature matrix with %d features", len(feature_list))
    return X, feature_list


def eval_classification(y_true, y_pred, y_proba) -> Dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }
    # roc_auc: only valid if both classes present
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba)) if len(np.unique(y_true)) > 1 else float("nan")
    except Exception:
        metrics["roc_auc"] = float("nan")
    return metrics


def eval_regression(y_true, y_pred) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    return {
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred))
    }


def safe_register_model(run_id: str, model_artifact_path: str, registered_model_name: str):
    """
    Attempt to register a model under the MLflow Model Registry.
    This will not raise if registry not available; logs a warning instead.
    """
    global mlflow
    try:
        client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
        logger.info("Registering model from run %s at path %s as '%s'", run_id, model_artifact_path, registered_model_name)
        mv = mlflow.register_model(f"runs:/{run_id}/{model_artifact_path}", registered_model_name)
        logger.info("Registered model %s version %s", mv.name, mv.version)
        return mv
    except Exception as e:
        logger.warning("Could not register model (registry may be unavailable): %s", e)
        return None


# ----------------------------
# Training + MLflow logging
# ----------------------------
def train_and_log_classifiers(X: pd.DataFrame, y: pd.Series, feature_list: List[str]):
    global mlflow
    os.makedirs(CLASS_OUT, exist_ok=True)
    stratify = y if len(np.unique(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)

    # scaler
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)
    scaler_path = os.path.join(ARTIFACTS_DIR, "classifier_scaler.joblib")
    joblib.dump(scaler, scaler_path)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6, use_label_encoder=False, eval_metric="logloss", verbosity=0)

    results = []
    for name, model in models.items():
        run_name = f"classifier_{name}"
        with mlflow.start_run(run_name=run_name) as run:
            logger.info("Training %s (run id=%s)", name, run.info.run_id)
            model.fit(X_train_s, y_train)

            preds = model.predict(X_test_s)
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_test_s)[:, 1]
            elif hasattr(model, "decision_function"):
                proba = model.decision_function(X_test_s)
            else:
                proba = preds

            metrics = eval_classification(y_test, preds, proba)
            params = {"model": name, "n_features": X.shape[1], "random_state": 42}
            # log params & metrics
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

            # log artifacts: scaler, feature list, small preds CSV
            mlflow.log_artifact(scaler_path, artifact_path="scaler")
            feat_path = os.path.join(ARTIFACTS_DIR, f"{name}_features.txt")
            with open(feat_path, "w", encoding="utf-8") as f:
                f.write("\n".join(feature_list))
            mlflow.log_artifact(feat_path, artifact_path="features")

            sample_df = pd.DataFrame({"y_true": y_test, "y_pred": preds, "y_proba": proba})
            sample_path = os.path.join(ARTIFACTS_DIR, f"{name}_sample_preds.csv")
            sample_df.head(200).to_csv(sample_path, index=False)
            mlflow.log_artifact(sample_path, artifact_path="predictions")

            # log model artifact
            try:
                if HAS_XGBOOST and name == "XGBoost":
                    import mlflow.xgboost  # type: ignore
                    mlflow.xgboost.log_model(model, artifact_path="model")
                else:
                    mlflow.sklearn.log_model(model, artifact_path="model")
                logger.info("Logged model to MLflow for %s", name)
            except Exception as e:
                logger.warning("Failed to log model artifact: %s", e)

            # attempt registry (best effort)
            safe_register_model(run.info.run_id, "model", registered_model_name=f"RealEstate-{name}")

            # save local copy
            joblib.dump(model, os.path.join(CLASS_OUT, f"{name}.joblib"))

            # record results
            results.append({"model": name, **metrics, "run_id": run.info.run_id})

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(CLASS_OUT, "classification_mlflow_results.csv"), index=False)
    logger.info("Saved classification results to %s", CLASS_OUT)


def train_and_log_regressors(X: pd.DataFrame, y: pd.Series, feature_list: List[str]):
    global mlflow
    os.makedirs(REG_OUT, exist_ok=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)
    scaler_path = os.path.join(ARTIFACTS_DIR, "regressor_scaler.joblib")
    joblib.dump(scaler, scaler_path)

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=6, verbosity=0)

    results = []
    for name, model in models.items():
        run_name = f"regressor_{name}"
        with mlflow.start_run(run_name=run_name) as run:
            logger.info("Training %s (run id=%s)", name, run.info.run_id)
            model.fit(X_train_s, y_train)
            preds = model.predict(X_test_s)

            metrics = eval_regression(y_test, preds)
            params = {"model": name, "n_features": X.shape[1], "random_state": 42}
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

            # artifacts: scaler, features, sample preds
            mlflow.log_artifact(scaler_path, artifact_path="scaler")
            feat_path = os.path.join(ARTIFACTS_DIR, f"{name}_features.txt")
            with open(feat_path, "w", encoding="utf-8") as f:
                f.write("\n".join(feature_list))
            mlflow.log_artifact(feat_path, artifact_path="features")

            sample_df = pd.DataFrame({"y_true": y_test, "y_pred": preds})
            sample_path = os.path.join(ARTIFACTS_DIR, f"{name}_sample_preds.csv")
            sample_df.head(200).to_csv(sample_path, index=False)
            mlflow.log_artifact(sample_path, artifact_path="predictions")

            # log model artifact
            try:
                if HAS_XGBOOST and name == "XGBoost":
                    import mlflow.xgboost  # type: ignore
                    mlflow.xgboost.log_model(model, artifact_path="model")
                else:
                    mlflow.sklearn.log_model(model, artifact_path="model")
                logger.info("Logged model to MLflow for %s", name)
            except Exception as e:
                logger.warning("Failed to log model artifact: %s", e)

            # attempt registry (best effort)
            safe_register_model(run.info.run_id, "model", registered_model_name=f"RealEstate-{name}")

            # save local copy
            joblib.dump(model, os.path.join(REG_OUT, f"{name}.joblib"))
            results.append({"model": name, **metrics, "run_id": run.info.run_id})

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(REG_OUT, "regression_mlflow_results.csv"), index=False)
    logger.info("Saved regression results to %s", REG_OUT)


# ----------------------------
# Orchestration
# ----------------------------
def main():
    df = load_cleaned_data()
    df = ensure_targets(df)

    # Build base features excluding targets from features
    exclude_for_base = ["Good_Investment", "Future_Price_5Y"]
    X_base, base_features = prepare_features(df.drop(columns=exclude_for_base, errors="ignore"))

    # Classification: drop columns that directly leak Good_Investment
    cls_leak_cols = [c for c in ["Appreciation_Rate", "Expected_5Y_PPSQFT", "Locality_encoded", "Future_Price_5Y"] if c in X_base.columns]
    X_cls = X_base.drop(columns=cls_leak_cols, errors="ignore")
    y_cls = df["Good_Investment"].astype(int)
    logger.info("Classification X shape: %s; positive ratio: %.3f", X_cls.shape, y_cls.mean())

    # Regression: drop direct price columns used to create Future_Price_5Y
    reg_leak_cols = [c for c in ["Price_per_Sqft", "Expected_5Y_PPSQFT", "Future_Price_5Y"] if c in X_base.columns]
    X_reg = X_base.drop(columns=reg_leak_cols, errors="ignore")
    y_reg = df["Future_Price_5Y"].astype(float)
    logger.info("Regression X shape: %s", X_reg.shape)

    # Persist feature lists
    joblib.dump(X_cls.columns.tolist(), os.path.join(ARTIFACTS_DIR, "features_classification.joblib"))
    joblib.dump(X_reg.columns.tolist(), os.path.join(ARTIFACTS_DIR, "features_regression.joblib"))

    # Train & log
    train_and_log_classifiers(X_cls, y_cls, X_cls.columns.tolist())
    train_and_log_regressors(X_reg, y_reg, X_reg.columns.tolist())

    logger.info("All training & MLflow logging complete. Use `mlflow ui` to inspect runs.")


if __name__ == "__main__":
    main()
