#!/usr/bin/env python3
"""
preprocess.py (AUTO-PATH VERSION)

You can now run:
    python preprocess.py

The script will automatically:
- Read raw data from: data/raw/india_housing_prices.csv
- Save cleaned data to: data/processed/cleaned_housing_data.csv
- Save scaler + mappings inside artifacts/
"""

import os
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------
# FIXED FILE PATHS (Modify if your paths differ)
# ---------------------------------------------
RAW_DATA_PATH = "../data/raw/india_housing_prices.csv"
OUTPUT_CLEAN_PATH = "../data/processed/cleaned_housing_data.csv"
ARTIFACTS_DIR = "artifacts"
SCALER_PATH = os.path.join(ARTIFACTS_DIR, "scaler.joblib")
LOCALITY_MAPPING_PATH = os.path.join(ARTIFACTS_DIR, "locality_target_encoding.joblib")
PREVIEW_PATH = os.path.join(ARTIFACTS_DIR, "preview_50.csv")

CURRENT_YEAR = 2025
ANNUAL_GROWTH_RATE = 0.08         # 8% growth rate
MIN_5Y_APPRECIATION = 0.30        # 30% expected growth for good investment


# --------------------------
# Load Raw Dataset
# --------------------------
def load_data():
    logger.info(f"Loading data from {RAW_DATA_PATH}")
    df = pd.read_csv(RAW_DATA_PATH)
    return df


# --------------------------
# Missing Values + Duplicates
# --------------------------
def clean_data(df):
    df = df.drop_duplicates()

    # Fill numerical values
    for col in df.select_dtypes(include=['int64', 'float64']).columns:
        df[col] = df[col].fillna(df[col].median())

    # Fill categorical values
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    return df


# --------------------------
# Feature Engineering
# --------------------------
def feature_engineering(df):
    """
    Robust feature engineering:
      - coerce numeric-ish columns to numeric (safe)
      - compute Price_per_Sqft, Age_of_Property
      - compute Amenity_Count, normalized scores
    """

    # Helper: coerce a column to numeric, stripping commas and common unit text first
    def coerce_numeric(col_series, col_name=None, fillna=0.0):
        # remove commas, spaces, and common suffixes like 'km', 'm', 'yrs' (basic)
        cleaned = col_series.astype(str).str.replace(",", "", regex=False).str.strip()
        # remove trailing non-digit characters (like ' km', ' yrs') - keep decimal digits and minus
        cleaned = cleaned.str.replace(r"[^\d\.\-]", "", regex=True)
        numeric = pd.to_numeric(cleaned, errors="coerce")
        n_non_numeric = numeric.isna().sum() - col_series.isna().sum()
        if col_name:
            logger.info("Coerced %s → numeric. Non-numeric or invalid entries coerced to NaN: %d", col_name, int(n_non_numeric))
        return numeric.fillna(fillna)

    # Ensure basic columns exist; create safe defaults if missing
    if "Price_in_Lakhs" not in df.columns:
        logger.warning("Price_in_Lakhs not found — creating zeros")
        df["Price_in_Lakhs"] = 0.0
    if "Size_in_SqFt" not in df.columns:
        logger.warning("Size_in_SqFt not found — creating ones")
        df["Size_in_SqFt"] = 1.0

    # Coerce numeric-ish columns we will use
    df["Price_in_Lakhs"] = coerce_numeric(df["Price_in_Lakhs"], "Price_in_Lakhs", fillna=0.0)
    df["Size_in_SqFt"] = coerce_numeric(df["Size_in_SqFt"], "Size_in_SqFt", fillna=1.0)

    # Price per SqFt (rupees)
    # avoid division by zero by replacing zeros in Size_in_SqFt with 1
    df.loc[df["Size_in_SqFt"] == 0, "Size_in_SqFt"] = 1.0
    df["Price_per_Sqft"] = (df["Price_in_Lakhs"] * 100000.0) / df["Size_in_SqFt"]

    # Year_Built -> Age_of_Property
    if "Year_Built" in df.columns:
        df["Year_Built"] = coerce_numeric(df["Year_Built"], "Year_Built", fillna=CURRENT_YEAR)
        df["Age_of_Property"] = CURRENT_YEAR - df["Year_Built"].astype(int)
        # fix unrealistic ages
        median_age = int(df["Age_of_Property"].median(skipna=True))
        df.loc[df["Age_of_Property"] < 0, "Age_of_Property"] = median_age
    else:
        df["Age_of_Property"] = np.nan

    # Nearby_Schools / Nearby_Hospitals / Public_Transport_Accessibility may be strings -> coerce
    if "Nearby_Schools" in df.columns:
        df["Nearby_Schools"] = coerce_numeric(df["Nearby_Schools"], "Nearby_Schools", fillna=0.0)
        df["School_Density_Score"] = df["Nearby_Schools"] / (df["Nearby_Schools"].max() if df["Nearby_Schools"].max() > 0 else 1)
    else:
        df["School_Density_Score"] = 0.0

    if "Nearby_Hospitals" in df.columns:
        df["Nearby_Hospitals"] = coerce_numeric(df["Nearby_Hospitals"], "Nearby_Hospitals", fillna=0.0)
        df["Hospital_Access_Score"] = df["Nearby_Hospitals"] / (df["Nearby_Hospitals"].max() if df["Nearby_Hospitals"].max() > 0 else 1)
    else:
        df["Hospital_Access_Score"] = 0.0

    # Public_Transport_Accessibility might be 'High', 'Medium', 'Low' or numeric; try to map common strings
    if "Public_Transport_Accessibility" in df.columns:
        # simple mapping for common text labels — adjust if your dataset uses different labels
        mapping = {
            "excellent": 10, "very good": 9, "good": 7, "average": 5, "poor": 2,
            "high": 8, "medium": 5, "low": 2, "yes": 8, "no": 0
        }
        # lowercase copy for mapping
        pta = df["Public_Transport_Accessibility"].astype(str).str.strip().str.lower()
        # where the value matches a mapping, use it; otherwise try numeric coercion
        mapped = pta.map(mapping)
        coerced = coerce_numeric(df["Public_Transport_Accessibility"], "Public_Transport_Accessibility", fillna=np.nan)
        # choose mapped if notna else coerced; final fillna 0
        final_pta = mapped.where(mapped.notna(), coerced).fillna(0.0)
        # normalize to 0-1 assuming scale 0-10
        df["Transport_Score"] = final_pta / 10.0
        # store coerced numeric back in column if you want
        df["Public_Transport_Accessibility_numeric"] = final_pta
    else:
        df["Transport_Score"] = 0.0

    # Amenity_Count from 'Amenities' text column (safe)
    if "Amenities" in df.columns:
        df["Amenity_Count"] = df["Amenities"].fillna("").astype(str).apply(
            lambda x: 0 if x.strip() == "" else len([a for a in x.split(",") if a.strip() != ""])
        )
    else:
        df["Amenity_Count"] = 0

    return df

# --------------------------
# Target Encoding for Locality
# --------------------------
def apply_target_encoding(df):

    os.makedirs(os.path.dirname(LOCALITY_MAPPING_PATH), exist_ok=True)
    

    locality_mean = df.groupby("Locality")["Price_per_Sqft"].mean().to_dict()
    df["Locality_encoded"] = df["Locality"].map(locality_mean)

    # Save mapping
    joblib.dump(locality_mean, LOCALITY_MAPPING_PATH)

    return df


# --------------------------
# Good Investment Label
# --------------------------
def create_good_investment(df):
    df["Expected_5Y"] = df["Price_per_Sqft"] * ((1 + ANNUAL_GROWTH_RATE) ** 5)
    df["Appreciation_Rate"] = (df["Expected_5Y"] - df["Price_per_Sqft"]) / df["Price_per_Sqft"]

    amenity_median = df["Amenity_Count"].median()

    df["Good_Investment"] = (
        (df["Price_per_Sqft"] < df["Locality_encoded"]) &
        (df["Appreciation_Rate"] > MIN_5Y_APPRECIATION) &
        (df["Age_of_Property"] < 15) &
        (df["Amenity_Count"] >= amenity_median)
    ).astype(int)

    return df


# --------------------------
# One-Hot Encoding
# --------------------------
def encode_categories(df):
    one_hot_cols = ["Property_Type", "Furnished_Status", "Owner_Type", "Availability_Status"]

    df = pd.get_dummies(df, columns=one_hot_cols, drop_first=True)

    return df


# --------------------------
# Scale Numerical Columns
# --------------------------
def scale_numerical(df):
    num_cols = [
        "Price_in_Lakhs", "Size_in_SqFt", "Price_per_Sqft", "Age_of_Property",
        "School_Density_Score", "Hospital_Access_Score", "Transport_Score",
        "Amenity_Count"
    ]

    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    joblib.dump(scaler, SCALER_PATH)

    return df


# --------------------------
# Save Outputs
# --------------------------
def save_outputs(df):
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)

    df.to_csv(OUTPUT_CLEAN_PATH, index=False)
    df.head(50).to_csv(PREVIEW_PATH, index=False)

    logger.info(f"Saved cleaned dataset → {OUTPUT_CLEAN_PATH}")
    logger.info(f"Saved preview → {PREVIEW_PATH}")


# --------------------------
# MAIN PIPELINE
# --------------------------
def main():
    df = load_data()
    df = clean_data(df)
    df = feature_engineering(df)
    df = apply_target_encoding(df)
    df = create_good_investment(df)
    df = encode_categories(df)
    df = scale_numerical(df)
    save_outputs(df)

    logger.info("Preprocessing complete!")


if __name__ == "__main__":
    main()
