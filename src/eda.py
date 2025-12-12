#!/usr/bin/env python3
"""
eda.py

Exploratory Data Analysis for Real Estate Investment Advisor.

Usage:
    python eda.py --input <cleaned_csv> --out_dir <output_folder>

Example:
    python eda.py --input ../data/processed/cleaned_housing_data.csv --out_dir ../reports/eda
"""

import os
import argparse
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_df_summary(df, path):
    df.to_csv(path, index=False)
    logger.info("Saved summary CSV: %s", path)


def plot_and_save(fig, outpath):
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    logger.info("Saved plot: %s", outpath)


def load_data(path):
    logger.info("Loading data from %s", path)
    df = pd.read_csv(path)
    logger.info("Loaded %d rows, %d cols", df.shape[0], df.shape[1])
    return df


# -----------------------------
# Section 1: Price & Size Analysis
# -----------------------------
def price_distribution(df, out_dir):
    series = df["Price_in_Lakhs"].dropna()
    desc = series.describe()
    save_df_summary(pd.DataFrame(desc).T, os.path.join(out_dir, "price_distribution_summary.csv"))

    fig = plt.figure()
    plt.hist(series, bins=50)
    plt.title("Distribution of Property Prices (in Lakhs)")
    plt.xlabel("Price (Lakhs)")
    plt.ylabel("Count")
    plot_and_save(fig, os.path.join(out_dir, "price_distribution.png"))


def size_distribution(df, out_dir):
    series = df["Size_in_SqFt"].dropna()
    desc = series.describe()
    save_df_summary(pd.DataFrame(desc).T, os.path.join(out_dir, "size_distribution_summary.csv"))

    fig = plt.figure()
    plt.hist(series, bins=50)
    plt.title("Distribution of Property Sizes (SqFt)")
    plt.xlabel("Size (SqFt)")
    plt.ylabel("Count")
    plot_and_save(fig, os.path.join(out_dir, "size_distribution.png"))


def price_per_sqft_by_property_type(df, out_dir):
    if "Property_Type" in df.columns:
        grouped = df.groupby("Property_Type")["Price_per_Sqft"].describe().reset_index()
    else:
        # fallback: infer types from columns starting with 'Property_Type_'
        pt_cols = [c for c in df.columns if c.startswith("Property_Type_")]
        if pt_cols:
            melted = df.melt(value_vars=pt_cols, var_name="Property_Type", value_name="flag")
            # This fallback is basic; prefer raw column
            grouped = df.groupby(df.columns[0])["Price_per_Sqft"].describe().reset_index()
        else:
            grouped = pd.DataFrame(columns=["Property_Type", "count"])

    save_df_summary(grouped, os.path.join(out_dir, "price_per_sqft_by_property_type.csv"))

    # plot boxplot per type (only if original column exists)
    if "Property_Type" in df.columns:
        types = df["Property_Type"].unique()
        data = [df.loc[df["Property_Type"] == t, "Price_per_Sqft"].dropna() for t in types]
        fig = plt.figure(figsize=(10, 5))
        plt.boxplot(data, labels=types, vert=True, showfliers=False)
        plt.xticks(rotation=45, ha="right")
        plt.title("Price per SqFt by Property Type (boxplot)")
        plt.ylabel("Price per SqFt")
        plot_and_save(fig, os.path.join(out_dir, "price_per_sqft_by_property_type_boxplot.png"))
    else:
        logger.info("Property_Type column not found; skipped boxplot.")


def size_vs_price_scatter(df, out_dir):
    x = df["Size_in_SqFt"].astype(float).values
    y = df["Price_in_Lakhs"].astype(float).values
    fig = plt.figure()
    plt.scatter(x, y, s=8, alpha=0.6)
    plt.title("Property Size vs Price")
    plt.xlabel("Size (SqFt)")
    plt.ylabel("Price (Lakhs)")
    plot_and_save(fig, os.path.join(out_dir, "size_vs_price_scatter.png"))

    # correlation
    corr = np.corrcoef(x[~np.isnan(x) & ~np.isnan(y)], y[~np.isnan(x) & ~np.isnan(y)])[0, 1]
    pd.DataFrame({"size_price_correlation": [corr]}).to_csv(os.path.join(out_dir, "size_price_correlation.csv"), index=False)
    logger.info("Size vs Price correlation: %.4f", corr)


def detect_outliers(df, out_dir):
    # Use IQR to detect outliers for Price_per_Sqft and Size_in_SqFt
    cols = ["Price_per_Sqft", "Size_in_SqFt"]
    outlier_summary = []
    for c in cols:
        if c not in df.columns:
            continue
        series = df[c].dropna()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = series[(series < lower) | (series > upper)]
        outlier_summary.append({"feature": c, "n_outliers": int(outliers.shape[0]), "lower": float(lower), "upper": float(upper)})
        # save histogram with outliers marked
        fig = plt.figure()
        plt.hist(series, bins=50)
        plt.axvline(lower, linestyle="--")
        plt.axvline(upper, linestyle="--")
        plt.title(f"Outlier detection for {c}")
        plt.xlabel(c)
        plt.ylabel("Count")
        plot_and_save(fig, os.path.join(out_dir, f"outliers_{c}.png"))

    save_df_summary(pd.DataFrame(outlier_summary), os.path.join(out_dir, "outlier_summary.csv"))


# -----------------------------
# Section 2: Location-based Analysis
# -----------------------------
def avg_price_per_sqft_by_state(df, out_dir):
    if "State" not in df.columns:
        logger.info("No State column found; skipping avg price per sqft by state.")
        return
    grouped = df.groupby("State")["Price_per_Sqft"].mean().reset_index().rename(columns={"Price_per_Sqft": "Avg_Price_per_Sqft"})
    save_df_summary(grouped.sort_values("Avg_Price_per_Sqft", ascending=False), os.path.join(out_dir, "avg_price_per_sqft_by_state.csv"))

    fig = plt.figure(figsize=(10, 6))
    plt.bar(grouped["State"], grouped["Avg_Price_per_Sqft"])
    plt.xticks(rotation=45, ha="right")
    plt.title("Average Price per SqFt by State")
    plt.ylabel("Avg Price per SqFt")
    plot_and_save(fig, os.path.join(out_dir, "avg_price_per_sqft_by_state.png"))


def avg_property_price_by_city(df, out_dir):
    if "City" not in df.columns:
        logger.info("No City column found; skipping avg property price by city.")
        return
    grouped = df.groupby("City")["Price_in_Lakhs"].mean().reset_index().rename(columns={"Price_in_Lakhs": "Avg_Price_Lakhs"})
    save_df_summary(grouped.sort_values("Avg_Price_Lakhs", ascending=False), os.path.join(out_dir, "avg_property_price_by_city.csv"))

    # plot top 20 cities
    top = grouped.sort_values("Avg_Price_Lakhs", ascending=False).head(20)
    fig = plt.figure(figsize=(12, 6))
    plt.bar(top["City"], top["Avg_Price_Lakhs"])
    plt.xticks(rotation=45, ha="right")
    plt.title("Top 20 Cities by Avg Property Price (Lakhs)")
    plt.ylabel("Avg Price (Lakhs)")
    plot_and_save(fig, os.path.join(out_dir, "top20_cities_avg_price.png"))


def median_age_by_locality(df, out_dir):
    if "Locality" not in df.columns:
        logger.info("No Locality column; skipping median age by locality.")
        return
    grouped = df.groupby("Locality")["Age_of_Property"].median().reset_index().rename(columns={"Age_of_Property": "Median_Age"})
    save_df_summary(grouped.sort_values("Median_Age", ascending=False), os.path.join(out_dir, "median_age_by_locality.csv"))


def bhk_distribution_across_cities(df, out_dir):
    if "BHK" not in df.columns or "City" not in df.columns:
        logger.info("BHK or City column missing; skipping BHK distribution.")
        return
    pivot = df.pivot_table(index="City", columns="BHK", values="Price_in_Lakhs", aggfunc="count", fill_value=0)
    # Save top 20 city rows by total listings
    pivot["total"] = pivot.sum(axis=1)
    top_cities = pivot.sort_values("total", ascending=False).head(20).drop(columns=["total"])
    save_df_summary(top_cities.reset_index(), os.path.join(out_dir, "bhk_distribution_top20_cities.csv"))


def top5_localities_price_trends(df, out_dir):
    if "Locality" not in df.columns or "Price_in_Lakhs" not in df.columns:
        logger.info("Missing Locality or Price_in_Lakhs; skipping top5 locality trends.")
        return
    locality_avg = df.groupby("Locality")["Price_in_Lakhs"].mean().sort_values(ascending=False)
    top5 = locality_avg.head(5).index.tolist()
    # If you have a time column (e.g., Year_Listed), we could plot a trend. We'll plot boxplots of prices.
    subset = df[df["Locality"].isin(top5)]
    fig = plt.figure(figsize=(10, 6))
    boxes = [subset[subset["Locality"] == loc]["Price_in_Lakhs"].dropna() for loc in top5]
    plt.boxplot(boxes, labels=top5, showfliers=False)
    plt.xticks(rotation=45, ha="right")
    plt.title("Price distributions for Top 5 Most Expensive Localities")
    plt.ylabel("Price (Lakhs)")
    plot_and_save(fig, os.path.join(out_dir, "top5_localities_price_boxplot.png"))

    # save the top5 avg table
    save_df_summary(locality_avg.head(5).reset_index().rename(columns={"Price_in_Lakhs": "Avg_Price_Lakhs"}), os.path.join(out_dir, "top5_localities_avg_price.csv"))


# -----------------------------
# Section 3: Feature Relationships & Correlation
# -----------------------------
def numeric_correlation(df, out_dir):
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr()
    corr.to_csv(os.path.join(out_dir, "numeric_correlation_matrix.csv"))
    # plot heatmap (simple using imshow)
    fig = plt.figure(figsize=(10, 8))
    plt.imshow(corr, aspect="auto")
    plt.colorbar()
    plt.title("Numeric Feature Correlation Matrix (visual)")
    ticks = list(range(len(corr.columns)))
    plt.xticks(ticks, corr.columns, rotation=90)
    plt.yticks(ticks, corr.columns)
    plot_and_save(fig, os.path.join(out_dir, "numeric_correlation_matrix.png"))


def schools_vs_price_per_sqft(df, out_dir):
    if "School_Density_Score" not in df.columns:
        logger.info("No School_Density_Score; skipping relation to price per sqft.")
        return
    grouped = df.groupby(pd.qcut(df["School_Density_Score"].rank(method="first"), q=10))["Price_per_Sqft"].mean().reset_index()
    save_df_summary(grouped, os.path.join(out_dir, "schools_vs_price_per_sqft.csv"))
    fig = plt.figure()
    plt.plot(range(len(grouped)), grouped["Price_per_Sqft"].values, marker="o")
    plt.title("Price per SqFt vs School Density (deciles)")
    plt.xlabel("School Density Decile")
    plt.ylabel("Avg Price per SqFt")
    plot_and_save(fig, os.path.join(out_dir, "schools_vs_price_per_sqft.png"))


def hospitals_vs_price_per_sqft(df, out_dir):
    if "Hospital_Access_Score" not in df.columns:
        logger.info("No Hospital_Access_Score; skipping relation to price per sqft.")
        return
    grouped = df.groupby(pd.qcut(df["Hospital_Access_Score"].rank(method="first"), q=10))["Price_per_Sqft"].mean().reset_index()
    save_df_summary(grouped, os.path.join(out_dir, "hospitals_vs_price_per_sqft.csv"))
    fig = plt.figure()
    plt.plot(range(len(grouped)), grouped["Price_per_Sqft"].values, marker="o")
    plt.title("Price per SqFt vs Hospital Access (deciles)")
    plt.xlabel("Hospital Access Decile")
    plt.ylabel("Avg Price per SqFt")
    plot_and_save(fig, os.path.join(out_dir, "hospitals_vs_price_per_sqft.png"))


def furnished_status_vs_price(df, out_dir):
    if "Furnished_Status" not in df.columns:
        logger.info("No Furnished_Status column; skipping.")
        return
    grouped = df.groupby("Furnished_Status")["Price_in_Lakhs"].describe().reset_index()
    save_df_summary(grouped, os.path.join(out_dir, "furnished_status_price_summary.csv"))
    # bar plot of mean
    means = grouped.set_index("Furnished_Status")["mean"]
    fig = plt.figure()
    plt.bar(means.index, means.values)
    plt.title("Average Price by Furnished Status")
    plt.xlabel("Furnished Status")
    plt.ylabel("Avg Price (Lakhs)")
    plot_and_save(fig, os.path.join(out_dir, "furnished_status_avg_price.png"))


def facing_vs_price_per_sqft(df, out_dir):
    if "Facing" not in df.columns:
        logger.info("No Facing column; skipping.")
        return
    grouped = df.groupby("Facing")["Price_per_Sqft"].describe().reset_index()
    save_df_summary(grouped, os.path.join(out_dir, "facing_price_per_sqft_summary.csv"))
    # boxplot
    faces = df["Facing"].unique()
    data = [df[df["Facing"] == f]["Price_per_Sqft"].dropna() for f in faces]
    fig = plt.figure(figsize=(10, 5))
    plt.boxplot(data, labels=faces, showfliers=False)
    plt.title("Price per SqFt by Facing Direction")
    plt.ylabel("Price per SqFt")
    plot_and_save(fig, os.path.join(out_dir, "facing_price_per_sqft_boxplot.png"))


# -----------------------------
# Section 4: Investment / Amenities / Ownership Analysis
# -----------------------------
def owner_type_counts(df, out_dir):
    if "Owner_Type" not in df.columns:
        logger.info("No Owner_Type; skipping.")
        return
    counts = df["Owner_Type"].value_counts().reset_index().rename(columns={"index": "Owner_Type", "Owner_Type": "count"})
    save_df_summary(counts, os.path.join(out_dir, "owner_type_counts.csv"))


def availability_status_counts(df, out_dir):
    if "Availability_Status" not in df.columns:
        logger.info("No Availability_Status; skipping.")
        return
    counts = df["Availability_Status"].value_counts().reset_index().rename(columns={"index": "Availability_Status", "Availability_Status": "count"})
    save_df_summary(counts, os.path.join(out_dir, "availability_status_counts.csv"))


def parking_vs_price(df, out_dir):
    if "Parking_Space" not in df.columns:
        logger.info("No Parking_Space column; skipping.")
        return
    grouped = df.groupby("Parking_Space")["Price_in_Lakhs"].describe().reset_index()
    save_df_summary(grouped, os.path.join(out_dir, "parking_vs_price_summary.csv"))


def amenities_vs_price_per_sqft(df, out_dir):
    if "Amenity_Count" not in df.columns:
        logger.info("No Amenity_Count; skipping.")
        return
    grouped = df.groupby(pd.qcut(df["Amenity_Count"].rank(method="first"), q=10))["Price_per_Sqft"].mean().reset_index()
    save_df_summary(grouped, os.path.join(out_dir, "amenities_vs_price_per_sqft.csv"))
    fig = plt.figure()
    plt.plot(range(len(grouped)), grouped["Price_per_Sqft"].values, marker="o")
    plt.title("Price per SqFt vs Amenity Count (deciles)")
    plt.xlabel("Amenity Count Decile")
    plt.ylabel("Avg Price per SqFt")
    plot_and_save(fig, os.path.join(out_dir, "amenities_vs_price_per_sqft.png"))


def transport_vs_price_and_investment(df, out_dir):
    if "Transport_Score" not in df.columns:
        logger.info("No Transport_Score; skipping.")
        return
    # relation to price per sqft
    grouped_price = df.groupby(pd.qcut(df["Transport_Score"].rank(method="first"), q=10))["Price_per_Sqft"].mean().reset_index()
    save_df_summary(grouped_price, os.path.join(out_dir, "transport_vs_price_per_sqft.csv"))
    fig = plt.figure()
    plt.plot(range(len(grouped_price)), grouped_price["Price_per_Sqft"].values, marker="o")
    plt.title("Price per SqFt vs Transport Score (deciles)")
    plt.xlabel("Transport Score Decile")
    plt.ylabel("Avg Price per SqFt")
    plot_and_save(fig, os.path.join(out_dir, "transport_vs_price_per_sqft.png"))

    # relation to Good_Investment (if present)
    if "Good_Investment" in df.columns:
        grouped_inv = df.groupby(pd.qcut(df["Transport_Score"].rank(method="first"), q=10))["Good_Investment"].mean().reset_index().rename(columns={"Good_Investment": "Pct_Good_Investment"})
        save_df_summary(grouped_inv, os.path.join(out_dir, "transport_vs_investment_potential.csv"))
        fig2 = plt.figure()
        plt.plot(range(len(grouped_inv)), grouped_inv["Pct_Good_Investment"].values, marker="o")
        plt.title("Pct Good Investment vs Transport Score (deciles)")
        plt.xlabel("Transport Score Decile")
        plt.ylabel("Percent Good Investment")
        plot_and_save(fig2, os.path.join(out_dir, "transport_vs_investment.png"))


# -----------------------------
# Extra: Crime rate impact (requires crime_rate column)
# -----------------------------
def crime_rate_impact(df, out_dir):
    if "Crime_Rate" not in df.columns:
        logger.info("No Crime_Rate column; skipping crime analysis.")
        return
    # assume crime rate numeric where higher means worse
    df["Crime_Rate_numeric"] = pd.to_numeric(df["Crime_Rate"], errors="coerce").fillna(0)
    grouped = df.groupby(pd.qcut(df["Crime_Rate_numeric"].rank(method="first"), q=10))["Good_Investment"].mean().reset_index().rename(columns={"Good_Investment": "Pct_Good_Investment"})
    save_df_summary(grouped, os.path.join(out_dir, "crime_rate_vs_investment.csv"))
    fig = plt.figure()
    plt.plot(range(len(grouped)), grouped["Pct_Good_Investment"].values, marker="o")
    plt.title("Pct Good Investment vs Crime Rate Decile")
    plt.xlabel("Crime Rate Decile (higher = worse)")
    plt.ylabel("Percent Good Investment")
    plot_and_save(fig, os.path.join(out_dir, "crime_vs_investment.png"))

    # correlation with price_per_sqft
    corr = df[["Crime_Rate_numeric", "Price_per_Sqft"]].corr().iloc[0, 1]
    pd.DataFrame({"crime_price_corr": [corr]}).to_csv(os.path.join(out_dir, "crime_price_correlation.csv"), index=False)


# -----------------------------
# Run full EDA pipeline
# -----------------------------
def run_eda(input_path, out_dir):
    ensure_dir(out_dir)
    df = load_data(input_path)

    # Section 1
    price_distribution(df, out_dir)
    size_distribution(df, out_dir)
    price_per_sqft_by_property_type(df, out_dir)
    size_vs_price_scatter(df, out_dir)
    detect_outliers(df, out_dir)

    # Section 2
    avg_price_per_sqft_by_state(df, out_dir)
    avg_property_price_by_city(df, out_dir)
    median_age_by_locality(df, out_dir)
    bhk_distribution_across_cities(df, out_dir)
    top5_localities_price_trends(df, out_dir)

    # Section 3
    numeric_correlation(df, out_dir)
    schools_vs_price_per_sqft(df, out_dir)
    hospitals_vs_price_per_sqft(df, out_dir)
    furnished_status_vs_price(df, out_dir)
    facing_vs_price_per_sqft(df, out_dir)

    # Section 4
    owner_type_counts(df, out_dir)
    availability_status_counts(df, out_dir)
    parking_vs_price(df, out_dir)
    amenities_vs_price_per_sqft(df, out_dir)
    transport_vs_price_and_investment(df, out_dir)

    # Extra: crime rate impact
    crime_rate_impact(df, out_dir)

    logger.info("EDA complete. All outputs saved to %s", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run EDA")
    parser.add_argument("--input", type=str, required=True, help="Path to cleaned CSV file")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory to save EDA outputs")
    args = parser.parse_args()

    run_eda(args.input, args.out_dir)
