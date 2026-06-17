"""
clean_features.py
==================
Cleaning and feature engineering for the Open Food Facts nutrient data.

Design notes:
- Real OFF data is famously messy (see README "Data Quality" section).
  Cleaning steps here are written generically against column names/units,
  so they apply identically whether fed the synthetic sample or the real
  multi-GB export.
- Feature engineering favors *per-100g ratios and derived nutrient
  densities* over raw values, since products vary hugely in serving
  size/energy density and raw nutrient grams alone are not directly
  comparable in PCA/clustering without this kind of normalization.
"""

import numpy as np
import pandas as pd

NUTRIENT_COLS = [
    "energy-kcal_100g", "fat_100g", "saturated-fat_100g",
    "carbohydrates_100g", "sugars_100g", "fiber_100g",
    "proteins_100g", "salt_100g", "sodium_100g",
]

# Plausible physical bounds per 100g of product -- anything outside these
# is a data-entry error (unit confusion, decimal slips), not a real product.
PLAUSIBLE_RANGES = {
    "energy-kcal_100g": (0, 920),       # pure oil/fat tops out ~900-920 kcal/100g
    "fat_100g": (0, 100),
    "saturated-fat_100g": (0, 100),
    "carbohydrates_100g": (0, 100),
    "sugars_100g": (0, 100),
    "fiber_100g": (0, 50),
    "proteins_100g": (0, 100),
    "salt_100g": (0, 25),               # pure salt
    "sodium_100g": (0, 10),
}


def load_raw(path):
    return pd.read_csv(path)


def clean_dataset(df):
    """
    Full cleaning pipeline:
      1. Strip/normalize text fields (category casing/whitespace noise).
      2. Drop rows with no nutrient information at all (can't analyze them).
      3. Flag and remove physically impossible outlier values.
      4. Enforce macro-consistency: sat-fat <= fat, sugars <= carbs.
      5. Deduplicate near-identical products (same name+brand+category,
         nutrients within noise tolerance) that the messiness step created.
    Returns a cleaned copy and a dict of removal counts for the report.
    """
    log = {}
    df = df.copy()
    n0 = len(df)

    # 1. Normalize free text
    for col in ["categories_en", "brands", "countries_en", "product_name"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            df.loc[df[col].isin(["nan", "None", ""]), col] = np.nan
    if "categories_en" in df.columns:
        # Title-case to merge "BISCUITS" / "biscuits " / "Biscuits" variants
        df["categories_en"] = df["categories_en"].str.title()

    # 2. Drop rows with essentially no nutrient data
    has_any_nutrient = df[NUTRIENT_COLS].notna().sum(axis=1) >= 3
    log["dropped_no_nutrients"] = int((~has_any_nutrient).sum())
    df = df[has_any_nutrient].copy()

    # 3. Remove physically impossible values (set to NaN, don't drop the
    #    whole row -- one bad field shouldn't destroy an otherwise-good row)
    outlier_count = 0
    for col, (lo, hi) in PLAUSIBLE_RANGES.items():
        if col in df.columns:
            mask = (df[col] < lo) | (df[col] > hi)
            outlier_count += int(mask.sum())
            df.loc[mask, col] = np.nan
    log["outlier_values_nulled"] = outlier_count

    # 4. Macro consistency
    inconsistent = 0
    mask = df["saturated-fat_100g"] > df["fat_100g"]
    inconsistent += int(mask.sum())
    df.loc[mask, "saturated-fat_100g"] = np.nan

    mask = df["sugars_100g"] > df["carbohydrates_100g"]
    inconsistent += int(mask.sum())
    df.loc[mask, "sugars_100g"] = np.nan
    log["macro_inconsistencies_nulled"] = inconsistent

    # 5. Deduplicate near-identical re-submissions
    dedup_keys = ["product_name", "brands", "categories_en"]
    dedup_keys = [k for k in dedup_keys if k in df.columns]
    if dedup_keys:
        before = len(df)
        # round nutrients to nearest int to treat small noise as duplicates
        rounding_cols = [c for c in NUTRIENT_COLS if c in df.columns]
        rounded = df[rounding_cols].round(0)
        dedup_frame = pd.concat([df[dedup_keys].fillna("MISSING"), rounded], axis=1)
        keep_mask = ~dedup_frame.duplicated()
        df = df[keep_mask].copy()
        log["near_duplicates_removed"] = before - len(df)
    else:
        log["near_duplicates_removed"] = 0

    log["n_before"] = n0
    log["n_after"] = len(df)
    return df.reset_index(drop=True), log


def engineer_features(df):
    """
    Adds derived features used downstream by PCA / K-means / the classifier:
      - macro_total: sanity-check sum of fat+carbs+protein (g per 100g)
      - sugar_to_carb_ratio: how much of the carb content is sugar
      - sat_fat_to_fat_ratio: how much of fat is saturated
      - energy_density: kcal per gram (normalized energy)
      - is_high_sugar / is_high_sat_fat / is_high_salt: binary flags using
        EU nutrient profiling thresholds (used as interpretable features
        and for sanity-checking cluster assignments downstream)
      - log_sodium: log1p transform (sodium is heavily right-skewed)
    """
    df = df.copy()
    eps = 1e-6

    df["sugar_to_carb_ratio"] = (
        df["sugars_100g"] / (df["carbohydrates_100g"] + eps)
    ).clip(0, 1)
    df["sat_fat_to_fat_ratio"] = (
        df["saturated-fat_100g"] / (df["fat_100g"] + eps)
    ).clip(0, 1)
    df["energy_density"] = df["energy-kcal_100g"] / 100.0
    df["log_sodium"] = np.log1p(df["sodium_100g"])
    df["log_sugars"] = np.log1p(df["sugars_100g"])

    df["is_high_sugar"] = (df["sugars_100g"] > 22.5).astype(int)
    df["is_high_sat_fat"] = (df["saturated-fat_100g"] > 5).astype(int)
    df["is_high_salt"] = (df["salt_100g"] > 1.5).astype(int)

    fvn_col = "fruits-vegetables-nuts-estimate-from-ingredients_100g"
    if fvn_col in df.columns:
        df["has_fvn_data"] = df[fvn_col].notna().astype(int)

    return df


def impute_for_modeling(df, columns, strategy="median"):
    """
    Median imputation per the dataset's overall distribution, applied only
    to the numeric feature columns going into PCA/K-means/the classifier.
    Returns the imputed frame plus the fitted medians (so the same values
    can be applied to a holdout/test set without leakage).
    """
    df = df.copy()
    medians = {}
    for col in columns:
        med = df[col].median()
        medians[col] = med
        df[col] = df[col].fillna(med)
    return df, medians
