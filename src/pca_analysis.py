"""
pca_analysis.py
================
Principal Component Analysis on the engineered nutrient feature set.

Goal: reduce ~13 correlated nutrient/derived features down to a small
number of components that capture most of the variance, both to enable
2D/3D visualization and as a preprocessing step before K-means (clustering
in PCA space is more stable than clustering in raw, correlated nutrient
space -- e.g. energy, fat, and saturated fat are all highly correlated,
which can distort Euclidean distances used by K-means).
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "energy-kcal_100g", "fat_100g", "saturated-fat_100g",
    "carbohydrates_100g", "sugars_100g", "fiber_100g",
    "proteins_100g", "salt_100g", "sodium_100g",
    "sugar_to_carb_ratio", "sat_fat_to_fat_ratio",
]


def prepare_pca_input(df, feature_cols=None):
    """Selects features, standardizes them (mean 0, std 1), and returns
    the scaled array plus the fitted scaler (needed to transform new data
    consistently, e.g. a held-out test set)."""
    feature_cols = feature_cols or FEATURE_COLS
    X = df[feature_cols].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler, feature_cols


def run_pca(X_scaled, n_components=None, variance_threshold=0.90):
    """
    Fits PCA. If n_components is None, picks the smallest number of
    components needed to explain >= variance_threshold of total variance.
    Returns (pca_model, X_transformed, n_components_chosen).
    """
    if n_components is None:
        pca_full = PCA().fit(X_scaled)
        cumvar = np.cumsum(pca_full.explained_variance_ratio_)
        n_components = int(np.argmax(cumvar >= variance_threshold) + 1)
        n_components = max(n_components, 2)  # always keep at least 2 for plotting

    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    return pca, X_pca, n_components


def component_loadings(pca, feature_cols, n_top=5):
    """
    Returns a tidy DataFrame of the top contributing features per
    component, useful for interpreting "what does PC1 actually mean".
    """
    loadings = pd.DataFrame(
        pca.components_.T, index=feature_cols,
        columns=[f"PC{i+1}" for i in range(pca.n_components_)]
    )
    summary = {}
    for col in loadings.columns:
        top = loadings[col].abs().sort_values(ascending=False).head(n_top)
        summary[col] = [(feat, round(loadings.loc[feat, col], 3)) for feat in top.index]
    return loadings, summary
