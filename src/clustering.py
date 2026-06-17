"""
clustering.py
==============
K-means clustering of products in PCA space, with elbow-method and
silhouette-score based selection of K, plus cluster profiling utilities
to translate cluster IDs back into human-readable "what kind of food is
this cluster" descriptions.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def evaluate_k_range(X, k_range=range(2, 11), random_state=42):
    """
    Fits K-means for each K in k_range and records inertia (for the elbow
    method) and silhouette score (for a more rigorous, less subjective
    pick of K). Returns a DataFrame with one row per K.
    """
    records = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels) if k > 1 else np.nan
        records.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(records)


def fit_kmeans(X, k, random_state=42):
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)
    return km, labels


def profile_clusters(df, labels, nutrient_cols, grade_col="nutriscore_grade",
                      category_col="categories_en"):
    """
    For each cluster, summarizes: size, mean of each nutrient (to describe
    "what makes this cluster nutritionally distinct"), Nutri-Score grade
    distribution, and the most common product categories -- this is what
    turns "cluster 3" into "cluster 3 = high-sugar, low-fiber snack foods,
    mostly grade D/E, mostly biscuits and confectionery".
    """
    work = df.copy()
    work["cluster"] = labels

    profiles = []
    for c in sorted(work["cluster"].unique()):
        sub = work[work["cluster"] == c]
        profile = {"cluster": c, "n_products": len(sub)}
        for col in nutrient_cols:
            profile[f"mean_{col}"] = sub[col].mean()
        if grade_col in work.columns:
            grade_dist = sub[grade_col].value_counts(normalize=True).round(2).to_dict()
            profile["grade_distribution"] = grade_dist
            profile["dominant_grade"] = sub[grade_col].mode().iloc[0] if len(sub) else None
        if category_col in work.columns:
            top_cats = sub[category_col].value_counts().head(3)
            profile["top_categories"] = list(zip(top_cats.index, top_cats.values))
        profiles.append(profile)

    return pd.DataFrame(profiles)


def label_clusters_heuristically(profile_df, nutrient_cols):
    """
    Assigns a short human-readable name to each cluster based on which
    nutrient means are notably high/low relative to the dataset-wide
    median of cluster means -- e.g. "High-sugar / low-fiber" or
    "High-protein / low-carb". Purely descriptive, not a model output.
    """
    names = []
    medians = {col: profile_df[f"mean_{col}"].median() for col in nutrient_cols}
    for _, row in profile_df.iterrows():
        tags = []
        for col in nutrient_cols:
            val = row[f"mean_{col}"]
            med = medians[col]
            if med == 0:
                continue
            if val > med * 1.4:
                tags.append(f"high-{col.split('_100g')[0].replace('-', ' ')}")
            elif val < med * 0.6:
                tags.append(f"low-{col.split('_100g')[0].replace('-', ' ')}")
        names.append(", ".join(tags[:3]) if tags else "average profile")
    return names
