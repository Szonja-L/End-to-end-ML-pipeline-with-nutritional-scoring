# %% [markdown]
# # Nutritional Quality Scoring: PCA, K-Means, and a Nutri-Score Classifier on Open Food Facts
#
# **Goal:** build a complete, end-to-end ML pipeline on a large, messy, real-world
# product dataset — covering unsupervised dimensionality reduction (PCA), unsupervised
# clustering (K-means), and supervised classification (Random Forest) — to predict the
# Nutri-Score nutritional quality grade (A–E) of packaged food products from their
# nutrient content.
#
# **Dataset:** [Open Food Facts](https://world.openfoodfacts.org/), a free, open,
# crowd-sourced database of ~3M+ packaged food products from 150+ countries, including
# nutrient values per 100g, categories, brands, and the Nutri-Score grade.
#
# > **Reproducibility note — read this first.** The full real OFF export is a multi-GB
# > file (~9 GB uncompressed CSV / ~4.6M rows) distributed via
# > `static.openfoodfacts.org`, Kaggle, and HuggingFace. This project was built in a
# > sandboxed environment without access to those hosts (only PyPI/npm/GitHub were
# > network-reachable), so `src/generate_data.py` generates a **schema-accurate
# > synthetic sample** (10k products) instead: same column names/units as the real
# > export, nutrient values drawn from per-category distributions grounded in published
# > nutrition data, Nutri-Score labels computed with the real published formula (not
# > assigned randomly), and the same kinds of missingness/outliers/duplicates the real
# > export is known for. **To run this notebook on the real data**, download
# > `https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz`,
# > point `DATA_PATH` below at it, and everything downstream (cleaning, feature
# > engineering, PCA, K-means, the classifier) works unchanged — it's all written
# > against the real OFF column schema. See `README.md` → "Data Sourcing" for details.
#
# ## Pipeline overview
# 1. **Load & explore** — schema, missingness, distributions
# 2. **Clean** — remove physically impossible values, fix macro inconsistencies, dedupe
# 3. **Feature engineer** — nutrient ratios, energy density, log transforms
# 4. **PCA** — reduce ~11 correlated nutrient features to a handful of components
# 5. **K-means** — discover natural food groupings in PCA space; profile each cluster
# 6. **Classify** — Random Forest predicts Nutri-Score grade from nutrients that are
#    reliably present in real submissions (i.e. *not* fiber / fruit-veg-nut %, which
#    are >25%/>60% missing in the real database) — a genuinely useful task, since this
#    lets us estimate a grade for products where the official formula can't be computed
#    due to incomplete data.

# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path("..") / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

# GitHub's notebook viewer does not execute the plotly.js widget JSON, so
# interactive plotly figures show up blank when viewed on github.com. We
# render plotly figures as static PNGs (via kaleido) in this notebook so
# they display correctly both on GitHub and in any plain Markdown/PDF
# export, while the full interactive version is available by re-running
# the notebook locally in Jupyter (where the default renderer is restored).
PLOTLY_STATIC_FOR_GITHUB = True

from clean_features import (
    load_raw, clean_dataset, engineer_features, impute_for_modeling, NUTRIENT_COLS
)
from pca_analysis import prepare_pca_input, run_pca, component_loadings, FEATURE_COLS
from clustering import (
    evaluate_k_range, fit_kmeans, profile_clusters, label_clusters_heuristically
)
from classifier import (
    prepare_classification_data, train_baseline_logreg, train_random_forest,
    evaluate_model, feature_importance_table, CLASSIFIER_FEATURES
)
from sklearn.decomposition import PCA

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
GRADE_COLORS = {"A": "#1e8f4e", "B": "#85bb2f", "C": "#f9c000", "D": "#ee8100", "E": "#e63e11"}
GRADE_ORDER = ["A", "B", "C", "D", "E"]

DATA_PATH = Path("..") / "data" / "openfoodfacts_sample.csv"
pd.set_option("display.max_columns", 30)

# %% [markdown]
# ## 1. Load & explore

# %%
df_raw = load_raw(DATA_PATH)
print(f"Shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
df_raw.head()

# %%
df_raw.info()

# %% [markdown]
# ### Missingness
#
# Real-world food databases are notoriously incomplete — contributors scan a barcode
# and photograph a label, but don't always transcribe every nutrient. The chart below
# shows the missingness pattern, which (in the synthetic sample) deliberately mirrors
# the real OFF export: **fiber** and especially the **fruit/vegetable/nut estimate**
# are the most commonly missing fields, while core macros (energy, fat, carbs, protein)
# are usually present. This single fact is *why* a learned classifier (Section 6) is
# useful: the official Nutri-Score formula needs fiber and FVN%, but a model trained
# only on commonly-available nutrients can still estimate the grade when those are
# missing.

# %%
missing_pct = (df_raw.isna().mean() * 100).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 6))
missing_pct[missing_pct > 0].plot(kind="barh", ax=ax, color="#c44e52")
ax.set_xlabel("% missing")
ax.set_title("Missing data by column")
ax.invert_yaxis()
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Nutri-Score grade distribution
#
# Open Food Facts skews toward branded, processed products (people scan barcodes on
# packaged goods far more than on fresh produce), so the real-world grade distribution
# is known to lean toward C/D/E rather than being balanced across A–E. We see the same
# pattern here.

# %%
grade_counts = df_raw["nutriscore_grade"].value_counts().reindex(GRADE_ORDER)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(grade_counts.index, grade_counts.values, color=[GRADE_COLORS[g] for g in GRADE_ORDER])
ax.set_xlabel("Nutri-Score grade")
ax.set_ylabel("Number of products")
ax.set_title("Distribution of Nutri-Score grades in the dataset")
for i, v in enumerate(grade_counts.values):
    ax.text(i, v + 30, str(v), ha="center")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Category breakdown
#
# A quick look at what kinds of products dominate the dataset (after normalizing the
# free-text category field, which — like the real export — has inconsistent
# capitalization and whitespace).

# %%
top_categories = (
    df_raw["categories_en"].str.strip().str.title().value_counts().head(15)
)
fig, ax = plt.subplots(figsize=(8, 6))
top_categories.sort_values().plot(kind="barh", ax=ax, color="#4c72b0")
ax.set_xlabel("Number of products")
ax.set_title("Top 15 product categories")
plt.tight_layout()
plt.show()
