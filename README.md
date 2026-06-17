# Nutritional Quality Scoring

**PCA + K-Means + Random Forest on an Open Food Facts–style product dataset**

An end-to-end machine learning pipeline covering dimensionality reduction (PCA),
unsupervised clustering (K-means), and supervised classification (Random Forest) —
applied to predicting a packaged food product's **Nutri-Score** nutritional quality
grade (A–E) from its nutrient content.

![Nutrient distributions by grade](figures/01_nutrient_distributions_by_grade.png)

---

## Why this project

[Open Food Facts](https://world.openfoodfacts.org/) is a free, crowd-sourced database
of millions of packaged food products from 150+ countries — nutrient values, brands,
categories, and (where computable) a Nutri-Score grade. It's one of the most realistic
non-bioinformatics datasets available for practicing a full ML toolkit: large, genuinely
messy, and meaningfully structured. This project builds:

1. **PCA** to compress 11 correlated nutrient features down to a handful of interpretable
   components.
2. **K-means** to discover natural food groupings directly from nutrient profiles, with
   no label information.
3. **A Random Forest classifier** to predict the Nutri-Score grade from a feature set
   that deliberately excludes the two fields (fiber, fruit/vegetable/nut %) most often
   missing in real-world submissions — a genuinely useful capability, not a circular one.
4. **An interactive Streamlit dashboard** to explore all of the above, plus a live
   "score a product" tool.

---

## ⚠️ Data sourcing — read this before running

The real Open Food Facts export is a multi-gigabyte file (~9 GB uncompressed CSV,
~4.6M rows) distributed via `static.openfoodfacts.org`, Kaggle, and HuggingFace. This
project was built in a sandboxed environment with no access to those hosts (only
PyPI/npm/GitHub were network-reachable), so:

- **`src/generate_data.py`** generates a **synthetic, schema-accurate sample** of
  10,200 products instead of downloading the real file. It is *not* random noise:
  - Uses the **exact column names and units** from the real OFF CSV export.
  - Draws nutrient values from **per-category distributions** grounded in published
    nutrition data (USDA FoodData Central category averages, OFF category pages) —
    e.g. biscuits, cheese, soda, and fresh vegetables each have realistic, distinct
    nutrient ranges, not uniform random numbers.
  - Computes the Nutri-Score grade using the **real, published FSA-NPS formula**
    (`src/compute_nutriscore.py`), so the label is a genuine function of the nutrients,
    exactly as in the real database — not assigned randomly.
  - Injects the **same kinds of messiness** the real export is known for: missing
    fields (with realistic, field-specific missingness rates — e.g. fiber missing in
    ~28% of rows, the fruit/veg/nut estimate missing in ~60%+, mirroring the real
    database), unit-confusion outliers, and near-duplicate re-submissions.

- **To run this project on the real data:** download
  ```
  https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz
  ```
  and point `DATA_PATH` (in the notebook or `app.py`) at the decompressed file. Every
  downstream step — cleaning, feature engineering, PCA, K-means, the classifier — is
  written against the real OFF column schema and needs no code changes.

This tradeoff is made explicit rather than silently assumed, and the synthetic
generator is itself a piece of documented, reviewable code — see
`src/generate_data.py` and `src/compute_nutriscore.py`.

---

## Results summary

| Stage | Method | Result |
|---|---|---|
| Dimensionality reduction | PCA | 11 nutrient features → **7 components**, 91.9% variance explained |
| Clustering | K-means | **K=4** selected by silhouette score (0.339); clusters map cleanly onto recognizable food groups |
| Classification | Random Forest | **82.7% accuracy / 0.80 macro-F1** predicting Nutri-Score grade *without* fiber or fruit/veg/nut % |
| Baseline | Logistic Regression | 60.9% accuracy — confirms the Random Forest's nonlinear splits genuinely earn their complexity |

### PCA: two interpretable axes emerge

![PCA scatter by grade](figures/03_pca_scatter_by_grade.png)

**PC1** is dominated by fat, protein, saturated fat, and energy — an "energy-dense /
macronutrient-rich" axis. **PC2** is dominated by sugars and carbs (positive) versus
sodium and salt (negative) — a "sweet vs. salty" axis. Products visibly trend from
grade A (lower-left) toward grade E (upper-right) in this space, even though PCA was
never told the grade.

### K-means rediscovers food groups without labels

![Cluster nutrient heatmap](figures/06_cluster_nutrient_heatmap.png)

Four clusters emerge, each reading as a recognizable, distinct food group:
- **Cluster 0** — low energy/fat/sat-fat → mostly yogurts, prepared meals, sodas; dominant grade A
- **Cluster 1** — high carbs/fiber, low sat-fat → mostly cereals/bread; dominant grade C
- **Cluster 2** — high sat-fat, low carbs/sugar → mostly cheese/processed meat; dominant grade E
- **Cluster 3** — high sat-fat, carbs, *and* sugar → mostly biscuits/confectionery; dominant grade E

### The classifier's errors are concentrated at adjacent grades

![Confusion matrix](figures/07_confusion_matrix.png)

Almost all misclassifications land on a neighboring grade (e.g. true B predicted as A
or C); errors that jump multiple grades (A confused with D/E) are rare. Grade B — a
narrow band between A and C — is the hardest to classify correctly, which matches the
intuition that B sits closest to two decision boundaries at once.

![Feature importance](figures/08_feature_importance.png)

Saturated fat, total fat, and energy density are the strongest predictors — consistent
with the official formula, where energy and saturated fat are two of its four
"negative" scoring components.

---

## Repository structure

```
nutriscore-ml/
├── README.md                          <- you are here
├── requirements.txt
├── app.py                             <- Streamlit interactive dashboard
├── data/
│   └── openfoodfacts_sample.csv       <- generated synthetic sample (10,200 products)
├── notebooks/
│   ├── nutriscore_pipeline.ipynb      <- main narrative notebook (executed, with outputs)
│   └── _jupytext_source/              <- plain-.py source for the notebook (jupytext format)
├── src/
│   ├── generate_data.py               <- synthetic OFF-style data generator
│   ├── compute_nutriscore.py          <- real Nutri-Score (FSA-NPS) formula implementation
│   ├── clean_features.py              <- cleaning + feature engineering
│   ├── pca_analysis.py                <- PCA pipeline
│   ├── clustering.py                  <- K-means + cluster profiling
│   ├── classifier.py                  <- Random Forest / Logistic Regression classifier
│   └── make_figures.py                <- regenerates all PNGs in figures/
└── figures/                           <- publication-quality static figures (PNG)
```

---

## Running it

```bash
git clone <this-repo>
cd nutriscore-ml
pip install -r requirements.txt

# 1. Generate the synthetic dataset (skip if data/openfoodfacts_sample.csv already exists)
python src/generate_data.py

# 2. Regenerate all static figures
python src/make_figures.py

# 3. Explore the full analysis
jupyter notebook notebooks/nutriscore_pipeline.ipynb

# 4. Launch the interactive dashboard
streamlit run app.py
```

---

## Methodology notes

**Cleaning.** Three categories of real-world messiness are handled, all written
generically against column names so the same code works unchanged on the real
multi-GB export: physically impossible values (unit confusion, decimal slips — nulled
rather than dropping the whole row), macro-consistency violations (saturated fat can't
exceed total fat; sugars can't exceed total carbs), and near-duplicate re-submissions
(deduplicated on product/brand/category with nutrients rounded to the nearest integer).

**Feature engineering.** Beyond raw nutrients: `sugar_to_carb_ratio` and
`sat_fat_to_fat_ratio` distinguish products with similar totals but very different
composition (wholegrain bread vs. candy bar; olive oil vs. butter); `energy_density`
and log-transforms of sodium/sugar account for their heavy right-skew.

**PCA.** Features are median-imputed and standardized (mean 0, std 1) before fitting,
since PCA is scale-sensitive and several features have very different natural ranges
(0–900 for energy vs. 0–1 for a ratio).

**K-means.** Fit in PCA space (not raw nutrient space) to avoid letting correlated
nutrient groups implicitly dominate Euclidean distance. K is chosen by maximizing the
silhouette score across K=2..10, not by eyeballing an elbow plot.

**Classification.** Deliberately excludes fiber and the fruit/vegetable/nut estimate —
the two fields most often missing in real OFF submissions — so the model answers a
genuinely useful question: *can we estimate a Nutri-Score grade for products with
incomplete nutrition data?* A small grid search (3×3×2 = 18 combinations, 3-fold CV,
optimizing macro F1) tunes the Random Forest; macro F1 rather than accuracy is the
optimization target so that the rarer grade B isn't sacrificed for raw accuracy on the
dominant grade E.

**Nutri-Score formula.** This project implements the classic, fully-published
FSA-NPS formula (A-points minus C-points, with the protein-cap rule) — the version
used by Open Food Facts since 2014 and by the overwhelming majority of public OFF
tutorials and papers. Nutri-Score moved to a revised, category-specific algorithm at
the end of 2023 (separate point tables for beverages, cheeses, and added fats, plus a
sweetener penalty for drinks); that revision needs a larger set of category-specific
lookup tables not fully published in one reusable spec, so it's out of scope here. This
choice is documented rather than silently assumed — see `src/compute_nutriscore.py`.

---

## Limitations & next steps

- Built and validated on a schema-accurate **synthetic** sample (see "Data sourcing"
  above); rerunning on the real ~4.6M-row export would be the natural next validation
  step, and the code is written to support that with a one-line `DATA_PATH` change.
- Implements the classic (pre-2023) Nutri-Score formula rather than the current
  category-specific revision.
- No text features from product names or ingredient lists are used yet — incorporating
  those (e.g. via an NLP pipeline) could likely close some of the remaining gap on the
  hardest grade to classify, B.

---

## Skills demonstrated

`PCA` · `K-means clustering` · `Random Forest` · `scikit-learn` · `feature engineering`
· `data cleaning` · `Streamlit` · `Plotly` · `matplotlib/seaborn` · `Jupyter`
