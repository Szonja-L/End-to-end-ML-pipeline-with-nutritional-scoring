# %% [markdown]
# ## 2. Cleaning
#
# Three categories of real-world messiness are addressed here, all written generically
# against column names so the same code runs unchanged on the real multi-GB export:
#
# 1. **Physically impossible values** — unit confusion (e.g. a value 100x too large,
#    suggesting mg were entered where g were expected) and decimal-point slips. These
#    are set to NaN rather than dropping the whole row, since one bad field shouldn't
#    discard an otherwise-good product entry.
# 2. **Macro inconsistencies** — saturated fat can never exceed total fat; sugars can
#    never exceed total carbohydrates. Violations indicate a data-entry error in one
#    of the two fields.
# 3. **Near-duplicate products** — the same barcode re-submitted by different
#    contributors with slightly different (noisy) nutrient readings. Deduplicated on
#    `(product_name, brand, category)` with nutrients rounded to the nearest integer.

# %%
df_clean, clean_log = clean_dataset(df_raw)
print("Cleaning summary:")
for k, v in clean_log.items():
    print(f"  {k}: {v:,}")

# %%
print(f"\nRows before cleaning: {clean_log['n_before']:,}")
print(f"Rows after cleaning:  {clean_log['n_after']:,}")
print(f"Rows removed:         {clean_log['n_before'] - clean_log['n_after']:,} "
      f"({(clean_log['n_before'] - clean_log['n_after']) / clean_log['n_before']:.1%})")

# %% [markdown]
# ## 3. Feature engineering
#
# Beyond the raw nutrient columns, a few derived features make downstream PCA/K-means/
# classification more informative:
#
# - **`sugar_to_carb_ratio`** — what fraction of total carbs is sugar (distinguishes
#   a wholegrain bread, mostly starch, from a candy bar, almost entirely sugar, even
#   if their total-carbohydrate numbers look similar).
# - **`sat_fat_to_fat_ratio`** — what fraction of total fat is saturated (distinguishes
#   olive oil from butter).
# - **`energy_density`**, **`log_sodium`**, **`log_sugars`** — sodium and sugar are
#   heavily right-skewed across the whole product range; a log transform makes their
#   distributions far better behaved for PCA, which assumes roughly linear relationships
#   between variables.
# - **`is_high_sugar` / `is_high_sat_fat` / `is_high_salt`** — binary flags using the
#   EU's official nutrient profiling thresholds, useful as interpretable sanity checks
#   when reviewing cluster assignments later.

# %%
df_feat = engineer_features(df_clean)
print(f"Shape after feature engineering: {df_feat.shape}")
new_cols = [c for c in df_feat.columns if c not in df_clean.columns]
print(f"New columns added: {new_cols}")
df_feat[new_cols].describe().round(3)

# %% [markdown]
# ### Nutrient levels by Nutri-Score grade
#
# As a sanity check before any modeling: do the grades actually correspond to
# meaningfully different nutrient profiles? If grade D products had the same sugar/fat/
# salt distribution as grade A products, that would suggest something is wrong with
# either the data or the label. The boxplots below confirm a clear, monotonic
# relationship — exactly what we'd expect, since the grade is a deterministic function
# of these nutrients.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
nutrients_to_plot = [
    ("sugars_100g", "Sugars (g/100g)"),
    ("saturated-fat_100g", "Saturated fat (g/100g)"),
    ("salt_100g", "Salt (g/100g)"),
]
for ax, (col, label) in zip(axes, nutrients_to_plot):
    plot_df = df_feat[[col, "nutriscore_grade"]].dropna()
    plot_df = plot_df[plot_df[col] < plot_df[col].quantile(0.98)]
    sns.boxplot(data=plot_df, x="nutriscore_grade", y=col, order=GRADE_ORDER,
                hue="nutriscore_grade", palette=GRADE_COLORS, legend=False,
                ax=ax, showfliers=False)
    ax.set_title(label)
    ax.set_xlabel("Nutri-Score grade")
    ax.set_ylabel(label)
fig.suptitle("Nutrient levels by Nutri-Score grade", y=1.03)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Correlation structure
#
# Many nutrient fields are naturally correlated (e.g. energy correlates with fat, since
# fat is the most energy-dense macronutrient at 9 kcal/g vs. 4 kcal/g for carbs/protein).
# This correlation is exactly what PCA exploits to compress the feature set.

# %%
corr_cols = FEATURE_COLS
corr = df_feat[corr_cols].corr()
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
            cbar_kws={"label": "Pearson correlation"})
ax.set_title("Feature correlation matrix")
plt.tight_layout()
plt.show()
