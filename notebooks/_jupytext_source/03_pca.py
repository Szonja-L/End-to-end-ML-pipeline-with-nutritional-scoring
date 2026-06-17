# %% [markdown]
# ## 4. PCA — Dimensionality Reduction
#
# We have 11 numeric nutrient/derived features, several of them correlated (see the
# heatmap above). PCA finds a smaller set of orthogonal components that capture most
# of the variance in the data — useful both for visualization (compressing 11D down to
# 2D for plotting) and as a preprocessing step before K-means, since clustering directly
# on raw, correlated nutrient values can let highly-correlated groups of features
# implicitly "double count" and distort distance calculations.
#
# Before PCA, features are median-imputed (using the dataset's own median — a simple,
# defensible choice given the moderate missingness rates and the portfolio scope of
# this project; a production pipeline might use a more sophisticated imputer) and
# standardized to mean 0 / std 1, since PCA is sensitive to feature scale — without
# standardization, `energy-kcal_100g` (range 0-900) would dominate over
# `sat_fat_to_fat_ratio` (range 0-1) purely due to units, not actual importance.

# %%
df_imputed, medians = impute_for_modeling(df_feat, FEATURE_COLS)
print("Median values used for imputation:")
for k, v in medians.items():
    print(f"  {k}: {v:.3f}")

# %%
X_scaled, scaler, feature_cols = prepare_pca_input(df_imputed)
print(f"Standardized feature matrix shape: {X_scaled.shape}")

pca_full = PCA().fit(X_scaled)
cumvar = np.cumsum(pca_full.explained_variance_ratio_)

fig, ax1 = plt.subplots(figsize=(8.5, 5))
ax1.bar(range(1, len(pca_full.explained_variance_ratio_) + 1),
        pca_full.explained_variance_ratio_, alpha=0.6, color="#4c72b0", label="Individual")
ax1.set_xlabel("Principal component")
ax1.set_ylabel("Explained variance ratio")
ax2 = ax1.twinx()
ax2.plot(range(1, len(cumvar) + 1), cumvar, color="#c44e52", marker="o", label="Cumulative")
ax2.axhline(0.90, color="gray", linestyle="--", linewidth=1, label="90% threshold")
ax2.set_ylabel("Cumulative explained variance")
ax1.set_title("PCA explained variance (scree plot)")
fig.legend(loc="center right", bbox_to_anchor=(0.95, 0.5))
plt.tight_layout()
plt.show()

# %%
pca, X_pca, n_components = run_pca(X_scaled, variance_threshold=0.90)
print(f"Number of components needed for 90% variance: {n_components}")
print(f"Actual variance explained: {pca.explained_variance_ratio_.sum():.1%}")

# %% [markdown]
# ### What do the components actually mean?
#
# PCA components are linear combinations of the original features — they don't come
# with labels, so we inspect the loadings (how strongly each original feature
# contributes to each component) to interpret them.

# %%
loadings, loading_summary = component_loadings(pca, feature_cols, n_top=5)
for pc in ["PC1", "PC2", "PC3"]:
    print(f"{pc} top contributing features:")
    for feat, weight in loading_summary[pc]:
        print(f"    {feat:35s} {weight:+.3f}")
    print()

# %% [markdown]
# **PC1** is dominated by fat, protein, saturated fat, and energy — essentially an
# "energy-dense / macronutrient-rich" axis that separates calorie-dense products
# (cheese, nuts, processed meat) from low-density ones (vegetables, water).
#
# **PC2** is dominated by sugars and carbohydrates (positive) vs. sodium and salt
# (negative) — a "sweet vs. salty" axis that separates confectionery/desserts from
# savory/salty snacks and cured meats.
#
# This is a good general pattern in nutrition data: the first component tends to
# reflect energy density, and the second tends to reflect the sweet/savory split.

# %% [markdown]
# ### Products in PCA space, colored by Nutri-Score grade
#
# If PCA has captured nutritionally meaningful structure, products with better grades
# should cluster toward one region of the 2D space and worse grades toward another —
# without ever telling PCA what the grades are (PCA only sees the raw nutrients).

# %%
plot_df = pd.DataFrame({
    "PC1": X_pca[:, 0], "PC2": X_pca[:, 1],
    "grade": df_imputed["nutriscore_grade"].values,
    "category": df_imputed["categories_en"].values,
    "product_name": df_imputed["product_name"].values,
})
fig = px.scatter(
    plot_df.dropna(subset=["grade"]), x="PC1", y="PC2", color="grade",
    color_discrete_map=GRADE_COLORS, category_orders={"grade": GRADE_ORDER},
    hover_data=["product_name", "category"], opacity=0.55,
    title="Products in PCA space, colored by Nutri-Score grade",
    labels={"PC1": "PC1 (energy density / fat / protein axis)",
            "PC2": "PC2 (sugar vs. sodium axis)"},
)
fig.update_traces(marker=dict(size=5))
fig.update_layout(height=550)
fig.show("png") if PLOTLY_STATIC_FOR_GITHUB else fig.show()
