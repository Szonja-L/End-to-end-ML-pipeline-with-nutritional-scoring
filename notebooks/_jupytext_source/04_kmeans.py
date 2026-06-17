# %% [markdown]
# ## 5. K-Means Clustering
#
# Now we ask an unsupervised question: ignoring the Nutri-Score labels entirely, does
# K-means discover natural groupings of products from their nutrient profiles alone —
# and if so, do those groupings turn out to correlate with the (withheld) Nutri-Score
# grade and with recognizable food categories?
#
# We choose K using two complementary methods:
# - **Elbow method**: plot inertia (within-cluster sum of squared distances) vs. K and
#   look for the point where adding more clusters stops reducing inertia much.
# - **Silhouette score**: a more rigorous metric (ranges -1 to 1) measuring how well-
#   separated clusters are; we pick the K that maximizes it rather than eyeballing an
#   elbow, which can be ambiguous.

# %%
k_eval = evaluate_k_range(X_pca, range(2, 11))
k_eval

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
ax1.plot(k_eval["k"], k_eval["inertia"], marker="o", color="#4c72b0")
ax1.set_xlabel("Number of clusters (K)")
ax1.set_ylabel("Inertia")
ax1.set_title("Elbow method")

ax2.plot(k_eval["k"], k_eval["silhouette"], marker="o", color="#c44e52")
best_k = int(k_eval.loc[k_eval["silhouette"].idxmax(), "k"])
ax2.axvline(best_k, color="gray", linestyle="--")
ax2.set_xlabel("Number of clusters (K)")
ax2.set_ylabel("Silhouette score")
ax2.set_title(f"Silhouette score (best K = {best_k})")
plt.tight_layout()
plt.show()

print(f"Selected K = {best_k} (highest silhouette score)")

# %% [markdown]
# ### Fitting and profiling K-means
#
# With K chosen, we fit the final model and then profile each cluster: its size, mean
# nutrient values, dominant Nutri-Score grade, and most common product categories. This
# is what turns an opaque "cluster 2" label into something interpretable like
# "high-saturated-fat, low-carb products — mostly cheese and processed meat, mostly
# grade D/E."

# %%
km, cluster_labels = fit_kmeans(X_pca, k=best_k)
profiles = profile_clusters(df_imputed, cluster_labels, FEATURE_COLS[:9])
cluster_names = label_clusters_heuristically(profiles, FEATURE_COLS[:9])

for i, row in profiles.iterrows():
    print(f"--- Cluster {row['cluster']} ({row['n_products']:,} products) ---")
    print(f"  Profile: {cluster_names[i]}")
    print(f"  Dominant grade: {row['dominant_grade']}")
    print(f"  Grade distribution: {row['grade_distribution']}")
    print(f"  Top categories: {row['top_categories']}")
    print()

# %%
mean_cols = [f"mean_{c}" for c in FEATURE_COLS[:9]]
heat_data = profiles[mean_cols].copy()
heat_data.columns = [c.replace("mean_", "").replace("_100g", "") for c in mean_cols]
heat_data.index = [f"C{c}: {n[:35]}" for c, n in zip(profiles["cluster"], cluster_names)]
heat_z = (heat_data - heat_data.mean()) / heat_data.std()

fig, ax = plt.subplots(figsize=(11, 0.8 * len(profiles) + 2))
sns.heatmap(heat_z, annot=heat_data.round(1), fmt="", cmap="RdYlGn_r", center=0,
            cbar_kws={"label": "Z-score (relative to other clusters)"}, ax=ax)
ax.set_title("Cluster nutrient profiles (annotated with mean values per 100g)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Clusters in PCA space

# %%
plot_df = pd.DataFrame({
    "PC1": X_pca[:, 0], "PC2": X_pca[:, 1],
    "cluster": [f"Cluster {c}: {cluster_names[c]}" for c in cluster_labels],
    "category": df_imputed["categories_en"].values,
    "product_name": df_imputed["product_name"].values,
})
fig = px.scatter(
    plot_df, x="PC1", y="PC2", color="cluster",
    hover_data=["product_name", "category"], opacity=0.55,
    title=f"K-means clusters (K={best_k}) in PCA space",
)
fig.update_traces(marker=dict(size=5))
fig.update_layout(height=550, legend=dict(font=dict(size=9)))
fig.show("png") if PLOTLY_STATIC_FOR_GITHUB else fig.show()

# %% [markdown]
# ### Do unsupervised clusters agree with the Nutri-Score grade?
#
# K-means never saw the Nutri-Score label — it only grouped products by nutrient
# similarity. The crosstab below shows how well the discovered clusters line up with
# the actual grades, which is a useful sanity check: a strong diagonal-ish pattern
# means the clusters have rediscovered something close to the nutritional quality
# signal purely from unsupervised structure.

# %%
crosstab_df = pd.DataFrame({
    "cluster": [f"C{c}" for c in cluster_labels],
    "grade": df_imputed["nutriscore_grade"].values,
})
ct = pd.crosstab(crosstab_df["cluster"], crosstab_df["grade"], normalize="index")
ct = ct.reindex(columns=GRADE_ORDER, fill_value=0)
fig, ax = plt.subplots(figsize=(7, 0.7 * best_k + 2))
sns.heatmap(ct, annot=True, fmt=".0%", cmap="RdYlGn_r", ax=ax,
            cbar_kws={"label": "Share of cluster"})
ax.set_title("Nutri-Score grade composition of each K-means cluster")
ax.set_xlabel("Nutri-Score grade")
ax.set_ylabel("K-means cluster")
plt.tight_layout()
plt.show()
