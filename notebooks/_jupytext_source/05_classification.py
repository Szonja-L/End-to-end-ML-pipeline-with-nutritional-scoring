# %% [markdown]
# ## 6. Supervised Classification — Predicting Nutri-Score Grade
#
# ### Why this isn't a circular task
#
# Nutri-Score is *itself* a deterministic formula of nutrient values — so why train a
# model to predict something we could just calculate? Because in the real database
# (and reflected in our missingness chart in Section 1), **fiber is missing in ~28% of
# products and the fruit/vegetable/nut estimate is missing in ~60%+** — both of which
# the official formula needs. When those fields are absent, OFF simply can't display a
# grade for that product, even though it might have full energy/fat/sugar/salt/protein
# data.
#
# This section trains a classifier on **only the nutrients that are reliably present**
# (energy, fat, saturated fat, carbohydrates, sugars, protein, salt, sodium, plus a
# couple of derived ratios) — deliberately *excluding* fiber and the fruit/veg/nut
# estimate — to see how well grade can be predicted without the two fields the formula
# actually requires. A strong result here is a genuinely useful capability: it would
# let a real product database estimate quality grades for incomplete entries.

# %%
print("Features used by the classifier (excludes fiber & fruit/veg/nut estimate):")
for f in CLASSIFIER_FEATURES:
    print(f"  - {f}")

X_train, X_test, y_train, y_test, feature_cols = prepare_classification_data(df_feat)
print(f"\nTrain set: {X_train.shape[0]:,} products")
print(f"Test set:  {X_test.shape[0]:,} products")
print(f"\nTrain grade distribution:\n{y_train.value_counts(normalize=True).round(3)}")

# %% [markdown]
# ### Baseline: Logistic Regression
#
# A simple linear baseline establishes a floor for what a more flexible model (Random
# Forest) needs to beat. Logistic regression also gives an easily interpretable
# starting point — its coefficients tell us the direction (not just magnitude) of each
# feature's effect, which a Random Forest's feature importances don't.

# %%
logreg, logreg_scaler = train_baseline_logreg(X_train, y_train)
logreg_results = evaluate_model(logreg, X_test, y_test, scaler=logreg_scaler)
print(f"Logistic Regression — accuracy: {logreg_results['accuracy']:.3f}, "
      f"macro F1: {logreg_results['f1_macro']:.3f}")

# %% [markdown]
# ### Random Forest (with small hyperparameter search)
#
# Random Forests handle the nonlinear thresholds in the Nutri-Score formula (e.g.
# "every 4.5g of sugar crosses another point boundary") far better than a linear model,
# and don't require feature scaling. A small grid search tunes `n_estimators`,
# `max_depth`, and `min_samples_leaf` via 3-fold cross-validation, optimizing for macro
# F1 (not accuracy) since we care about getting the rarer grades — particularly B,
# the smallest class — right too, not just the dominant E class.

# %%
rf, best_params = train_random_forest(X_train, y_train, tune=True)
print(f"Best hyperparameters: {best_params}")

rf_results = evaluate_model(rf, X_test, y_test)
print(f"\nRandom Forest — accuracy: {rf_results['accuracy']:.3f}, "
      f"macro F1: {rf_results['f1_macro']:.3f}")

# %%
print("Per-class performance:\n")
report_df = pd.DataFrame(rf_results["classification_report"]).T
report_df.loc[GRADE_ORDER + ["accuracy", "macro avg", "weighted avg"]].round(3)

# %% [markdown]
# ### Confusion matrix
#
# Where does the model actually go wrong? The key thing to check is whether errors are
# "close" (confusing a B for a C) or "far" (confusing an A for an E) — close errors are
# far less concerning, since they reflect genuine ambiguity near a grade boundary
# rather than the model fundamentally misunderstanding the nutrient profile.

# %%
cm = rf_results["confusion_matrix"]
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=GRADE_ORDER, yticklabels=GRADE_ORDER, ax=ax, cbar=False)
ax.set_xlabel("Predicted grade")
ax.set_ylabel("True grade")
ax.set_title("Random Forest: confusion matrix")
plt.tight_layout()
plt.show()

# %% [markdown]
# As the matrix shows, almost all misclassifications land on an *adjacent* grade
# (e.g. true B predicted as A or C), and grade B is the hardest to get right — which
# makes sense: B sits in a narrow score band between A and C, and without fiber/protein
# detail to help separate it, it's the grade most easily confused with its neighbors.
# Errors that jump multiple grades (A predicted as D/E, or vice versa) are rare.

# %% [markdown]
# ### Feature importance
#
# Which nutrients does the Random Forest rely on most to predict the grade?

# %%
importance_df = feature_importance_table(rf, feature_cols)
fig, ax = plt.subplots(figsize=(8, 5))
plot_df = importance_df.sort_values("importance")
ax.barh(plot_df["feature"], plot_df["importance"], color="#4c72b0")
ax.set_xlabel("Feature importance (Gini-based)")
ax.set_title("Random Forest feature importance")
plt.tight_layout()
plt.show()

importance_df

# %% [markdown]
# Saturated fat, total fat, and energy density dominate — consistent with the official
# formula, where energy and saturated fat are two of the four "negative" components
# directly scored, and overall fat correlates strongly with both.

# %% [markdown]
# ## 7. Summary
#
# | Stage | Method | Result |
# |---|---|---|
# | Dimensionality reduction | PCA | 11 nutrient features → 7 components, 92% variance explained |
# | Clustering | K-means | K=4 selected by silhouette score; clusters map cleanly onto recognizable food groups (fresh/low-everything, fiber-rich carbs, protein/fat-heavy, sugar+fat-heavy) |
# | Classification | Random Forest | ~83% accuracy / 0.80 macro-F1 predicting Nutri-Score grade *without* the two fields (fiber, fruit-veg-nut %) the official formula requires |
#
# **Key takeaways:**
# - PCA recovers two intuitive, interpretable axes: an "energy density" axis (PC1) and
#   a "sweet vs. salty" axis (PC2), without being told anything about food categories.
# - K-means clusters (found with zero label information) align well with both the
#   actual Nutri-Score grade distribution and recognizable food categories — strong
#   evidence the nutrient feature space genuinely encodes nutritional quality, not just
#   noise.
# - A Random Forest can recover most of the Nutri-Score signal from a reduced feature
#   set, which is directly useful for grading the large fraction of real-world products
#   with incomplete nutrition labels.
#
# **Limitations & next steps:**
# - This implementation uses the classic (pre-2023) Nutri-Score formula; the current
#   production formula uses category-specific tables (separate rules for beverages,
#   cheeses, and added fats) that would need a fuller reference dataset to reproduce
#   exactly.
# - Built and validated on a schema-accurate synthetic sample; rerunning on the real
#   ~4.6M-row export (see README) would be the natural next validation step and should
#   only require changing the `DATA_PATH` constant.
# - The classifier doesn't use any text features from `product_name` or free-text
#   ingredient lists — incorporating those (e.g. via the project 4 NLP pipeline this
#   project is designed to feed into) could likely close some of the remaining gap on
#   the hardest grade, B.
