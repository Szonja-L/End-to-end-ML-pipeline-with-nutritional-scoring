"""
make_figures.py
================
Generates all publication-quality static figures for the report/README:
  1. Nutrient distribution overview (sugars, fat, salt by grade)
  2. PCA explained variance (scree plot)
  3. PCA 2D scatter colored by Nutri-Score grade
  4. PCA 2D scatter colored by K-means cluster
  5. K-means elbow + silhouette plot
  6. Cluster nutrient heatmap
  7. Random Forest confusion matrix
  8. Random Forest feature importance
Saves all to ../figures/ as PNG (matplotlib) for the README/static report.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from clean_features import load_raw, clean_dataset, engineer_features, impute_for_modeling
from pca_analysis import prepare_pca_input, run_pca, component_loadings, FEATURE_COLS
from clustering import evaluate_k_range, fit_kmeans, profile_clusters, label_clusters_heuristically
from classifier import (prepare_classification_data, train_random_forest,
                          evaluate_model, feature_importance_table)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
GRADE_COLORS = {"A": "#1e8f4e", "B": "#85bb2f", "C": "#f9c000",
                 "D": "#ee8100", "E": "#e63e11"}
GRADE_ORDER = ["A", "B", "C", "D", "E"]

FIG_DIR = Path(__file__).parent.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)
DATA_DIR = Path(__file__).parent.parent / "data"


def fig_nutrient_distributions(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    nutrients = [("sugars_100g", "Sugars (g/100g)"),
                 ("saturated-fat_100g", "Saturated fat (g/100g)"),
                 ("salt_100g", "Salt (g/100g)")]
    for ax, (col, label) in zip(axes, nutrients):
        plot_df = df[[col, "nutriscore_grade"]].dropna()
        plot_df = plot_df[plot_df[col] < plot_df[col].quantile(0.98)]  # trim extreme tail for readability
        sns.boxplot(data=plot_df, x="nutriscore_grade", y=col, order=GRADE_ORDER,
                    hue="nutriscore_grade", palette=GRADE_COLORS, legend=False, ax=ax, showfliers=False)
        ax.set_xlabel("Nutri-Score grade")
        ax.set_ylabel(label)
        ax.set_title(label)
    fig.suptitle("Nutrient levels by Nutri-Score grade", fontsize=14, y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_nutrient_distributions_by_grade.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_pca_scree(pca_full_ratios):
    cumvar = np.cumsum(pca_full_ratios)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.bar(range(1, len(pca_full_ratios) + 1), pca_full_ratios, alpha=0.6,
            color="#4c72b0", label="Individual")
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Explained variance ratio")
    ax2 = ax1.twinx()
    ax2.plot(range(1, len(cumvar) + 1), cumvar, color="#c44e52", marker="o",
              label="Cumulative")
    ax2.axhline(0.90, color="gray", linestyle="--", linewidth=1)
    ax2.set_ylabel("Cumulative explained variance")
    ax1.set_title("PCA explained variance (scree plot)")
    fig.legend(loc="center right", bbox_to_anchor=(0.95, 0.5))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_pca_scree_plot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_pca_scatter_by_grade(X_pca, grades):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    plot_df = pd.DataFrame({"PC1": X_pca[:, 0], "PC2": X_pca[:, 1], "grade": grades})
    plot_df = plot_df.dropna()
    for g in GRADE_ORDER:
        sub = plot_df[plot_df["grade"] == g]
        ax.scatter(sub["PC1"], sub["PC2"], s=10, alpha=0.45, color=GRADE_COLORS[g], label=g)
    ax.set_xlabel("PC1 (energy density / fat / protein axis)")
    ax.set_ylabel("PC2 (sugar vs. sodium axis)")
    ax.set_title("Products in PCA space, colored by Nutri-Score grade")
    ax.legend(title="Grade", loc="best")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_pca_scatter_by_grade.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_pca_scatter_by_cluster(X_pca, cluster_labels, cluster_names):
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    plot_df = pd.DataFrame({"PC1": X_pca[:, 0], "PC2": X_pca[:, 1], "cluster": cluster_labels})
    palette = sns.color_palette("Set2", n_colors=len(set(cluster_labels)))
    for c in sorted(set(cluster_labels)):
        sub = plot_df[plot_df["cluster"] == c]
        label = f"Cluster {c}: {cluster_names[c]}" if c < len(cluster_names) else f"Cluster {c}"
        ax.scatter(sub["PC1"], sub["PC2"], s=10, alpha=0.5, color=palette[c], label=label)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("K-means clusters in PCA space")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_pca_scatter_by_cluster.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_kmeans_elbow_silhouette(k_eval_df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.plot(k_eval_df["k"], k_eval_df["inertia"], marker="o", color="#4c72b0")
    ax1.set_xlabel("Number of clusters (K)")
    ax1.set_ylabel("Inertia (within-cluster sum of squares)")
    ax1.set_title("Elbow method")

    ax2.plot(k_eval_df["k"], k_eval_df["silhouette"], marker="o", color="#c44e52")
    best_k = k_eval_df.loc[k_eval_df["silhouette"].idxmax(), "k"]
    ax2.axvline(best_k, color="gray", linestyle="--", linewidth=1)
    ax2.set_xlabel("Number of clusters (K)")
    ax2.set_ylabel("Silhouette score")
    ax2.set_title(f"Silhouette score (best K = {int(best_k)})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_kmeans_elbow_silhouette.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_cluster_heatmap(profile_df, nutrient_cols, cluster_names):
    mean_cols = [f"mean_{c}" for c in nutrient_cols]
    heat_data = profile_df[mean_cols].copy()
    heat_data.columns = [c.replace("mean_", "").replace("_100g", "") for c in mean_cols]
    heat_data.index = [f"C{row.cluster}: {cluster_names[i][:30]}" for i, row in
                        zip(range(len(profile_df)), profile_df.itertuples())]
    # z-score columns for comparable color scale across very different nutrient units
    heat_z = (heat_data - heat_data.mean()) / heat_data.std()

    fig, ax = plt.subplots(figsize=(11, 0.7 * len(profile_df) + 2))
    sns.heatmap(heat_z, annot=heat_data.round(1), fmt="", cmap="RdYlGn_r", center=0,
                cbar_kws={"label": "Z-score (relative to other clusters)"}, ax=ax)
    ax.set_title("Cluster nutrient profiles (annotated with mean values per 100g)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_cluster_nutrient_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_confusion_matrix(cm, labels):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=cm, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
    ax.set_xlabel("Predicted grade")
    ax.set_ylabel("True grade")
    ax.set_title("Random Forest: confusion matrix (counts, color = row-normalized)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_feature_importance(importance_df):
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_df = importance_df.sort_values("importance")
    ax.barh(plot_df["feature"], plot_df["importance"], color="#4c72b0")
    ax.set_xlabel("Feature importance (Gini-based)")
    ax.set_title("Random Forest feature importance for Nutri-Score grade prediction")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    print("Loading and cleaning data...")
    df = load_raw(DATA_DIR / "openfoodfacts_sample.csv")
    clean, log = clean_dataset(df)
    feat = engineer_features(clean)
    feat_imputed, medians = impute_for_modeling(feat, FEATURE_COLS)

    print("Figure 1: nutrient distributions by grade...")
    fig_nutrient_distributions(feat)

    print("Running PCA...")
    X_scaled, scaler, cols = prepare_pca_input(feat_imputed)
    from sklearn.decomposition import PCA
    pca_full = PCA().fit(X_scaled)
    pca, X_pca, n_comp = run_pca(X_scaled, variance_threshold=0.90)
    print(f"  -> {n_comp} components explain {pca.explained_variance_ratio_.sum():.1%} variance")

    print("Figure 2: PCA scree plot...")
    fig_pca_scree(pca_full.explained_variance_ratio_)

    print("Figure 3: PCA scatter by grade...")
    fig_pca_scatter_by_grade(X_pca, feat_imputed["nutriscore_grade"].values)

    print("Running K-means (evaluating K=2..10)...")
    k_eval = evaluate_k_range(X_pca, range(2, 11))
    print(k_eval)
    best_k = int(k_eval.loc[k_eval["silhouette"].idxmax(), "k"])
    print(f"  -> best K by silhouette score: {best_k}")

    print("Figure 5: elbow + silhouette plot...")
    fig_kmeans_elbow_silhouette(k_eval)

    km, labels = fit_kmeans(X_pca, k=best_k)
    profiles = profile_clusters(feat_imputed, labels, FEATURE_COLS[:9])
    cluster_names = label_clusters_heuristically(profiles, FEATURE_COLS[:9])
    print("Cluster profiles:")
    print(profiles[["cluster", "n_products", "dominant_grade"]])
    for i, name in enumerate(cluster_names):
        print(f"  Cluster {i}: {name}")

    print("Figure 4: PCA scatter by cluster...")
    fig_pca_scatter_by_cluster(X_pca, labels, cluster_names)

    print("Figure 6: cluster nutrient heatmap...")
    fig_cluster_heatmap(profiles, FEATURE_COLS[:9], cluster_names)

    print("Training classifier...")
    X_train, X_test, y_train, y_test, fcols = prepare_classification_data(feat)
    rf, params = train_random_forest(X_train, y_train, tune=False)
    results = evaluate_model(rf, X_test, y_test)
    print(f"  -> accuracy: {results['accuracy']:.3f}, macro F1: {results['f1_macro']:.3f}")

    print("Figure 7: confusion matrix...")
    fig_confusion_matrix(results["confusion_matrix"], results["labels"])

    print("Figure 8: feature importance...")
    imp_table = feature_importance_table(rf, fcols)
    fig_feature_importance(imp_table)

    print(f"\nAll figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
