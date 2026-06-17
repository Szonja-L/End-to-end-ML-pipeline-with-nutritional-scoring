"""
app.py
======
Streamlit dashboard for exploring the Open Food Facts nutrient dataset,
PCA/K-means clustering results, and the Nutri-Score classifier — including
a live "score a product" tool where a user can enter nutrient values and
get an instant Nutri-Score prediction plus the official formula's grade for
comparison.

Run with:
    streamlit run app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

from clean_features import load_raw, clean_dataset, engineer_features, impute_for_modeling
from pca_analysis import prepare_pca_input, run_pca, component_loadings, FEATURE_COLS
from clustering import evaluate_k_range, fit_kmeans, profile_clusters, label_clusters_heuristically
from classifier import (
    prepare_classification_data, train_random_forest, evaluate_model,
    feature_importance_table, CLASSIFIER_FEATURES
)
from compute_nutriscore import compute_nutriscore

st.set_page_config(page_title="Nutritional Quality Scoring", layout="wide", page_icon="🥗")

GRADE_COLORS = {"A": "#1e8f4e", "B": "#85bb2f", "C": "#f9c000", "D": "#ee8100", "E": "#e63e11"}
GRADE_ORDER = ["A", "B", "C", "D", "E"]
DATA_PATH = Path(__file__).parent / "data" / "openfoodfacts_sample.csv"


@st.cache_data
def load_pipeline_data():
    df_raw = load_raw(DATA_PATH)
    df_clean, log = clean_dataset(df_raw)
    df_feat = engineer_features(df_clean)
    df_imputed, medians = impute_for_modeling(df_feat, FEATURE_COLS)
    return df_raw, df_clean, df_feat, df_imputed, log, medians


@st.cache_resource
def run_pca_kmeans(df_imputed):
    X_scaled, scaler, cols = prepare_pca_input(df_imputed)
    pca, X_pca, n_comp = run_pca(X_scaled, variance_threshold=0.90)
    k_eval = evaluate_k_range(X_pca, range(2, 9))
    best_k = int(k_eval.loc[k_eval["silhouette"].idxmax(), "k"])
    km, labels = fit_kmeans(X_pca, k=best_k)
    profiles = profile_clusters(df_imputed, labels, FEATURE_COLS[:9])
    names = label_clusters_heuristically(profiles, FEATURE_COLS[:9])
    return X_pca, pca, cols, k_eval, best_k, labels, profiles, names


@st.cache_resource
def train_classifier(df_feat):
    X_train, X_test, y_train, y_test, feature_cols = prepare_classification_data(df_feat)
    rf, params = train_random_forest(X_train, y_train, tune=False)
    results = evaluate_model(rf, X_test, y_test)
    importance = feature_importance_table(rf, feature_cols)
    return rf, feature_cols, results, importance


df_raw, df_clean, df_feat, df_imputed, clean_log, medians = load_pipeline_data()
X_pca, pca, pca_cols, k_eval, best_k, cluster_labels, cluster_profiles, cluster_names = run_pca_kmeans(df_imputed)
rf_model, clf_features, clf_results, importance_df = train_classifier(df_feat)

st.title("🥗 Nutritional Quality Scoring")
st.caption(
    "PCA + K-means + Random Forest on an Open Food Facts-style product dataset. "
    "See the README for a note on data sourcing (synthetic, schema-accurate sample)."
)

tab_overview, tab_pca, tab_clusters, tab_classifier, tab_score_it = st.tabs(
    ["📊 Overview", "🔬 PCA", "🧩 Clusters", "🌲 Classifier", "🔢 Score a product"]
)

# ---------------------------------------------------------------------
with tab_overview:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Products", f"{len(df_raw):,}")
    col2.metric("After cleaning", f"{len(df_clean):,}")
    col3.metric("Categories", df_clean["categories_en"].nunique())
    col4.metric("Removed as duplicates/invalid", clean_log["n_before"] - clean_log["n_after"])

    st.subheader("Nutri-Score grade distribution")
    grade_counts = df_clean["nutriscore_grade"].value_counts().reindex(GRADE_ORDER)
    fig = px.bar(
        x=grade_counts.index, y=grade_counts.values,
        color=grade_counts.index, color_discrete_map=GRADE_COLORS,
        labels={"x": "Grade", "y": "Number of products"},
    )
    fig.update_layout(showlegend=False, height=350)
    st.plotly_chart(fig, width='stretch')

    st.subheader("Nutrient levels by grade")
    nutrient_choice = st.selectbox(
        "Nutrient", ["sugars_100g", "saturated-fat_100g", "salt_100g",
                     "energy-kcal_100g", "proteins_100g", "fiber_100g"]
    )
    plot_df = df_feat[[nutrient_choice, "nutriscore_grade"]].dropna()
    plot_df = plot_df[plot_df[nutrient_choice] < plot_df[nutrient_choice].quantile(0.98)]
    fig2 = px.box(
        plot_df, x="nutriscore_grade", y=nutrient_choice, color="nutriscore_grade",
        category_orders={"nutriscore_grade": GRADE_ORDER}, color_discrete_map=GRADE_COLORS,
    )
    fig2.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig2, width='stretch')

    st.subheader("Top product categories")
    top_cats = df_clean["categories_en"].value_counts().head(15)
    fig3 = px.bar(x=top_cats.values, y=top_cats.index, orientation="h",
                   labels={"x": "Number of products", "y": ""})
    fig3.update_layout(height=450, yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig3, width='stretch')

# ---------------------------------------------------------------------
with tab_pca:
    st.subheader(f"PCA: {pca.n_components_} components explain "
                 f"{pca.explained_variance_ratio_.sum():.1%} of variance")

    plot_df = pd.DataFrame({
        "PC1": X_pca[:, 0], "PC2": X_pca[:, 1],
        "grade": df_imputed["nutriscore_grade"].values,
        "product_name": df_imputed["product_name"].values,
        "category": df_imputed["categories_en"].values,
    }).dropna(subset=["grade"])

    fig = px.scatter(
        plot_df, x="PC1", y="PC2", color="grade", color_discrete_map=GRADE_COLORS,
        category_orders={"grade": GRADE_ORDER}, hover_data=["product_name", "category"],
        opacity=0.5, height=550,
    )
    st.plotly_chart(fig, width='stretch')

    st.subheader("What do the components mean?")
    loadings, summary = component_loadings(pca, pca_cols, n_top=5)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**PC1 top features**")
        for feat, weight in summary["PC1"]:
            st.write(f"- {feat}: `{weight:+.3f}`")
    with col2:
        st.markdown("**PC2 top features**")
        for feat, weight in summary["PC2"]:
            st.write(f"- {feat}: `{weight:+.3f}`")

# ---------------------------------------------------------------------
with tab_clusters:
    st.subheader(f"K-means clustering (K={best_k}, chosen by silhouette score)")

    fig_elbow = px.line(k_eval, x="k", y="silhouette", markers=True,
                         title="Silhouette score vs. K")
    fig_elbow.add_vline(x=best_k, line_dash="dash", line_color="gray")
    st.plotly_chart(fig_elbow, width='stretch')

    plot_df = pd.DataFrame({
        "PC1": X_pca[:, 0], "PC2": X_pca[:, 1],
        "cluster": [f"C{c}: {cluster_names[c]}" for c in cluster_labels],
        "product_name": df_imputed["product_name"].values,
    })
    fig = px.scatter(plot_df, x="PC1", y="PC2", color="cluster", opacity=0.5,
                      hover_data=["product_name"], height=550)
    st.plotly_chart(fig, width='stretch')

    st.subheader("Cluster profiles")
    for i, row in cluster_profiles.iterrows():
        with st.expander(f"Cluster {row['cluster']}: {cluster_names[i]} ({row['n_products']:,} products)"):
            st.write(f"**Dominant grade:** {row['dominant_grade']}")
            st.write(f"**Grade distribution:** {row['grade_distribution']}")
            st.write(f"**Top categories:** {row['top_categories']}")

# ---------------------------------------------------------------------
with tab_classifier:
    st.subheader("Random Forest: predicting Nutri-Score grade")
    st.markdown(
        "Trained **without** `fiber_100g` or the fruit/veg/nut estimate — the two "
        "fields most often missing in real submissions — to demonstrate predicting "
        "a grade when the official formula can't be computed directly."
    )
    col1, col2 = st.columns(2)
    col1.metric("Accuracy", f"{clf_results['accuracy']:.1%}")
    col2.metric("Macro F1", f"{clf_results['f1_macro']:.3f}")

    cm = clf_results["confusion_matrix"]
    fig_cm, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=GRADE_ORDER, yticklabels=GRADE_ORDER, ax=ax, cbar=False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    st.pyplot(fig_cm)

    fig_imp = px.bar(importance_df.sort_values("importance"), x="importance", y="feature",
                      orientation="h", title="Feature importance")
    fig_imp.update_layout(height=400)
    st.plotly_chart(fig_imp, width='stretch')

# ---------------------------------------------------------------------
with tab_score_it:
    st.subheader("Score a product")
    st.markdown(
        "Enter nutrient values per 100g and compare the **official Nutri-Score formula** "
        "against the **Random Forest's prediction** (which doesn't use fiber or fruit/veg/nut %)."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        energy_kcal = st.number_input("Energy (kcal/100g)", 0.0, 920.0, 250.0)
        fat = st.number_input("Fat (g/100g)", 0.0, 100.0, 10.0)
        sat_fat = st.number_input("Saturated fat (g/100g)", 0.0, 100.0, 3.0)
    with col2:
        carbs = st.number_input("Carbohydrates (g/100g)", 0.0, 100.0, 30.0)
        sugars = st.number_input("Sugars (g/100g)", 0.0, 100.0, 10.0)
        fiber = st.number_input("Fiber (g/100g)", 0.0, 50.0, 3.0)
    with col3:
        protein = st.number_input("Protein (g/100g)", 0.0, 100.0, 5.0)
        salt = st.number_input("Salt (g/100g)", 0.0, 25.0, 0.8)
        fvn_pct = st.number_input("Fruit/veg/nut content (%)", 0.0, 100.0, 0.0)

    sodium_mg = (salt / 2.5) * 1000
    energy_kj = energy_kcal * 4.184

    score, grade = compute_nutriscore(
        energy_kj=energy_kj, sugars_g=sugars, sat_fat_g=sat_fat, sodium_mg=sodium_mg,
        fiber_g=fiber, protein_g=protein, fvn_pct=fvn_pct, is_beverage=False,
    )

    eps = 1e-6
    rf_input = pd.DataFrame([{
        "energy-kcal_100g": energy_kcal, "fat_100g": fat, "saturated-fat_100g": sat_fat,
        "carbohydrates_100g": carbs, "sugars_100g": sugars, "proteins_100g": protein,
        "salt_100g": salt, "sodium_100g": sodium_mg / 1000,
        "sugar_to_carb_ratio": min(sugars / (carbs + eps), 1),
        "sat_fat_to_fat_ratio": min(sat_fat / (fat + eps), 1),
        "energy_density": energy_kcal / 100.0,
    }])[clf_features]
    rf_pred = rf_model.predict(rf_input)[0]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Official formula")
        st.markdown(
            f"<h1 style='color:{GRADE_COLORS[grade]}'>{grade}</h1>"
            f"<p>Nutri-Score points: {score}</p>", unsafe_allow_html=True
        )
    with col2:
        st.markdown("#### Random Forest prediction (no fiber/FVN used)")
        st.markdown(
            f"<h1 style='color:{GRADE_COLORS[rf_pred]}'>{rf_pred}</h1>",
            unsafe_allow_html=True
        )

    if grade != rf_pred:
        st.info(
            f"The model predicted **{rf_pred}** vs. the official **{grade}** — "
            "this can happen since the model never sees fiber or fruit/veg/nut content, "
            "which the official formula uses directly."
        )
