"""
classifier.py
==============
Supervised learning: predicts the Nutri-Score letter grade (A-E) from
nutrient features using a Random Forest classifier, with a Logistic
Regression baseline for comparison.

Why this is a meaningful (not circular) ML task even though Nutri-Score
is itself a deterministic formula of the nutrients: in the real OFF
database, a large fraction of products are MISSING the fields needed to
compute Nutri-Score directly (especially fiber and the fruit/veg/nuts
estimate -- see the missingness rates in generate_data.py, which mirror
the real export). A classifier trained on the nutrients that ARE usually
present (energy, fat, sugars, salt, protein -- all <10% missing in
practice) can predict the grade for products where the official formula
can't be evaluated due to incomplete data. That's the realistic use case
this module demonstrates.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, f1_score
)
from sklearn.preprocessing import StandardScaler

# Only nutrients that are reliably present in real OFF data (low
# missingness) -- deliberately EXCLUDES fiber and the fruit/veg/nuts
# estimate, which are >25% and >60% missing respectively in practice.
# This is what makes the prediction task non-trivial and useful.
CLASSIFIER_FEATURES = [
    "energy-kcal_100g", "fat_100g", "saturated-fat_100g",
    "carbohydrates_100g", "sugars_100g", "proteins_100g",
    "salt_100g", "sodium_100g",
    "sugar_to_carb_ratio", "sat_fat_to_fat_ratio", "energy_density",
]


def prepare_classification_data(df, feature_cols=None, target_col="nutriscore_grade",
                                  test_size=0.2, random_state=42):
    feature_cols = feature_cols or CLASSIFIER_FEATURES
    data = df.dropna(subset=[target_col]).copy()

    X = data[feature_cols].copy()
    for col in feature_cols:
        X[col] = X[col].fillna(X[col].median())
    y = data[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, feature_cols


def train_baseline_logreg(X_train, y_train, random_state=42):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    clf = LogisticRegression(max_iter=2000, random_state=random_state)
    clf.fit(X_train_scaled, y_train)
    return clf, scaler


def train_random_forest(X_train, y_train, random_state=42, tune=True):
    """
    Trains a Random Forest. If tune=True, runs a small GridSearchCV over
    n_estimators/max_depth/min_samples_leaf -- kept deliberately small
    (3x3x2 = 18 combos) since this is a portfolio-scale dataset, not a
    production hyperparameter sweep.
    """
    if tune:
        param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 12, 20],
            "min_samples_leaf": [1, 3],
        }
        base = RandomForestClassifier(random_state=random_state, class_weight="balanced")
        search = GridSearchCV(base, param_grid, cv=3, scoring="f1_macro", n_jobs=-1)
        search.fit(X_train, y_train)
        return search.best_estimator_, search.best_params_
    else:
        clf = RandomForestClassifier(
            n_estimators=200, random_state=random_state, class_weight="balanced"
        )
        clf.fit(X_train, y_train)
        return clf, {}


def evaluate_model(model, X_test, y_test, scaler=None, label_order=("A", "B", "C", "D", "E")):
    X_eval = scaler.transform(X_test) if scaler is not None else X_test
    y_pred = model.predict(X_eval)

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=list(label_order))

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_pred": y_pred,
        "labels": label_order,
    }


def feature_importance_table(model, feature_cols):
    importances = model.feature_importances_
    return (
        pd.DataFrame({"feature": feature_cols, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
