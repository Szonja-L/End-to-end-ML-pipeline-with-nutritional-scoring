"""
generate_data.py
=================
Generates a realistic, schema-accurate synthetic sample of the Open Food
Facts product database.

WHY SYNTHETIC DATA: The real Open Food Facts export (~9 GB uncompressed CSV,
~4.6M rows) is distributed via static.openfoodfacts.org, Kaggle, and
HuggingFace -- none of which were reachable from the sandboxed environment
this project was built in (only PyPI/npm/GitHub are network-whitelisted
there). To keep the project runnable end-to-end without a multi-GB manual
download step, this script generates a synthetic sample that:

  1. Uses the EXACT column names and units found in the real OFF CSV export
     (see https://world.openfoodfacts.org/data/data-fields.txt).
  2. Draws nutrient values from category-conditional distributions fitted to
     publicly documented nutrition ranges per food category (cereals, dairy,
     snacks, beverages, etc.), not arbitrary random numbers.
  3. Computes the Nutri-Score label using the real, published FSA-NPS
     algorithm (see compute_nutriscore.py) rather than assigning a random
     grade -- so the label is genuinely a function of the nutrient features,
     same as in the real database.
  4. Injects the same kinds of messiness the real export is notorious for:
     missing nutrients, duplicate-ish near-identical rows, free-text
     category noise, impossible outlier values, inconsistent units.

To run this project on the REAL data instead, download:
    https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz
and point load_data.py at it -- the rest of the pipeline (cleaning, feature
engineering, PCA, K-means, classifier) is written against the real OFF
column schema and needs no changes.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from compute_nutriscore import compute_nutriscore

RNG = np.random.default_rng(42)

N_PRODUCTS = 10_000

# ---------------------------------------------------------------------------
# Category definitions: each food category gets realistic nutrient ranges
# (means / stds) based on published nutrition databases (USDA FoodData
# Central category averages, OFF category pages). This is what makes the
# synthetic data "biologically realistic" rather than uniform noise -- a
# cluster of biscuits and a cluster of vegetables should NOT look alike.
# ---------------------------------------------------------------------------
CATEGORIES = {
    "Biscuits and cakes": dict(
        weight=0.09, is_beverage=False,
        energy=(470, 40), fat=(20, 6), sat_fat=(9, 3), carbs=(62, 8),
        sugars=(32, 9), fiber=(2.5, 1.2), proteins=(6, 2), salt=(0.5, 0.25),
        fvn=(2, 5),
    ),
    "Chocolate and confectionery": dict(
        weight=0.07, is_beverage=False,
        energy=(530, 35), fat=(28, 8), sat_fat=(16, 5), carbs=(56, 10),
        sugars=(48, 10), fiber=(3, 2), proteins=(6, 2.5), salt=(0.15, 0.1),
        fvn=(0, 2),
    ),
    "Breakfast cereals": dict(
        weight=0.06, is_beverage=False,
        energy=(380, 30), fat=(6, 3), sat_fat=(1.2, 0.8), carbs=(75, 8),
        sugars=(18, 10), fiber=(6, 3), proteins=(8, 2.5), salt=(0.7, 0.3),
        fvn=(1, 3),
    ),
    "Salty snacks": dict(
        weight=0.07, is_beverage=False,
        energy=(530, 30), fat=(30, 6), sat_fat=(4, 2), carbs=(52, 6),
        sugars=(2.5, 1.5), fiber=(4, 1.5), proteins=(7, 1.5), salt=(1.4, 0.4),
        fvn=(0, 1),
    ),
    "Cheese": dict(
        weight=0.06, is_beverage=False,
        energy=(350, 50), fat=(28, 7), sat_fat=(18, 5), carbs=(1.5, 1.5),
        sugars=(0.5, 0.5), fiber=(0, 0.1), proteins=(23, 4), salt=(1.3, 0.5),
        fvn=(0, 0),
    ),
    "Yogurts and dairy desserts": dict(
        weight=0.07, is_beverage=False,
        energy=(450, 120), fat=(3.5, 2.5), sat_fat=(2.2, 1.5), carbs=(13, 5),
        sugars=(11, 5), fiber=(0.3, 0.3), proteins=(4.5, 1.5), salt=(0.1, 0.05),
        fvn=(0, 3),
    ),
    "Bread and bakery": dict(
        weight=0.07, is_beverage=False,
        energy=(265, 30), fat=(3.5, 2), sat_fat=(0.8, 0.6), carbs=(48, 6),
        sugars=(4, 2.5), fiber=(4.5, 2), proteins=(8, 2), salt=(1.0, 0.3),
        fvn=(0, 1),
    ),
    "Prepared meals": dict(
        weight=0.08, is_beverage=False,
        energy=(165, 35), fat=(8, 4), sat_fat=(3, 1.8), carbs=(15, 6),
        sugars=(3, 2), fiber=(2, 1), proteins=(8, 3), salt=(0.8, 0.3),
        fvn=(10, 15),
    ),
    "Processed meat and charcuterie": dict(
        weight=0.05, is_beverage=False,
        energy=(320, 50), fat=(22, 7), sat_fat=(8, 3), carbs=(2, 2),
        sugars=(1, 1), fiber=(0.2, 0.3), proteins=(18, 4), salt=(2.0, 0.6),
        fvn=(0, 0),
    ),
    "Fresh vegetables and legumes": dict(
        weight=0.05, is_beverage=False,
        energy=(180, 80), fat=(0.5, 0.6), sat_fat=(0.1, 0.15), carbs=(8, 5),
        sugars=(3, 2.5), fiber=(3.5, 1.5), proteins=(2.5, 1.5), salt=(0.05, 0.05),
        fvn=(85, 12),
    ),
    "Fresh fruit and fruit products": dict(
        weight=0.05, is_beverage=False,
        energy=(220, 70), fat=(0.3, 0.4), sat_fat=(0.05, 0.08), carbs=(15, 5),
        sugars=(13, 5), fiber=(2.2, 1), proteins=(0.8, 0.6), salt=(0.01, 0.02),
        fvn=(90, 10),
    ),
    "Nuts and seeds": dict(
        weight=0.03, is_beverage=False,
        energy=(600, 40), fat=(50, 8), sat_fat=(8, 4), carbs=(16, 6),
        sugars=(4, 3), fiber=(8, 3), proteins=(20, 5), salt=(0.3, 0.4),
        fvn=(0, 0),
    ),
    "Sodas and soft drinks": dict(
        weight=0.06, is_beverage=True,
        energy=(180, 30), fat=(0, 0.1), sat_fat=(0, 0.05), carbs=(10.5, 1.5),
        sugars=(10.5, 1.8), fiber=(0, 0.05), proteins=(0, 0.1), salt=(0.02, 0.02),
        fvn=(0, 0),
    ),
    "Fruit juices and nectars": dict(
        weight=0.04, is_beverage=True,
        energy=(190, 25), fat=(0.1, 0.1), sat_fat=(0, 0.05), carbs=(10.5, 2),
        sugars=(9.5, 2), fiber=(0.3, 0.3), proteins=(0.5, 0.3), salt=(0.01, 0.01),
        fvn=(50, 10),
    ),
    "Waters and flavored waters": dict(
        weight=0.03, is_beverage=True,
        energy=(5, 8), fat=(0, 0.02), sat_fat=(0, 0.01), carbs=(0.5, 0.8),
        sugars=(0.3, 0.6), fiber=(0, 0), proteins=(0, 0.02), salt=(0.005, 0.005),
        fvn=(0, 0),
    ),
    "Plant-based dairy alternatives": dict(
        weight=0.02, is_beverage=False,
        energy=(50, 15), fat=(2.5, 1.5), sat_fat=(0.4, 0.3), carbs=(5, 3),
        sugars=(3, 2.5), fiber=(0.5, 0.4), proteins=(3, 1.5), salt=(0.1, 0.05),
        fvn=(0, 1),
    ),
}

cat_names = list(CATEGORIES.keys())
cat_weights = np.array([CATEGORIES[c]["weight"] for c in cat_names])
cat_weights = cat_weights / cat_weights.sum()

COUNTRIES = ["France", "Germany", "United States", "United Kingdom", "Spain",
             "Italy", "Netherlands", "Belgium", "Switzerland", "Poland",
             "Canada", "Australia"]
country_weights = np.array([0.22, 0.13, 0.12, 0.09, 0.08, 0.07, 0.06, 0.05,
                             0.04, 0.04, 0.05, 0.05])
country_weights = country_weights / country_weights.sum()

BRAND_POOL = [
    "Nestle", "Danone", "Unilever", "Kraft Heinz", "Mondelez", "PepsiCo",
    "Coca-Cola", "General Mills", "Kellogg's", "Ferrero", "Lindt", "Barilla",
    "Carrefour", "Lidl", "Auchan", "Tesco", "Migros", "Albert Heijn",
    "Store Brand", "Bio Village", "Nature's Path", "Alpro", "Activia",
]

NAME_TEMPLATES = {
    "Biscuits and cakes": ["{b} Chocolate Chip Cookies", "{b} Butter Biscuits",
                            "{b} Sponge Cake", "{b} Digestive Biscuits"],
    "Chocolate and confectionery": ["{b} Dark Chocolate Bar", "{b} Milk Chocolate",
                                     "{b} Chocolate Pralines", "{b} Caramel Candies"],
    "Breakfast cereals": ["{b} Corn Flakes", "{b} Muesli", "{b} Granola",
                           "{b} Bran Flakes"],
    "Salty snacks": ["{b} Salted Potato Chips", "{b} Tortilla Chips",
                      "{b} Pretzel Sticks", "{b} Roasted Peanuts"],
    "Cheese": ["{b} Cheddar", "{b} Camembert", "{b} Mozzarella", "{b} Gouda"],
    "Yogurts and dairy desserts": ["{b} Natural Yogurt", "{b} Strawberry Yogurt",
                                    "{b} Greek Style Yogurt", "{b} Chocolate Mousse"],
    "Bread and bakery": ["{b} Wholemeal Bread", "{b} White Bread",
                          "{b} Baguette", "{b} Multigrain Rolls"],
    "Prepared meals": ["{b} Chicken Curry Ready Meal", "{b} Vegetable Lasagna",
                        "{b} Beef Bolognese", "{b} Vegetable Soup"],
    "Processed meat and charcuterie": ["{b} Smoked Ham", "{b} Salami",
                                        "{b} Chicken Sausages", "{b} Bacon"],
    "Fresh vegetables and legumes": ["{b} Frozen Peas", "{b} Canned Chickpeas",
                                      "{b} Green Beans", "{b} Lentils"],
    "Fresh fruit and fruit products": ["{b} Fruit Compote", "{b} Applesauce",
                                        "{b} Mixed Fruit Cup", "{b} Dried Apricots"],
    "Nuts and seeds": ["{b} Roasted Almonds", "{b} Mixed Nuts",
                        "{b} Sunflower Seeds", "{b} Cashew Nuts"],
    "Sodas and soft drinks": ["{b} Cola", "{b} Lemon Soda", "{b} Orange Soda",
                               "{b} Tonic Water"],
    "Fruit juices and nectars": ["{b} Orange Juice", "{b} Apple Juice",
                                  "{b} Multifruit Nectar", "{b} Tomato Juice"],
    "Waters and flavored waters": ["{b} Still Mineral Water",
                                    "{b} Sparkling Water", "{b} Lemon Flavored Water"],
    "Plant-based dairy alternatives": ["{b} Oat Drink", "{b} Soy Milk",
                                        "{b} Almond Drink", "{b} Coconut Yogurt Alt"],
}


def sample_nutrient(mean, std, rng, lower=0.0, upper=None):
    val = rng.normal(mean, std)
    val = max(val, lower)
    if upper is not None:
        val = min(val, upper)
    return val


def generate_products(n=N_PRODUCTS, seed=42):
    rng = np.random.default_rng(seed)
    rows = []

    for i in range(n):
        cat = rng.choice(cat_names, p=cat_weights)
        spec = CATEGORIES[cat]

        energy_kcal = sample_nutrient(spec["energy"][0], spec["energy"][1], rng, lower=0)
        fat = sample_nutrient(spec["fat"][0], spec["fat"][1], rng, lower=0, upper=100)
        sat_fat = sample_nutrient(spec["sat_fat"][0], spec["sat_fat"][1], rng, lower=0)
        sat_fat = min(sat_fat, fat)  # sat fat can never exceed total fat
        carbs = sample_nutrient(spec["carbs"][0], spec["carbs"][1], rng, lower=0, upper=100)
        sugars = sample_nutrient(spec["sugars"][0], spec["sugars"][1], rng, lower=0)
        sugars = min(sugars, carbs)  # sugars can never exceed total carbohydrates
        fiber = sample_nutrient(spec["fiber"][0], spec["fiber"][1], rng, lower=0, upper=50)
        proteins = sample_nutrient(spec["proteins"][0], spec["proteins"][1], rng, lower=0, upper=100)
        salt = sample_nutrient(spec["salt"][0], spec["salt"][1], rng, lower=0, upper=20)
        fvn_pct = sample_nutrient(spec["fvn"][0], spec["fvn"][1], rng, lower=0, upper=100)

        # macro consistency check: cap total macros near realistic bounds
        if fat + carbs + proteins > 100:
            scale = 95 / (fat + carbs + proteins)
            fat, carbs, proteins = fat * scale, carbs * scale, proteins * scale

        brand = rng.choice(BRAND_POOL)
        name_template = rng.choice(NAME_TEMPLATES[cat])
        product_name = name_template.format(b=brand)
        country = rng.choice(COUNTRIES, p=country_weights)

        rows.append({
            "code": f"{rng.integers(1000000000000, 9999999999999)}",
            "product_name": product_name,
            "brands": brand,
            "categories_en": cat,
            "countries_en": country,
            "energy-kcal_100g": round(energy_kcal, 1),
            "energy_100g": round(energy_kcal * 4.184, 1),  # kJ
            "fat_100g": round(fat, 2),
            "saturated-fat_100g": round(sat_fat, 2),
            "carbohydrates_100g": round(carbs, 2),
            "sugars_100g": round(sugars, 2),
            "fiber_100g": round(fiber, 2),
            "proteins_100g": round(proteins, 2),
            "salt_100g": round(salt, 3),
            "sodium_100g": round(salt / 2.5, 4),  # salt = sodium * 2.5
            "fruits-vegetables-nuts-estimate-from-ingredients_100g": round(fvn_pct, 1),
            "is_beverage": spec["is_beverage"],
        })

    df = pd.DataFrame(rows)
    return df


def inject_messiness(df, rng):
    """Replicates the real OFF export's known data-quality issues."""
    df = df.copy()
    n = len(df)

    # 1. Missing values -- OFF nutrient fields are frequently blank.
    #    Different fields have different missingness rates, mirroring reality.
    missing_rates = {
        "energy-kcal_100g": 0.04, "energy_100g": 0.03, "fat_100g": 0.05,
        "saturated-fat_100g": 0.09, "carbohydrates_100g": 0.05,
        "sugars_100g": 0.08, "fiber_100g": 0.28, "proteins_100g": 0.05,
        "salt_100g": 0.07, "sodium_100g": 0.10,
        "fruits-vegetables-nuts-estimate-from-ingredients_100g": 0.62,
        "brands": 0.06, "categories_en": 0.03, "countries_en": 0.02,
    }
    for col, rate in missing_rates.items():
        mask = rng.random(n) < rate
        df.loc[mask, col] = np.nan

    # 2. Outlier / data-entry-error rows -- unit confusion (g vs mg/kg),
    #    decimal point slips, copy-paste errors. ~1.5% of rows.
    outlier_idx = rng.choice(n, size=int(n * 0.015), replace=False)
    for idx in outlier_idx:
        field = rng.choice(["energy-kcal_100g", "sugars_100g", "salt_100g", "fat_100g"])
        df.loc[idx, field] = df.loc[idx, field] * rng.choice([10, 100, 0.01])

    # 3. Duplicate-ish rows: same product re-submitted with tiny variations
    #    (very common in OFF since many contributors scan the same barcode).
    dup_idx = rng.choice(n, size=int(n * 0.02), replace=False)
    dup_rows = df.loc[dup_idx].copy()
    for col in ["sugars_100g", "fat_100g", "energy-kcal_100g"]:
        noise = rng.normal(0, 0.5, size=len(dup_rows))
        dup_rows[col] = (dup_rows[col] + noise).clip(lower=0)
    dup_rows["code"] = [f"{rng.integers(1000000000000, 9999999999999)}" for _ in range(len(dup_rows))]
    df = pd.concat([df, dup_rows], ignore_index=True)

    # 4. Free-text category noise -- inconsistent capitalization / trailing
    #    whitespace / language mixing, exactly as in the real export.
    noisy_idx = rng.choice(len(df), size=int(len(df) * 0.05), replace=False)
    for idx in noisy_idx:
        cat_val = df.loc[idx, "categories_en"]
        if pd.notna(cat_val):
            choice = rng.integers(0, 3)
            if choice == 0:
                df.loc[idx, "categories_en"] = cat_val.upper()
            elif choice == 1:
                df.loc[idx, "categories_en"] = f" {cat_val} "
            else:
                df.loc[idx, "categories_en"] = cat_val.lower()

    return df.reset_index(drop=True)


def main():
    out_dir = Path(__file__).parent.parent / "data"
    out_dir.mkdir(exist_ok=True)

    print(f"Generating {N_PRODUCTS:,} synthetic products across {len(CATEGORIES)} categories...")
    df = generate_products(N_PRODUCTS, seed=42)

    print("Computing Nutri-Score labels from nutrient values (FSA-NPS algorithm)...")
    nutriscore_results = df.apply(
        lambda row: compute_nutriscore(
            energy_kj=row["energy_100g"],
            sugars_g=row["sugars_100g"],
            sat_fat_g=row["saturated-fat_100g"],
            sodium_mg=row["sodium_100g"] * 1000,
            fiber_g=row["fiber_100g"],
            protein_g=row["proteins_100g"],
            fvn_pct=row["fruits-vegetables-nuts-estimate-from-ingredients_100g"],
            is_beverage=row["is_beverage"],
        ),
        axis=1,
    )
    df["nutriscore_score"] = [r[0] for r in nutriscore_results]
    df["nutriscore_grade"] = [r[1] for r in nutriscore_results]
    df = df.drop(columns=["is_beverage"])  # internal helper col, not in real OFF export

    print("Injecting realistic missingness, outliers, and duplicates...")
    df = inject_messiness(df, RNG)

    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)  # shuffle

    out_path = out_dir / "openfoodfacts_sample.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df):,} rows x {df.shape[1]} columns -> {out_path}")
    print("\nGrade distribution:")
    print(df["nutriscore_grade"].value_counts(dropna=False).sort_index())


if __name__ == "__main__":
    main()
