"""
compute_nutriscore.py
======================
Implements the Nutri-Score nutritional grading algorithm (FSA-NPS, the
classic 2017 formula used by Open Food Facts since 2014 and still the
most widely documented and reproducible version).

Reference: Santé publique France Nutri-Score technical documentation;
the "A points minus C points, with protein-cap rule" formulation is
described in the official Nutri-Score formula page:
https://world.openfoodfacts.org/nutriscore-formula

Note: at the end of 2023 Nutri-Score moved to a revised, category-specific
algorithm (separate point tables for beverages, cheeses, and added fats,
plus a sweetener penalty for drinks). That revision requires a large set
of category-specific lookup tables that are not fully published in a
single reusable spec. This project implements the classic, fully-specified
formula, which is what the overwhelming majority of public OFF tutorials,
papers, and student projects use, and is what makes a from-scratch,
auditable implementation possible. This choice is documented here and in
the README rather than silently assumed.

The algorithm:
  A-points (bad nutrients, 0-10 each): energy, saturated fat, sugars, sodium
  C-points (good nutrients):
      fruit/veg/nuts %  (0-5 or 0-10 for beverages)
      fiber              (0-5)
      protein            (0-5 or 0-7, EXCLUDED if A-points >= 11 and FVN < 5)
  score = sum(A) - sum(C)
  grade thresholds differ for solid foods vs. beverages.
"""

import numpy as np


def _points_from_thresholds(value, thresholds):
    """Generic helper: count how many thresholds a value exceeds (0..len)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0
    pts = 0
    for t in thresholds:
        if value > t:
            pts += 1
    return pts


# --- Solid food thresholds (per 100g) ---
ENERGY_KJ_THRESHOLDS = [335, 670, 1005, 1340, 1675, 2010, 2345, 2680, 3015, 3350]
SAT_FAT_THRESHOLDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
SUGARS_THRESHOLDS = [4.5, 9, 13.5, 18, 22.5, 27, 31, 36, 40, 45]
SODIUM_MG_THRESHOLDS = [90, 180, 270, 360, 450, 540, 630, 720, 810, 900]

FVN_THRESHOLDS_SOLID = [40, 60, 80]  # -> 0,1,2,5 pts roughly (simplified 4-step)
FIBER_THRESHOLDS = [0.9, 1.9, 2.8, 3.7, 4.7]  # g, 0-5 pts

# --- Beverage thresholds (per 100ml, stricter) ---
ENERGY_KJ_THRESHOLDS_BEV = [30, 90, 150, 210, 240, 270, 300, 330, 360, 390]
SUGARS_THRESHOLDS_BEV = [0.5, 2, 3.5, 5, 6, 7, 8, 9, 10, 11]
FVN_THRESHOLDS_BEV = [40, 60, 80]


def _fvn_points(fvn_pct, is_beverage):
    if fvn_pct is None or (isinstance(fvn_pct, float) and np.isnan(fvn_pct)):
        fvn_pct = 0
    if is_beverage:
        if fvn_pct > 80:
            return 10
        elif fvn_pct > 60:
            return 4
        elif fvn_pct > 40:
            return 2
        return 0
    else:
        if fvn_pct > 80:
            return 5
        elif fvn_pct > 60:
            return 2
        elif fvn_pct > 40:
            return 1
        return 0


def _protein_points(protein_g, is_beverage):
    if protein_g is None or (isinstance(protein_g, float) and np.isnan(protein_g)):
        return 0
    if is_beverage:
        thresholds = [1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0]
    else:
        thresholds = [1.6, 3.2, 4.8, 6.4, 8.0]
    return _points_from_thresholds(protein_g, thresholds)


def compute_nutriscore(energy_kj, sugars_g, sat_fat_g, sodium_mg, fiber_g,
                        protein_g, fvn_pct, is_beverage=False):
    """
    Returns (score: int, grade: str) following the classic FSA-NPS formula.
    All nutrient inputs are per 100g (or per 100ml for beverages, with the
    is_beverage flag selecting the stricter beverage threshold tables).
    Missing inputs (NaN/None) are treated as 0 points for that component,
    matching how Open Food Facts handles incomplete submissions.
    """
    energy_pts = _points_from_thresholds(
        energy_kj, ENERGY_KJ_THRESHOLDS_BEV if is_beverage else ENERGY_KJ_THRESHOLDS
    )
    sat_fat_pts = _points_from_thresholds(sat_fat_g, SAT_FAT_THRESHOLDS)
    sugars_pts = _points_from_thresholds(
        sugars_g, SUGARS_THRESHOLDS_BEV if is_beverage else SUGARS_THRESHOLDS
    )
    sodium_pts = _points_from_thresholds(sodium_mg, SODIUM_MG_THRESHOLDS)

    a_points = energy_pts + sat_fat_pts + sugars_pts + sodium_pts

    fvn_pts = _fvn_points(fvn_pct, is_beverage)
    fiber_pts = _points_from_thresholds(fiber_g, FIBER_THRESHOLDS)
    protein_pts = _protein_points(protein_g, is_beverage)

    fvn_value = 0 if (fvn_pct is None or (isinstance(fvn_pct, float) and np.isnan(fvn_pct))) else fvn_pct

    # Protein-cap rule: if A-points >= 11 and FVN content < 5%, protein
    # points are excluded (prevents e.g. salty processed meats from
    # offsetting a bad score purely via protein content).
    if a_points >= 11 and fvn_value < 5 and not is_beverage:
        c_points = fvn_pts + fiber_pts
    else:
        c_points = fvn_pts + fiber_pts + protein_pts

    score = a_points - c_points

    if is_beverage:
        if fvn_value >= 80 and energy_kj is not None and energy_kj <= 5:
            grade = "A"  # plain/mineral water carve-out
        elif score <= 1:
            grade = "B"
        elif score <= 5:
            grade = "C"
        elif score <= 9:
            grade = "D"
        else:
            grade = "E"
    else:
        if score <= -1:
            grade = "A"
        elif score <= 2:
            grade = "B"
        elif score <= 10:
            grade = "C"
        elif score <= 18:
            grade = "D"
        else:
            grade = "E"

    return int(score), grade
