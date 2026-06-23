"""
biological_constraints.py

Applies biological rules to synthetic patients.

These rules enforce clinical plausibility and
prevent impossible combinations.
"""

import numpy as np


# =========================================================
# RULE 1
# Stage IV cachexia
# =========================================================

def enforce_stage4_bmi(row):

    if row["Stage"] == 4:

        if row["BMI"] > 22:

            row["BMI"] = np.random.normal(
                loc=18.5,
                scale=2.0
            )

    return row


# =========================================================
# RULE 2
# Advanced inflammation
# =========================================================

def enforce_advanced_inflammation(row):

    if row["Stage"] >= 3:

        row["IL6"] = max(
            row["IL6"],
            30
        )

        row["CRP"] = max(
            row["CRP"],
            40
        )

    return row


# =========================================================
# RULE 3
# Warburg effect
# High lactate → acidic pH
# =========================================================

def enforce_lactate_ph(row):

    if row["Lactate"] > 5:

        row["pH"] = min(
            row["pH"],
            5.8
        )

    return row


# =========================================================
# RULE 4
# Tumor burden consistency
# =========================================================

def enforce_ca19_9_cea(row):

    if row["CA19_9"] > 500:

        row["CEA"] = max(
            row["CEA"],
            15
        )

    return row


# =========================================================
# RULE 5
# IL6 and CRP consistency
# =========================================================

def enforce_il6_crp(row):

    if row["IL6"] > 50:

        row["CRP"] = max(
            row["CRP"],
            20
        )

    return row


# =========================================================
# RULE 6
# Sodium ↔ conductivity
# =========================================================

def enforce_sodium_conductivity(row):

    if row["Sodium"] > 85:

        row["Conductivity"] = max(
            row["Conductivity"],
            4.5
        )

    return row


# =========================================================
# RULE 7
# VOC ↔ lactate
# =========================================================

def enforce_voc_lactate(row):

    if row["VOC"] > 220:

        row["Lactate"] = max(
            row["Lactate"],
            3.0
        )

    return row


# =========================================================
# RULE 8
# Hpylori inflammation
# =========================================================

def enforce_hpylori_effect(row):

    if row["Hpylori"] == 1:

        row["IL6"] *= 1.10
        row["CRP"] *= 1.10

    return row


# =========================================================
# RULE 9
# Stage IV tumor burden
# =========================================================

def enforce_stage4_markers(row):

    if row["Stage"] == 4:

        row["CA19_9"] = max(
            row["CA19_9"],
            500
        )

        row["CEA"] = max(
            row["CEA"],
            20
        )

    return row


# =========================================================
# RULE 10
# Stage III inflammation
# =========================================================

def enforce_stage3_markers(row):

    if row["Stage"] == 3:

        row["IL6"] = max(
            row["IL6"],
            40
        )

        row["CRP"] = max(
            row["CRP"],
            50
        )

    return row


# =========================================================
# MASTER FUNCTION
# =========================================================

def apply_constraints(row):

    row = enforce_stage4_bmi(row)

    row = enforce_advanced_inflammation(row)

    row = enforce_lactate_ph(row)

    row = enforce_ca19_9_cea(row)

    row = enforce_il6_crp(row)

    row = enforce_sodium_conductivity(row)

    row = enforce_voc_lactate(row)

    row = enforce_hpylori_effect(row)

    row = enforce_stage4_markers(row)

    row = enforce_stage3_markers(row)

    return row