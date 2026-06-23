"""
stage_parameters.py

Defines the biological ranges, means, and standard deviations for features across stages.
"""

import logging
from typing import Dict, Any

from config import config

logger = logging.getLogger(__name__)

# Base parameters dictating the marginal distributions for each feature per stage.
# Structure: { Stage: { Feature: {'mean': float, 'std': float, 'min': float, 'max': float} } }
STAGE_PARAMS: Dict[int, Dict[str, Dict[str, float]]] = {
    # Healthy
    0: {
        "Age": {"mean": 45.0, "std": 10.0, "min": 18.0, "max": 90.0},
        "BMI": {"mean": 22.5, "std": 2.5, "min": 18.5, "max": 30.0},
        "pH": {"mean": 7.0, "std": 0.2, "min": 6.0, "max": 8.0},
        "Lactate": {"mean": 10.0, "std": 2.0, "min": 5.0, "max": 20.0},
        "Glucose": {"mean": 0.5, "std": 0.1, "min": 0.1, "max": 1.5},
        "UricAcid": {"mean": 5.0, "std": 1.0, "min": 2.0, "max": 8.0},
        "SkinTemp": {"mean": 36.5, "std": 0.3, "min": 35.5, "max": 37.5},
        "Sodium": {"mean": 40.0, "std": 5.0, "min": 20.0, "max": 80.0},
        "Potassium": {"mean": 10.0, "std": 2.0, "min": 5.0, "max": 20.0},
        "Conductivity": {"mean": 5.0, "std": 1.0, "min": 2.0, "max": 10.0},
        "SweatRate": {"mean": 1.5, "std": 0.5, "min": 0.5, "max": 4.0},
        "VOC": {"mean": 1.0, "std": 0.2, "min": 0.1, "max": 3.0},
        "CA19_9": {"mean": 15.0, "std": 5.0, "min": 0.0, "max": 37.0},
        "CEA": {"mean": 2.5, "std": 1.0, "min": 0.0, "max": 5.0},
        "IL6": {"mean": 2.0, "std": 0.5, "min": 0.0, "max": 5.0},
        "CRP": {"mean": 1.5, "std": 0.5, "min": 0.0, "max": 5.0},
    },
    # Stage I
    1: {
        "Age": {"mean": 50.0, "std": 10.0, "min": 25.0, "max": 90.0},
        "BMI": {"mean": 23.0, "std": 3.0, "min": 18.5, "max": 32.0},
        "pH": {"mean": 6.8, "std": 0.2, "min": 6.0, "max": 7.8},
        "Lactate": {"mean": 12.0, "std": 2.5, "min": 6.0, "max": 25.0},
        "Glucose": {"mean": 0.6, "std": 0.15, "min": 0.2, "max": 1.8},
        "UricAcid": {"mean": 5.5, "std": 1.2, "min": 2.5, "max": 9.0},
        "SkinTemp": {"mean": 36.6, "std": 0.3, "min": 35.5, "max": 37.6},
        "Sodium": {"mean": 42.0, "std": 5.5, "min": 20.0, "max": 85.0},
        "Potassium": {"mean": 11.0, "std": 2.2, "min": 5.0, "max": 22.0},
        "Conductivity": {"mean": 5.5, "std": 1.2, "min": 2.5, "max": 11.0},
        "SweatRate": {"mean": 1.6, "std": 0.5, "min": 0.5, "max": 4.2},
        "VOC": {"mean": 1.5, "std": 0.4, "min": 0.5, "max": 4.0},
        "CA19_9": {"mean": 30.0, "std": 10.0, "min": 5.0, "max": 70.0},
        "CEA": {"mean": 4.5, "std": 1.5, "min": 1.0, "max": 10.0},
        "IL6": {"mean": 4.0, "std": 1.0, "min": 1.0, "max": 8.0},
        "CRP": {"mean": 3.5, "std": 1.0, "min": 0.5, "max": 8.0},
    },
    # Stage II
    2: {
        "Age": {"mean": 55.0, "std": 9.0, "min": 30.0, "max": 90.0},
        "BMI": {"mean": 23.5, "std": 3.5, "min": 17.5, "max": 35.0},
        "pH": {"mean": 6.5, "std": 0.3, "min": 5.8, "max": 7.5},
        "Lactate": {"mean": 15.0, "std": 3.0, "min": 8.0, "max": 30.0},
        "Glucose": {"mean": 0.7, "std": 0.2, "min": 0.3, "max": 2.2},
        "UricAcid": {"mean": 6.5, "std": 1.5, "min": 3.0, "max": 11.0},
        "SkinTemp": {"mean": 36.8, "std": 0.4, "min": 35.8, "max": 37.8},
        "Sodium": {"mean": 45.0, "std": 6.0, "min": 25.0, "max": 90.0},
        "Potassium": {"mean": 12.0, "std": 2.5, "min": 6.0, "max": 25.0},
        "Conductivity": {"mean": 6.0, "std": 1.5, "min": 3.0, "max": 12.0},
        "SweatRate": {"mean": 1.8, "std": 0.6, "min": 0.6, "max": 4.5},
        "VOC": {"mean": 2.5, "std": 0.6, "min": 1.0, "max": 6.0},
        "CA19_9": {"mean": 60.0, "std": 20.0, "min": 20.0, "max": 150.0},
        "CEA": {"mean": 7.0, "std": 2.5, "min": 2.0, "max": 20.0},
        "IL6": {"mean": 6.5, "std": 2.0, "min": 2.0, "max": 15.0},
        "CRP": {"mean": 6.0, "std": 1.5, "min": 2.0, "max": 12.0},
    },
    # Stage III
    3: {
        "Age": {"mean": 60.0, "std": 8.0, "min": 35.0, "max": 90.0},
        "BMI": {"mean": 21.0, "std": 4.0, "min": 16.0, "max": 32.0},
        "pH": {"mean": 6.1, "std": 0.4, "min": 5.2, "max": 7.0},
        "Lactate": {"mean": 20.0, "std": 4.0, "min": 10.0, "max": 40.0},
        "Glucose": {"mean": 0.9, "std": 0.3, "min": 0.4, "max": 3.0},
        "UricAcid": {"mean": 7.5, "std": 2.0, "min": 4.0, "max": 13.0},
        "SkinTemp": {"mean": 37.2, "std": 0.5, "min": 36.0, "max": 38.5},
        "Sodium": {"mean": 50.0, "std": 7.0, "min": 30.0, "max": 100.0},
        "Potassium": {"mean": 13.5, "std": 3.0, "min": 7.0, "max": 30.0},
        "Conductivity": {"mean": 7.5, "std": 2.0, "min": 4.0, "max": 15.0},
        "SweatRate": {"mean": 2.2, "std": 0.8, "min": 0.8, "max": 5.0},
        "VOC": {"mean": 4.0, "std": 1.0, "min": 1.5, "max": 9.0},
        "CA19_9": {"mean": 200.0, "std": 80.0, "min": 50.0, "max": 600.0},
        "CEA": {"mean": 15.0, "std": 6.0, "min": 5.0, "max": 40.0},
        "IL6": {"mean": 12.0, "std": 4.0, "min": 4.0, "max": 30.0},
        "CRP": {"mean": 10.0, "std": 3.0, "min": 4.0, "max": 25.0},
    },
    # Stage IV
    4: {
        "Age": {"mean": 65.0, "std": 7.0, "min": 40.0, "max": 95.0},
        "BMI": {"mean": 18.5, "std": 3.5, "min": 14.0, "max": 28.0}, # Cachexia
        "pH": {"mean": 5.5, "std": 0.5, "min": 4.5, "max": 6.5}, # High acidity
        "Lactate": {"mean": 28.0, "std": 6.0, "min": 15.0, "max": 55.0},
        "Glucose": {"mean": 1.2, "std": 0.4, "min": 0.5, "max": 4.0},
        "UricAcid": {"mean": 9.0, "std": 2.5, "min": 5.0, "max": 15.0},
        "SkinTemp": {"mean": 37.8, "std": 0.6, "min": 36.5, "max": 39.5},
        "Sodium": {"mean": 55.0, "std": 8.0, "min": 35.0, "max": 120.0},
        "Potassium": {"mean": 15.0, "std": 3.5, "min": 8.0, "max": 35.0},
        "Conductivity": {"mean": 9.0, "std": 2.5, "min": 5.0, "max": 20.0},
        "SweatRate": {"mean": 2.8, "std": 1.0, "min": 1.0, "max": 6.0},
        "VOC": {"mean": 6.5, "std": 2.0, "min": 2.5, "max": 15.0},
        "CA19_9": {"mean": 800.0, "std": 300.0, "min": 200.0, "max": 5000.0},
        "CEA": {"mean": 40.0, "std": 15.0, "min": 15.0, "max": 150.0},
        "IL6": {"mean": 25.0, "std": 8.0, "min": 10.0, "max": 80.0},
        "CRP": {"mean": 20.0, "std": 6.0, "min": 8.0, "max": 50.0},
    }
}

# Probabilities for categorical features per stage
CATEGORICAL_PARAMS: Dict[int, Dict[str, float]] = {
    0: {"FamilyHistory": 0.10, "Hpylori": 0.30},
    1: {"FamilyHistory": 0.15, "Hpylori": 0.50},
    2: {"FamilyHistory": 0.20, "Hpylori": 0.65},
    3: {"FamilyHistory": 0.30, "Hpylori": 0.80},
    4: {"FamilyHistory": 0.40, "Hpylori": 0.90},
}

def get_stage_params(stage: int) -> Dict[str, Dict[str, float]]:
    """Retrieve continuous parameters for a specific stage."""
    if stage not in STAGE_PARAMS:
        logger.error(f"Invalid stage requested: {stage}")
        raise ValueError(f"Stage {stage} not defined in STAGE_PARAMS.")
    return STAGE_PARAMS[stage]

def get_categorical_params(stage: int) -> Dict[str, float]:
    """Retrieve probabilities for categorical features for a specific stage."""
    if stage not in CATEGORICAL_PARAMS:
        logger.error(f"Invalid stage requested: {stage}")
        raise ValueError(f"Stage {stage} not defined in CATEGORICAL_PARAMS.")
    return CATEGORICAL_PARAMS[stage]
