"""
biological_constraints.py

Applies physiological constraints to synthetic data to ensure clinical plausibility.
Returns a boolean mask of valid patients.
"""

import pandas as pd
import logging

from config import config

logger = logging.getLogger(__name__)

class BiologicalConstraints:
    """Enforces biological rules on generated datasets."""
    
    def __init__(self):
        pass

    def get_valid_mask(self, df: pd.DataFrame) -> pd.Series:
        """
        Applies hard constraints and returns a boolean series where True means the row is valid.
        """
        # Start assuming all are valid
        valid = pd.Series(True, index=df.index)
        
        # Absolute physiological bounds (even wider than stage bounds, just to catch copula anomalies)
        if "Age" in df.columns:
            valid &= df["Age"].between(18, 100)
            
        if "BMI" in df.columns:
            valid &= df["BMI"].between(10, 60)
            
        if "pH" in df.columns:
            valid &= df["pH"].between(4.0, 9.0)
            
        if "SkinTemp" in df.columns:
            valid &= df["SkinTemp"].between(30.0, 42.0)
            
        if "Glucose" in df.columns:
            valid &= df["Glucose"].between(0.0, 10.0)
            
        # Logical Cross-Constraints
        # e.g., if BMI is very low, Glucose shouldn't be extremely high usually, 
        # but for cancer cachexia it might happen. We'll be lenient to avoid over-constraining.
        
        # Check for NaNs
        valid &= df.notna().all(axis=1)
        
        return valid

biological_constraints = BiologicalConstraints()
