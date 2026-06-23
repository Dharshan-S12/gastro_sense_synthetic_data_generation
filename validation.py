"""
validation.py

Statistical validation of the generated datasets against the expected distributions.
"""

import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
import logging

from config import config

logger = logging.getLogger(__name__)

def validate_datasets(seed_df: pd.DataFrame, final_df: pd.DataFrame) -> bool:
    """
    Compares the 100k generated dataset against the 20k seed dataset using KS-test.
    Returns True if the maximum KS statistic across features is within acceptable limits.
    """
    logger.info("Starting statistical validation...")
    
    continuous_features = [f for f in config.FEATURES if f not in ["FamilyHistory", "Hpylori", "Stage"]]
    
    max_ks_stat = 0.0
    failing_feature = None
    
    for feature in continuous_features:
        stat, p_val = ks_2samp(seed_df[feature], final_df[feature])
        logger.debug(f"KS-Test {feature}: stat={stat:.4f}, p-value={p_val:.4e}")
        
        if stat > max_ks_stat:
            max_ks_stat = stat
            failing_feature = feature
            
    # Typically, KS statistic > 0.1 indicates significant divergence
    threshold = 0.10
    
    logger.info(f"Max KS Statistic: {max_ks_stat:.4f} (Feature: {failing_feature})")
    
    if max_ks_stat > threshold:
        logger.warning(f"Validation FAILED: Divergence too high on feature {failing_feature}")
        return False
        
    logger.info("Validation PASSED: Synthetic dataset closely matches seed distributions.")
    return True