"""
distributions.py

Defines the statistical marginal distributions for each feature.
Uses truncated normal distributions for continuous variables to prevent biological impossibilities.
"""

import scipy.stats as stats
import logging
from typing import Dict, Any

from config import config

logger = logging.getLogger(__name__)

class FeatureDistributions:
    """Handles the creation of scipy.stats frozen distributions for each feature."""

    def __init__(self):
        pass

    def get_truncated_normal(self, mean: float, std: float, min_val: float, max_val: float) -> Any:
        """
        Creates a frozen scipy.stats.truncnorm distribution.
        Note: scipy's truncnorm requires bounds to be normalized by mean and std.
        """
        a, b = (min_val - mean) / std, (max_val - mean) / std
        return stats.truncnorm(a, b, loc=mean, scale=std)

    def get_distribution(self, feature_name: str, params: Dict[str, float]) -> Any:
        """
        Returns the appropriate frozen distribution for a given feature.
        Currently defaults to Truncated Normal for all continuous features.
        """
        if "mean" not in params or "std" not in params:
            logger.error(f"Missing parameters for feature {feature_name}")
            raise ValueError(f"Feature {feature_name} requires mean and std.")
            
        return self.get_truncated_normal(
            mean=params["mean"],
            std=params["std"],
            min_val=params.get("min", params["mean"] - 4 * params["std"]),
            max_val=params.get("max", params["mean"] + 4 * params["std"])
        )

feature_distributions = FeatureDistributions()