"""
gaussian_copula_generator.py

Implements a Gaussian Copula to generate correlated continuous features
based on pre-defined marginal distributions and a covariance matrix.
"""

import numpy as np
import scipy.stats as stats
import pandas as pd
import logging
from typing import List, Dict

from config import config
from covariance_matrix import BASE_CORRELATION_MATRIX
from distributions import feature_distributions
from stage_parameters import get_stage_params

logger = logging.getLogger(__name__)

class GaussianCopulaGenerator:
    """Generates continuous variables using a Gaussian Copula per stage."""
    
    def __init__(self, seed: int = None):
        self.rng = np.random.default_rng(seed if seed is not None else config.SEED)
        
        # Continuous features are those not handled by the Bayesian Network
        self.continuous_features = [f for f in config.FEATURES if f not in ["Age", "FamilyHistory", "Hpylori"]]
        
        # Filter correlation matrix to only continuous features
        idx = [config.FEATURES.index(f) for f in self.continuous_features]
        self.corr_matrix = BASE_CORRELATION_MATRIX[np.ix_(idx, idx)]
        
    def generate_for_stage(self, stage: int, n: int) -> pd.DataFrame:
        """Generate `n` samples for the given `stage`."""
        if n == 0:
            return pd.DataFrame(columns=self.continuous_features)
            
        stage_params = get_stage_params(stage)
        
        # 1. Sample from Multivariate Normal Z ~ N(0, R)
        mean_zero = np.zeros(len(self.continuous_features))
        try:
            Z = self.rng.multivariate_normal(mean_zero, self.corr_matrix, size=n)
        except ValueError as e:
            logger.error(f"Covariance matrix invalid for MVN: {e}")
            raise
            
        # 2. Transform to Uniform U = Phi(Z)
        U = stats.norm.cdf(Z)
        
        # Clip to avoid exact 0 or 1 which causes infinity in ppf
        U = np.clip(U, 1e-6, 1 - 1e-6)
        
        # 3. Apply inverse CDF (ppf) of marginals X = F^-1(U)
        samples = {}
        for i, feature in enumerate(self.continuous_features):
            dist = feature_distributions.get_distribution(feature, stage_params[feature])
            samples[feature] = dist.ppf(U[:, i])
            
        return pd.DataFrame(samples)

copula_generator = GaussianCopulaGenerator()