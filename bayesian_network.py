"""
bayesian_network.py

Models the causal dependencies between Age, Family History, H. Pylori, and Cancer Stage.
Provides a forward sampler to generate the categorical base for each patient.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, Any

from config import config

logger = logging.getLogger(__name__)

class BayesianNetworkSampler:
    """
    Simulates forward sampling of a Bayesian Network:
    Age -> Hpylori -> Stage
    FamilyHistory -> Stage
    """
    
    def __init__(self, seed: int = None):
        self.rng = np.random.default_rng(seed if seed is not None else config.SEED)

    def sample_age(self, n: int) -> np.ndarray:
        """Sample age from a generic adult population distribution (approximate)."""
        # Truncated normal for population age between 18 and 90, mean 50
        from scipy.stats import truncnorm
        a, b = (18 - 50) / 15, (90 - 50) / 15
        return truncnorm.rvs(a, b, loc=50, scale=15, size=n, random_state=self.rng)

    def sample_family_history(self, n: int) -> np.ndarray:
        """P(FamilyHistory=1) ~ 0.15 in general population."""
        return self.rng.binomial(1, 0.15, size=n)

    def sample_hpylori(self, ages: np.ndarray) -> np.ndarray:
        """P(Hpylori=1 | Age): probability increases with age."""
        # Logistic curve: base prob around 0.3, rising to 0.7 at old age
        logits = -2.0 + 0.05 * ages
        probs = 1 / (1 + np.exp(-logits))
        return self.rng.binomial(1, probs)

    def sample_stage(self, ages: np.ndarray, hpylori: np.ndarray, fam_hist: np.ndarray) -> np.ndarray:
        """
        P(Stage | Age, Hpylori, FamilyHistory)
        Returns stage 0 to 4.
        """
        n = len(ages)
        stages = np.zeros(n, dtype=int)
        
        # Calculate risk score
        # Base risk increases heavily with age
        risk = (ages - 20) * 0.02
        risk += hpylori * 1.5
        risk += fam_hist * 2.0
        
        # Add random noise
        risk += self.rng.normal(0, 1.0, size=n)
        
        # Threshold risk into stages to roughly match population distributions
        # Majority should be stage 0 (healthy) in a raw sample
        for i in range(n):
            r = risk[i]
            if r < 1.5:
                stages[i] = 0
            elif r < 3.0:
                stages[i] = 1
            elif r < 4.5:
                stages[i] = 2
            elif r < 6.0:
                stages[i] = 3
            else:
                stages[i] = 4
                
        return stages

    def generate_base_network(self, n: int) -> pd.DataFrame:
        """Generate the DataFrame for categorical and causal base variables."""
        ages = self.sample_age(n)
        fam_hist = self.sample_family_history(n)
        hpylori = self.sample_hpylori(ages)
        stages = self.sample_stage(ages, hpylori, fam_hist)
        
        return pd.DataFrame({
            "Age": ages,
            "FamilyHistory": fam_hist,
            "Hpylori": hpylori,
            "Stage": stages
        })

bn_sampler = BayesianNetworkSampler()