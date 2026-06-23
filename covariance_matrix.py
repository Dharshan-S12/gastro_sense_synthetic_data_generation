"""
covariance_matrix.py

Defines the base feature correlation matrix and ensures it is positive semi-definite.
"""

import numpy as np
import logging

from config import config

logger = logging.getLogger(__name__)

def nearest_pd(A: np.ndarray) -> np.ndarray:
    """
    Find the nearest positive-definite matrix to input A.
    Uses eigenvalue decomposition to eliminate negative eigenvalues.
    """
    B = (A + A.T) / 2
    _, s, V = np.linalg.svd(B)
    H = np.dot(V.T, np.dot(np.diag(s), V))
    A2 = (B + H) / 2
    A3 = (A2 + A2.T) / 2

    if is_pd(A3):
        return A3

    spacing = np.spacing(np.linalg.norm(A))
    I = np.eye(A.shape[0])
    k = 1
    while not is_pd(A3):
        mineig = np.min(np.real(np.linalg.eigvals(A3)))
        A3 += I * (-mineig * k**2 + spacing)
        k += 1

    return A3

def is_pd(B: np.ndarray) -> bool:
    """Returns true when input is positive-definite, via Cholesky."""
    try:
        _ = np.linalg.cholesky(B)
        return True
    except np.linalg.LinAlgError:
        return False

def get_base_correlation_matrix() -> np.ndarray:
    """
    Constructs an 18x18 correlation matrix for the features defined in config.
    Values are assigned based on physiological intuition.
    """
    features = config.FEATURES
    n = len(features)
    corr = np.eye(n)
    
    # Helper to safely set correlation
    def set_corr(f1: str, f2: str, value: float):
        if f1 in features and f2 in features:
            idx1, idx2 = features.index(f1), features.index(f2)
            corr[idx1, idx2] = value
            corr[idx2, idx1] = value

    # Define specific physiological correlations
    set_corr("pH", "Lactate", -0.7)          # High lactate -> lower pH
    set_corr("BMI", "Glucose", 0.5)          # Higher BMI associated with higher glucose
    set_corr("Age", "UricAcid", 0.3)         
    set_corr("Conductivity", "Sodium", 0.8)  # Conductivity driven by ions
    set_corr("Conductivity", "Potassium", 0.6)
    set_corr("Sodium", "Potassium", 0.4)
    
    # Cancer biomarker correlations
    set_corr("CA19_9", "CEA", 0.6)
    set_corr("IL6", "CRP", 0.8)              # Inflammation markers highly correlated
    set_corr("CA19_9", "IL6", 0.5)
    
    # Ensure the constructed matrix is valid for copula generation
    valid_corr = nearest_pd(corr)
    
    # Reset diagonal to exactly 1.0 after nearest_pd smoothing
    np.fill_diagonal(valid_corr, 1.0)
    
    return nearest_pd(valid_corr) # Call one more time in case diagonal reset broke PD

# Singleton base matrix to avoid recomputing
BASE_CORRELATION_MATRIX = get_base_correlation_matrix()