"""
visualization.py

Generates plots for the synthetic dataset to visually confirm correlations and distributions.
"""

import pandas as pd
import logging
from config import config

logger = logging.getLogger(__name__)

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    logger.warning("matplotlib or seaborn not installed. Visualizations disabled.")

def correlation_heatmap(df: pd.DataFrame, filename: str = "correlation_heatmap.png") -> None:
    """Saves a correlation heatmap of the dataset."""
    if not PLOTTING_AVAILABLE:
        return
        
    logger.info("Generating correlation heatmap...")
    plt.figure(figsize=(14, 12))
    corr = df[config.FEATURES].corr()
    
    sns.heatmap(corr, annot=False, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    
    out_path = config.OUTPUT_DIR / filename
    plt.savefig(out_path, dpi=300)
    plt.close()
    logger.info(f"Saved correlation heatmap to {out_path}")

def stage_distribution(df: pd.DataFrame, filename: str = "stage_distribution.png") -> None:
    """Saves a bar plot showing the count of patients per stage."""
    if not PLOTTING_AVAILABLE:
        return
        
    logger.info("Generating stage distribution plot...")
    plt.figure(figsize=(8, 6))
    
    stage_counts = df[config.TARGET_COLUMN].value_counts().sort_index()
    sns.barplot(x=stage_counts.index, y=stage_counts.values, palette="viridis")
    
    plt.title("Patient Count per Cancer Stage")
    plt.xlabel("Stage (0=Healthy, 4=Stage IV)")
    plt.ylabel("Count")
    plt.tight_layout()
    
    out_path = config.OUTPUT_DIR / filename
    plt.savefig(out_path, dpi=300)
    plt.close()
    logger.info(f"Saved stage distribution to {out_path}")