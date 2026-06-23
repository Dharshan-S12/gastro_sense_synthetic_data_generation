"""
export_dataset.py

Handles saving pandas DataFrames to disk safely.
Supports CSV format.
"""

import pandas as pd
import logging
from pathlib import Path

from config import config

logger = logging.getLogger(__name__)

def export_dataset(df: pd.DataFrame, filename: str) -> None:
    """
    Exports a DataFrame to the config output directory.
    Uses CSV format.
    """
    filepath = config.OUTPUT_DIR / filename
    
    try:
        logger.info(f"Exporting {len(df)} rows to {filepath}...")
        df.to_csv(filepath, index=False)
        logger.info(f"Successfully exported to {filepath}.")
    except Exception as e:
        logger.error(f"Failed to export dataset to {filepath}: {e}")
        raise