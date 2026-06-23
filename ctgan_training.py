"""
ctgan_training.py

Trains a CTGAN model on the seed dataset and generates the final large-scale synthetic dataset.
"""

import pandas as pd
import logging
import pickle
import os
from typing import Any

from config import config
from export_dataset import export_dataset

logger = logging.getLogger(__name__)

# Try importing ctgan, fail gracefully if not installed
try:
    from ctgan import CTGAN
    CTGAN_AVAILABLE = True
except ImportError:
    CTGAN_AVAILABLE = False
    logger.warning("ctgan library is not installed. CTGAN functionality will be disabled.")


def train_ctgan(seed_df: pd.DataFrame, epochs: int = 50) -> Any:
    """
    Trains the CTGAN model on the provided seed DataFrame.
    """
    if not CTGAN_AVAILABLE:
        raise ImportError("Please install ctgan: pip install ctgan")
        
    logger.info("Initializing CTGAN model...")
    # Identify discrete columns
    discrete_columns = ["FamilyHistory", "Hpylori", "Stage"]
    
    model = CTGAN(epochs=epochs, verbose=True)
    
    logger.info("Training CTGAN model. This may take a while depending on hardware...")
    model.fit(seed_df, discrete_columns)
    
    # Save model
    model_path = config.MODEL_DIR / "ctgan_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Model saved to {model_path}")
    
    return model


def export_datasets(model: Any = None) -> None:
    """
    Generates the massive final dataset using the trained CTGAN model.
    Generates in chunks to prevent memory overflow.
    """
    if not CTGAN_AVAILABLE:
        raise ImportError("Please install ctgan: pip install ctgan")
        
    if model is None:
        model_path = config.MODEL_DIR / "ctgan_model.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"No trained model found at {model_path}")
            
        with open(model_path, "rb") as f:
            model = pickle.load(f)
            
    target = config.NUM_SYNTHETIC_PATIENTS
    chunk_size = 50_000
    chunks = []
    
    logger.info(f"Generating {target} synthetic patients via CTGAN in chunks of {chunk_size}...")
    
    generated = 0
    while generated < target:
        current_chunk_size = min(chunk_size, target - generated)
        logger.info(f"Generating chunk: {current_chunk_size} rows...")
        chunk_df = model.sample(current_chunk_size)
        chunks.append(chunk_df)
        generated += current_chunk_size
        
    final_df = pd.concat(chunks, ignore_index=True)
    
    export_dataset(final_df, "synthetic_100k_final.csv")
    logger.info("CTGAN generation and export complete.")