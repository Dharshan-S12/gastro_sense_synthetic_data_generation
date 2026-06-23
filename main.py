"""
main.py

Entry point for the GastroSense pipeline.
Orchestrates generation, training, validation, and visualization.
"""

import logging
import sys

from config import config
from patient_generator import generate_patients
from export_dataset import export_dataset
from ctgan_training import train_ctgan, export_datasets, CTGAN_AVAILABLE
from validation import validate_datasets
from visualization import correlation_heatmap, stage_distribution

def setup_logging():
    """Configure robust top-level logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(config.OUTPUT_DIR / "pipeline.log")
        ]
    )

def main():
    setup_logging()
    logger = logging.getLogger("main")
    
    try:
        logger.info("==================================================")
        logger.info("GastroSense Pipeline Initiated")
        logger.info("==================================================")
        
        # 1. Generate Seed Dataset
        logger.info(f"Step 1: Generating {config.NUM_SEED_PATIENTS} seed patients via Copulas & BN...")
        seed_df = generate_patients()
        export_dataset(seed_df, "synthetic_20k_seed.csv")
        
        # 2. Visualizations
        logger.info("Step 2: Generating visualizations for seed dataset...")
        correlation_heatmap(seed_df, "seed_correlation_heatmap.png")
        stage_distribution(seed_df, "seed_stage_distribution.png")
        
        # 3. CTGAN Training & Expansion
        if CTGAN_AVAILABLE:
            logger.info("Step 3: Training CTGAN on seed dataset...")
            model = train_ctgan(seed_df)
            
            logger.info("Step 4: Generating expanded final dataset...")
            export_datasets(model)
            
            # Note: For actual validation of the 100k set, we would load it back from disk.
            # Assuming it's saved as "synthetic_100k_final.csv" by export_datasets()
            import pandas as pd
            final_path = config.OUTPUT_DIR / "synthetic_100k_final.csv"
            if final_path.exists():
                logger.info("Step 5: Validating final dataset against seed...")
                final_df = pd.read_csv(final_path)
                validate_datasets(seed_df, final_df)
                
                correlation_heatmap(final_df, "final_correlation_heatmap.png")
                stage_distribution(final_df, "final_stage_distribution.png")
        else:
            logger.warning("Skipping Steps 3-5: CTGAN is not installed.")
            
        logger.info("==================================================")
        logger.info("Pipeline Complete.")
        logger.info("==================================================")
        
    except Exception as e:
        logger.error(f"Pipeline failed with exception: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()