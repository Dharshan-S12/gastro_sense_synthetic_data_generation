"""
patient_generator.py

Orchestrates Bayesian Network and Gaussian Copula to generate the initial seed dataset.
Loops until the required number of valid patients are generated.
"""

import pandas as pd
import logging
from tqdm import tqdm

from config import config
from bayesian_network import bn_sampler
from gaussian_copula_generator import copula_generator
from biological_constraints import biological_constraints

logger = logging.getLogger(__name__)

def generate_patients(target_n: int = None) -> pd.DataFrame:
    """
    Generates target_n valid synthetic patients.
    """
    target = target_n if target_n is not None else config.NUM_SEED_PATIENTS
    valid_patients = []
    total_valid = 0
    max_iterations = 50
    iteration = 0
    
    # We generate in batches to handle rejection sampling efficiently
    batch_size = int(target * 1.5)
    
    logger.info(f"Starting seed patient generation for {target} patients.")
    
    while total_valid < target and iteration < max_iterations:
        iteration += 1
        
        # 1. Generate Base Categorical Variables (Age, FamHist, Hpylori, Stage)
        base_df = bn_sampler.generate_base_network(batch_size)
        
        continuous_dfs = []
        
        # 2. Generate Continuous Variables per stage
        for stage in config.STAGES:
            stage_mask = base_df["Stage"] == stage
            n_stage = stage_mask.sum()
            
            if n_stage > 0:
                cont_df = copula_generator.generate_for_stage(stage, n_stage)
                # Assign the original base index back to match later
                cont_df.index = base_df[stage_mask].index
                continuous_dfs.append(cont_df)
                
        # Combine all stages continuous data
        all_continuous = pd.concat(continuous_dfs).sort_index()
        
        # Combine with base
        full_df = pd.concat([base_df, all_continuous], axis=1)
        
        # 3. Apply constraints
        valid_mask = biological_constraints.get_valid_mask(full_df)
        
        valid_batch = full_df[valid_mask]
        
        valid_patients.append(valid_batch)
        total_valid += len(valid_batch)
        
        logger.info(f"Iteration {iteration}: Generated {len(valid_batch)} valid patients. Total: {total_valid}/{target}")
        
    if total_valid < target:
        logger.error("Max iterations reached. Could not generate enough valid patients.")
        raise RuntimeError("Rejection sampling failed. Check constraints or distribution params.")
        
    # Combine all valid batches
    final_df = pd.concat(valid_patients, ignore_index=True)
    
    # Sample exact number and shuffle
    final_df = final_df.sample(n=target, random_state=config.SEED).reset_index(drop=True)
    
    # Ensure correct column order
    final_df = final_df[config.FEATURES + [config.TARGET_COLUMN]]
    
    return final_df

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = generate_patients(100)
    print(df.head())
    print(f"Generated shape: {df.shape}")
