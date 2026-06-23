"""
config.py

Centralized configuration for GastroSense synthetic data generator.
Defines features, stages, hyperparameters, and directory paths.
"""

from dataclasses import dataclass, field
from typing import List
from pathlib import Path

@dataclass
class Config:
    """Main configuration for GastroSense."""
    
    # Feature names
    FEATURES: List[str] = field(default_factory=lambda: [
        "Age", "FamilyHistory", "Hpylori", "BMI", "pH", "Lactate", 
        "Glucose", "UricAcid", "SkinTemp", "Sodium", "Potassium", 
        "Conductivity", "SweatRate", "VOC", "CA19_9", "CEA", "IL6", "CRP"
    ])
    
    TARGET_COLUMN: str = "Stage"
    
    STAGES: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    
    # Pipeline Settings
    SEED: int = 42
    NUM_SEED_PATIENTS: int = 20_000
    NUM_SYNTHETIC_PATIENTS: int = 100_000
    
    # Directories
    BASE_DIR: Path = Path(__file__).resolve().parent
    OUTPUT_DIR: Path = Path(__file__).resolve().parent / "output"
    MODEL_DIR: Path = Path(__file__).resolve().parent / "models"
    
    def __post_init__(self):
        """Ensure directories exist."""
        self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Singleton instance
config = Config()
