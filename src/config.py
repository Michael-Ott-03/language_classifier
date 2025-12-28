import os
from typing import Dict

# Define folder structure
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# Mapping strings to integers for the model
LANG_MAP: Dict[str, int] = {
    'english': 0,
    'german': 1,
    'spanish': 2,
    'french': 3,
    'italian': 4,
    'norwegian': 5,
    'polish': 6
}

# Dataset config
SAMPLE_COUNT = 20000  # Samples per language
TEST_RATIO = 0.3      # Fraction of data used for testing

# Vectorization parameters
MIN_GRAM = 2
MAX_GRAM = 4
N_GRAM_COUNT = 5000

# Model parameters
HIDDEN_DIM = 128

# Training parameters
LEARNING_RATE = 0.002
EPOCHS = 15
DROPOUT_RATE = 0.25