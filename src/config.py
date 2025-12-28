import os

# Define folder structure
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# Mapping strings to integers for the model
LANG_MAP = {'english': 0,
            'german': 1,
            'spanish': 2,
            'french': 3,
            'italian': 4,
            'norwegian': 5,
            'polish': 6
            }

# Define Dataset config
SAMPLE_COUNT = 20000  # seperate per language, together for training and testing
TEST_RATIO = 0.3  # Fraction of data which is used for testing

# Define vectorization parameters
MIN_GRAM = 2
MAX_GRAM = 4
N_GRAM_COUNT = 5000


# Define Model parameters
HIDDEN_DIM = 128

# Define training parameters
LEARNING_RATE = 0.002
EPOCHS = 15
DROPOUT_RATE = 0.25
