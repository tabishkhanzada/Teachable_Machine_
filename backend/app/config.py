import os

# Base Directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATASET_DIR = os.path.join(DATA_DIR, "dataset")
MODELS_DIR = os.path.join(DATA_DIR, "models")

# Ensure directories exist right away
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Image Configuration
IMAGE_SIZE = (224, 224) # Uniform preprocessing size
MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
CLASSES_PATH = os.path.join(MODELS_DIR, "classes.pkl")