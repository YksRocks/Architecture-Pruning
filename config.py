import os
import torch

# Random Seed for Reproducibility
SEED = 42

# Hardware Configurations
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = torch.cuda.is_available()  # Enable Automatic Mixed Precision if GPU is available
NUM_WORKERS = 0  # 0 is recommended for robust multi-threading on Windows in PyTorch
PIN_MEMORY = True if DEVICE == "cuda" else False

# Dataset Directories
DATA_DIR = "data"
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train", "images")
TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train", "masks")
VAL_IMG_DIR = os.path.join(DATA_DIR, "val", "images")
VAL_MASK_DIR = os.path.join(DATA_DIR, "val", "masks")
TEST_IMG_DIR = os.path.join(DATA_DIR, "test", "images")
TEST_MASK_DIR = os.path.join(DATA_DIR, "test", "masks")

# Output Directories
CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR = "results"

# Image Dimensions
IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256

# Class Definitions (5 Core Classes)
CLASSES = ["background", "box", "disk", "triangle", "line"]
NUM_CLASSES = len(CLASSES)

# Color Map for Visualization & Procedural Data Generation
CLASS_COLORS = {
    0: (0, 0, 0),        # Background: Black
    1: (255, 50, 50),    # Box/Rectangle: Vibrant Red
    2: (50, 255, 50),    # Disk/Circle: Vibrant Green
    3: (50, 50, 255),    # Triangle: Vibrant Blue
    4: (255, 255, 50),   # Line/Stripe: Vibrant Yellow
}

# Hyperparameters
BATCH_SIZE = 8
NUM_EPOCHS = 10  # Selected to run quickly but allow the U-Net to learn spatial features
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

# Pruning Settings
PRUNING_AMOUNT = 0.30  # Prune 30% of parameters in selected conv layers
