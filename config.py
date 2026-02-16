from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = RESULTS_DIR / "logs"

# Create directories if they don't exist
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Data parameters
IMAGE_SIZE = 224  # Standard size for transfer learning models
NUM_CLASSES = 15  # Your dataset has 15 classes
BATCH_SIZE = 32   # CPU-friendly batch size
NUM_WORKERS = 2   # For data loading (adjust based on your CPU cores)

# Data split ratios
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
RANDOM_SEED = 42

# Training parameters - Baseline Model
BASELINE_CONFIG = {
    'num_epochs': 15,
    'learning_rate': 0.001,
    'weight_decay': 1e-4,
    'scheduler_step_size': 5,
    'scheduler_gamma': 0.1,
}

# Training parameters - MobileNetV2 Transfer Learning
TRANSFER_CONFIG = {
    'num_epochs': 20,
    'learning_rate': 0.0001,  # Lower LR for fine-tuning
    'weight_decay': 1e-4,
    'scheduler_step_size': 7,
    'scheduler_gamma': 0.1,
    'freeze_layers': True,  # Freeze backbone initially
    'unfreeze_at_epoch': 10,  # Unfreeze after this epoch for fine-tuning
}

# Data augmentation parameters
AUGMENTATION_CONFIG = {
    'rotation_degrees': 20,
    'horizontal_flip_prob': 0.5,
    'vertical_flip_prob': 0.3,
    'color_jitter': {
        'brightness': 0.2,
        'contrast': 0.2,
        'saturation': 0.2,
        'hue': 0.1,
    },
}

# Normalization (ImageNet stats - standard for transfer learning)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Inference parameters
CONFIDENCE_THRESHOLD = 0.7
INFERENCE_BATCH_SIZE = 16

# Model save paths
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_cnn.pth"
MOBILENET_MODEL_PATH = MODELS_DIR / "mobilenet_v2.pth"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pth"

# Results paths
CONFUSION_MATRIX_DIR = RESULTS_DIR / "confusion_matrices"
MISCLASSIFIED_DIR = RESULTS_DIR / "misclassified_samples"
TRAINING_PLOTS_DIR = RESULTS_DIR / "training_plots"

for dir_path in [CONFUSION_MATRIX_DIR, MISCLASSIFIED_DIR, TRAINING_PLOTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Logging
LOG_FILE = LOGS_DIR / "training.log"
LOG_LEVEL = "INFO"

# Device configuration (will be set in training script)
DEVICE = "cpu"  # Will be updated to 'cuda' if available

# Class imbalance handling
HANDLE_IMBALANCE = True
IMBALANCE_METHOD = "weighted_loss"  # Options: 'weighted_loss', 'oversample', 'undersample'

# Early stopping
EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 7
EARLY_STOPPING_MIN_DELTA = 0.001

# Experiment tracking
EXPERIMENT_NAME = "plant_disease_classification"
SAVE_BEST_ONLY = True

print(f"Configuration loaded successfully!")
print(f"Number of classes: {NUM_CLASSES}")
print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
print(f"Batch size: {BATCH_SIZE}")