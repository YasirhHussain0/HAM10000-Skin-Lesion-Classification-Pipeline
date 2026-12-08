from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data" / "HAM10000"
METADATA_PATH = DATA_ROOT / "HAM10000_metadata.csv"
IMAGE_DIRS = (
    DATA_ROOT / "HAM10000_images_part_1",
    DATA_ROOT / "HAM10000_images_part_2",
)

MODEL_DIR = PROJECT_ROOT / "models"
CHECKPOINT_PATH = MODEL_DIR / "ham10000_mobilenet_v2.pt"
CLASS_MAPPING_PATH = MODEL_DIR / "class_mapping.json"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"
CONFUSION_MATRIX_PATH = MODEL_DIR / "confusion_matrix.csv"

IMAGE_SIZE = 224
RANDOM_SEED = 42
